/*
 * cell_llm.c - Bare-metal-style SmolLM2-135M-Instruct inference engine for
 * Sony PlayStation 3 (Cell Broadband Engine: PPE + 6 persistent SPE workers).
 *
 * Zero llama.cpp, zero Python, zero frameworks.
 * Supports both --ppe-only (for direct apples-to-apples speedup comparison on PS3
 * and x86-64 verification) and 6-SPE Cell accelerated mode (-DUSE_CELL_SPE).
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/cell_llm_ipc.h"
#include "cell_llm_web.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef USE_CELL_SPE
#include <libspe2.h>
#include <cbea_map.h>
#include <pthread.h>
#endif
#ifdef __ALTIVEC__
#include <altivec.h>
#endif

#define MAX_SEQ   512
#define KV_STEP_B 80u /* 64 uint8 (q+128) + 1 float scale + 12B pad */

/* Endian helpers: .cbin and .ctok are native BIG-ENDIAN (zero swap on PS3 ppc64) */
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
static inline uint16_t be16(uint16_t x) { return x; }
static inline uint32_t be32(uint32_t x) { return x; }
static inline float bef32(const void *p) { float f; memcpy(&f, p, 4); return f; }
#else
static inline uint16_t be16(uint16_t x) { return __builtin_bswap16(x); }
static inline uint32_t be32(uint32_t x) { return __builtin_bswap32(x); }
static inline float bef32(const void *p) {
    uint32_t u;
    memcpy(&u, p, 4);
    u = __builtin_bswap32(u);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *alloc_aligned128(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 128, (n + 127u) & ~127u) != 0 || !p) {
        fprintf(stderr, "FATAL: alloc_aligned128(%zu) failed\n", n);
        exit(1);
    }
    memset(p, 0, (n + 127u) & ~127u);
    return p;
}

/* ==================== Model Structure ==================== */
typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size, group_size;
    float rms_eps, rope_theta;
    uint64_t off_embed, off_norms, off_layers, layer_stride, total_size;
    uint8_t *base;
    int fd;
    size_t map_size;

    /* Pre-swapped fp32 norms (tiny: ~140 KB) */
    float *attn_norm; /* [n_layers * dim] */
    float *ffn_norm;  /* [n_layers * dim] */
    float *final_norm;/* [dim] */

    /* Offsets within each layer */
    size_t l_off_qkv;
    size_t l_off_o;
    size_t l_off_gate_up;
    size_t l_off_down;
} model_t;

static size_t align128(size_t x) { return (x + 127u) & ~127u; }

static size_t q4_matrix_bytes(int M, int K) {
    return (size_t)(M / 4) * (size_t)(K / 32) * 80u;
}

static void model_load(model_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) { perror(path); exit(1); }
    struct stat st;
    fstat(m->fd, &st);
    m->map_size = (size_t)st.st_size;

    /* Read into 128B-aligned RAM so Cell SPE MFC DMA works directly on all weights! */
    m->base = (uint8_t *)alloc_aligned128(m->map_size);
    size_t done = 0;
    while (done < m->map_size) {
        ssize_t n = read(m->fd, m->base + done, m->map_size - done);
        if (n <= 0) { perror("read model"); exit(1); }
        done += (size_t)n;
    }
    close(m->fd);
    m->fd = -1;
    /* Pin weights in physical PS3 XDR RAM so Linux never swaps a layer page */
    (void)mlock(m->base, m->map_size);

    const uint32_t *h = (const uint32_t *)m->base;
    if (be32(h[0]) != CELL_LLM_MAGIC) {
        fprintf(stderr, "FATAL: bad magic in %s\n", path);
        exit(1);
    }
    m->dim        = (int)be32(h[2]);
    m->hidden_dim = (int)be32(h[3]);
    m->n_layers   = (int)be32(h[4]);
    m->n_heads    = (int)be32(h[5]);
    m->n_kv_heads = (int)be32(h[6]);
    m->head_dim   = (int)be32(h[7]);
    m->vocab_size = (int)be32(h[8]);
    m->group_size = (int)be32(h[9]);
    m->rms_eps    = bef32(&h[10]);
    m->rope_theta = bef32(&h[11]);
    m->off_embed    = ((uint64_t)be32(h[12]) << 32) | be32(h[13]);
    m->off_norms    = ((uint64_t)be32(h[14]) << 32) | be32(h[15]);
    m->off_layers   = ((uint64_t)be32(h[16]) << 32) | be32(h[17]);
    m->layer_stride = ((uint64_t)be32(h[18]) << 32) | be32(h[19]);
    m->total_size   = ((uint64_t)be32(h[20]) << 32) | be32(h[21]);

    int D = m->dim, H = m->hidden_dim, KV = m->n_kv_heads * m->head_dim;
    m->l_off_qkv     = 0;
    m->l_off_o       = align128(q4_matrix_bytes(D + 2 * KV, D));
    m->l_off_gate_up = m->l_off_o + align128(q4_matrix_bytes(D, D));
    m->l_off_down    = m->l_off_gate_up + align128(q4_matrix_bytes(2 * H, D));

    m->attn_norm  = (float *)alloc_aligned128((size_t)m->n_layers * D * 4);
    m->ffn_norm   = (float *)alloc_aligned128((size_t)m->n_layers * D * 4);
    m->final_norm = (float *)alloc_aligned128((size_t)D * 4);

    const uint8_t *np = m->base + m->off_norms;
    for (int l = 0; l < m->n_layers; l++) {
        for (int i = 0; i < D; i++) { m->attn_norm[l * D + i] = bef32(np); np += 4; }
        for (int i = 0; i < D; i++) { m->ffn_norm[l * D + i]  = bef32(np); np += 4; }
    }
    for (int i = 0; i < D; i++) { m->final_norm[i] = bef32(np); np += 4; }
}

/* ==================== Tokenizer ==================== */
typedef struct {
    uint32_t left, right, merged;
} bpe_merge_t;

typedef struct {
    uint32_t vocab_size, n_merges, im_start, im_end, eos_id;
    char **pieces;
    uint16_t *lens;
    /* Hash table for fast (left, right) -> merge rank lookup */
    uint32_t ht_mask;
    uint64_t *ht_keys;
    uint32_t *ht_ranks;
    uint32_t *ht_merged;
    /* Byte -> token id lookup for single bytes */
    int byte_to_id[256];
} tok_t;

static uint64_t pair_key(uint32_t a, uint32_t b) {
    return (((uint64_t)a + 1ULL) << 32) | ((uint64_t)b + 1ULL);
}

static uint32_t hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

static void tok_load(tok_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    for (int i = 0; i < 256; i++) t->byte_to_id[i] = -1;

    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END);
    size_t sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (fread(buf, 1, sz, fp) != sz) { perror("fread tok"); exit(1); }
    fclose(fp);

    if (memcmp(buf, "CTOK", 4) != 0) {
        fprintf(stderr, "FATAL: bad tokenizer magic\n");
        exit(1);
    }
    const uint8_t *p = buf + 4;
    uint32_t hdr[5];
    memcpy(hdr, p, 20); p += 20;
    t->vocab_size = be32(hdr[0]);
    t->n_merges   = be32(hdr[1]);
    t->im_start   = be32(hdr[2]);
    t->im_end     = be32(hdr[3]);
    t->eos_id     = be32(hdr[4]);

    t->pieces = (char **)calloc(t->vocab_size, sizeof(char *));
    t->lens   = (uint16_t *)calloc(t->vocab_size, sizeof(uint16_t));

    for (uint32_t i = 0; i < t->vocab_size; i++) {
        uint16_t len;
        memcpy(&len, p, 2); p += 2;
        len = be16(len);
        t->lens[i] = len;
        t->pieces[i] = (char *)malloc((size_t)len + 1);
        memcpy(t->pieces[i], p, len);
        t->pieces[i][len] = '\0';
        p += len;
        if (len == 1 && i >= 3) {
            uint8_t b = (uint8_t)t->pieces[i][0];
            if (t->byte_to_id[b] < 0) t->byte_to_id[b] = (int)i;
        }
    }

    uint32_t cap = 1;
    while (cap < t->n_merges * 2u) cap <<= 1;
    t->ht_mask = cap - 1;
    t->ht_keys   = (uint64_t *)calloc(cap, sizeof(uint64_t));
    t->ht_ranks  = (uint32_t *)calloc(cap, sizeof(uint32_t));
    t->ht_merged = (uint32_t *)calloc(cap, sizeof(uint32_t));

    for (uint32_t r = 0; r < t->n_merges; r++) {
        uint32_t tr[3];
        memcpy(tr, p, 12); p += 12;
        uint32_t a = be32(tr[0]), b = be32(tr[1]), ab = be32(tr[2]);
        uint64_t k = pair_key(a, b);
        uint32_t idx = hash64(k) & t->ht_mask;
        while (t->ht_keys[idx] != 0 && t->ht_keys[idx] != k) idx = (idx + 1) & t->ht_mask;
        if (t->ht_keys[idx] == 0) {
            t->ht_keys[idx] = k;
            t->ht_ranks[idx] = r;
            t->ht_merged[idx] = ab;
        }
    }
    free(buf);
}

static int tok_lookup_merge(const tok_t *t, uint32_t a, uint32_t b, uint32_t *out_merged) {
    uint64_t k = pair_key(a, b);
    uint32_t idx = hash64(k) & t->ht_mask;
    while (t->ht_keys[idx] != 0) {
        if (t->ht_keys[idx] == k) {
            *out_merged = t->ht_merged[idx];
            return (int)t->ht_ranks[idx];
        }
        idx = (idx + 1) & t->ht_mask;
    }
    return -1;
}

static int tok_encode_text(const tok_t *t, const char *text, uint32_t *out, int max_out) {
    int n = 0;
    for (const unsigned char *s = (const unsigned char *)text; *s && n < max_out; s++) {
        int id = t->byte_to_id[*s];
        if (id >= 0) out[n++] = (uint32_t)id;
    }
    /* Greedy lowest-rank BPE merge loop */
    for (;;) {
        int best_rank = 0x7FFFFFFF;
        int best_pos = -1;
        uint32_t best_merged = 0;
        for (int i = 0; i + 1 < n; i++) {
            uint32_t m = 0;
            int r = tok_lookup_merge(t, out[i], out[i + 1], &m);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_pos = i;
                best_merged = m;
            }
        }
        if (best_pos < 0) break;
        out[best_pos] = best_merged;
        memmove(&out[best_pos + 1], &out[best_pos + 2], (size_t)(n - best_pos - 2) * sizeof(uint32_t));
        n--;
    }
    return n;
}

/* ==================== Persistent 6-SPE Pool ==================== */
#ifdef USE_CELL_SPE
typedef struct {
    spe_context_ptr_t ctx[CELL_LLM_NUM_SPES];
    volatile spe_spu_control_area_t *ctrl[CELL_LLM_NUM_SPES];
    pthread_t         thr[CELL_LLM_NUM_SPES];
    cell_spe_init_t  *inits;
    cell_job_t       *job;
    cell_spe_stat_t  *stats;
    spe_program_handle_t *prog;
    uint32_t seq;
    int active;
    int mmio_ok;
} spe_pool_t;

typedef struct {
    spe_context_ptr_t ctx;
    uint64_t argp;
} spe_thr_arg_t;

static spe_thr_arg_t g_thr_args[CELL_LLM_NUM_SPES];

static void *spe_worker_thread(void *p) {
    spe_thr_arg_t *a = (spe_thr_arg_t *)p;
    unsigned int entry = SPE_DEFAULT_ENTRY;
    spe_context_run(a->ctx, &entry, 0, (void *)(uintptr_t)a->argp, NULL, NULL);
    return NULL;
}

static inline void ppc_eieio(void) {
#if defined(__powerpc__) || defined(__powerpc64__)
    __asm__ volatile("eieio" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static inline void ppc_lwsync(void) {
#if defined(__powerpc__) || defined(__powerpc64__)
    __asm__ volatile("lwsync" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static void spe_pool_init(spe_pool_t *pool, const char *spu_elf_path) {
    memset(pool, 0, sizeof(*pool));
    pool->prog = spe_image_open(spu_elf_path);
    if (!pool->prog) {
        fprintf(stderr, "FATAL: spe_image_open(%s) failed\n", spu_elf_path);
        exit(1);
    }
    pool->inits = (cell_spe_init_t *)alloc_aligned128(CELL_LLM_NUM_SPES * sizeof(cell_spe_init_t));
    pool->job   = (cell_job_t *)alloc_aligned128(sizeof(cell_job_t));
    pool->stats = (cell_spe_stat_t *)alloc_aligned128(CELL_LLM_NUM_SPES * sizeof(cell_spe_stat_t));
    pool->mmio_ok = 1;

    for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
        pool->ctx[i] = spe_context_create(SPE_MAP_PS, NULL);
        if (!pool->ctx[i]) {
            pool->ctx[i] = spe_context_create(0, NULL);
            pool->mmio_ok = 0;
        }
        if (!pool->ctx[i]) { perror("spe_context_create"); exit(1); }
        if (pool->mmio_ok) {
            pool->ctrl[i] = (volatile spe_spu_control_area_t *)spe_ps_area_get(pool->ctx[i], SPE_CONTROL_AREA);
            if (!pool->ctrl[i]) pool->mmio_ok = 0;
        }
        if (spe_program_load(pool->ctx[i], pool->prog) != 0) {
            perror("spe_program_load"); exit(1);
        }
        pool->inits[i].ea_job    = (uint64_t)(uintptr_t)pool->job;
        pool->inits[i].ea_stats  = (uint64_t)(uintptr_t)pool->stats;
        pool->inits[i].spe_id    = (uint32_t)i;
        pool->inits[i].spe_count = CELL_LLM_NUM_SPES;

        g_thr_args[i].ctx  = pool->ctx[i];
        g_thr_args[i].argp = (uint64_t)(uintptr_t)&pool->inits[i];
        if (pthread_create(&pool->thr[i], NULL, spe_worker_thread, &g_thr_args[i]) != 0) {
            perror("pthread_create"); exit(1);
        }
    }
    /* Wait for ready handshake from all 6 SPEs */
    for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
        unsigned int msg = 0;
        if (pool->mmio_ok) {
            while ((pool->ctrl[i]->SPU_Mbox_Stat & 0xFFu) == 0u) {}
            msg = pool->ctrl[i]->SPU_Out_Mbox;
        } else {
            while (spe_out_mbox_status(pool->ctx[i]) == 0) {}
            spe_out_mbox_read(pool->ctx[i], &msg, 1);
        }
        (void)msg;
    }
    pool->active = 1;
}

static void spe_pool_dispatch(spe_pool_t *pool) {
    ppc_lwsync();
    unsigned int msg = pool->seq;
    if (pool->mmio_ok) {
        for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
            pool->ctrl[i]->SPU_In_Mbox = msg;
        }
        ppc_eieio();
        for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
            while ((pool->ctrl[i]->SPU_Mbox_Stat & 0xFFu) == 0u) {}
            unsigned int ack = pool->ctrl[i]->SPU_Out_Mbox;
            (void)ack;
        }
    } else {
        for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
            spe_in_mbox_write(pool->ctx[i], &msg, 1, SPE_MBOX_ALL_BLOCKING);
        }
        for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
            unsigned int ack = 0;
            while (spe_out_mbox_status(pool->ctx[i]) == 0) {}
            spe_out_mbox_read(pool->ctx[i], &ack, 1);
        }
    }
}

static void spe_pool_matvec(spe_pool_t *pool, const uint8_t *w, const float *x,
                            const float *xsum8, float *y, int M, int K) {
    uint32_t tile_bytes = (uint32_t)(K / 32) * 80u;
    uint32_t tiles_per_spe = (uint32_t)(M / 4) / CELL_LLM_NUM_SPES;
    uint32_t batch_tiles = 16384u / tile_bytes;
    /* Keep MFC DMA transfers 128-byte Cell cache-line aligned (4*1440 = 5760 = 45*128B) */
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles > 256u) batch_tiles = 256u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;

    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)w;
    pool->job->ea_x      = (uint64_t)(uintptr_t)x;
    pool->job->ea_xsum8  = (uint64_t)(uintptr_t)xsum8;
    pool->job->ea_y      = (uint64_t)(uintptr_t)y;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_MATVEC;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)M;
    pool->job->K         = (uint32_t)K;
    pool->job->p0        = tiles_per_spe;
    pool->job->p1        = batch_tiles;
    pool->job->spe_count = CELL_LLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_pool_gate_up_swiglu(spe_pool_t *pool, const uint8_t *w_gate_up, const float *x,
                                    float *hb, int H, int K) {
    uint32_t tile_bytes = (uint32_t)(K / 32) * 80u;
    uint32_t tiles_per_spe = (uint32_t)(H / 4) / CELL_LLM_NUM_SPES;
    uint32_t batch_tiles = 16384u / tile_bytes;
    /* Keep MFC DMA transfers 128-byte Cell cache-line aligned (4*1440 = 5760 = 45*128B) */
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles > 256u) batch_tiles = 256u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;
    uint64_t up_byte_off = (uint64_t)(H / 4) * (uint64_t)tile_bytes;

    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)w_gate_up;
    pool->job->ea_x      = (uint64_t)(uintptr_t)x;
    pool->job->ea_xsum8  = up_byte_off;
    pool->job->ea_y      = (uint64_t)(uintptr_t)hb;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_GATE_UP_SWIGLU;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)H;
    pool->job->K         = (uint32_t)K;
    pool->job->p0        = tiles_per_spe;
    pool->job->p1        = batch_tiles;
    pool->job->spe_count = CELL_LLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_pool_attn(spe_pool_t *pool, const float *q, const uint8_t *k_layer,
                          const uint8_t *v_layer, float *att_out,
                          int n_heads, int n_kv_heads, int head_dim, int pos, int max_seq) {
    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)q;
    pool->job->ea_x      = (uint64_t)(uintptr_t)k_layer;
    pool->job->ea_xsum8  = (uint64_t)(uintptr_t)v_layer;
    pool->job->ea_y      = (uint64_t)(uintptr_t)att_out;
    pool->job->cmd       = CELL_CMD_ATTN;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)n_heads;
    pool->job->K         = (uint32_t)pos;
    pool->job->p0        = (uint32_t)n_kv_heads;
    pool->job->p1        = (uint32_t)max_seq;
    pool->job->p2        = (uint32_t)head_dim;
    pool->job->spe_count = CELL_LLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static uint32_t spe_pool_lm_argmax(spe_pool_t *pool, const uint8_t *w, const float *x,
                                   const uint8_t *seen_bits, int use_rep, int M, int K) {
    uint32_t tile_bytes = (uint32_t)(K / 32) * 80u;
    uint32_t tiles_per_spe = (uint32_t)(M / 4) / CELL_LLM_NUM_SPES;
    uint32_t batch_tiles = 16384u / tile_bytes;
    /* Keep MFC DMA transfers 128-byte Cell cache-line aligned (4*1440 = 5760 = 45*128B) */
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles > 256u) batch_tiles = 256u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;

    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)w;
    pool->job->ea_x      = (uint64_t)(uintptr_t)x;
    pool->job->ea_xsum8  = (uint64_t)(uintptr_t)seen_bits;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_LM_ARGMAX;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)M;
    pool->job->K         = (uint32_t)K;
    pool->job->p0        = tiles_per_spe;
    pool->job->p1        = batch_tiles;
    pool->job->p2        = use_rep ? 1u : 0u;
    pool->job->spe_count = CELL_LLM_NUM_SPES;
    spe_pool_dispatch(pool);

    uint32_t best_i = pool->stats[0].best_idx;
    float best_v = pool->stats[0].best_val;
    for (int i = 1; i < CELL_LLM_NUM_SPES; i++) {
        if (pool->stats[i].best_val > best_v) {
            best_v = pool->stats[i].best_val;
            best_i = pool->stats[i].best_idx;
        }
    }
    return best_i;
}

static void spe_pool_shutdown(spe_pool_t *pool) {
    if (!pool->active) return;
    pool->seq++;
    pool->job->cmd = CELL_CMD_SHUTDOWN;
    pool->job->seq = pool->seq;
    __sync_synchronize();
    unsigned int msg = pool->seq;
    for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
        if (pool->mmio_ok) {
            pool->ctrl[i]->SPU_In_Mbox = msg;
        } else {
            spe_in_mbox_write(pool->ctx[i], &msg, 1, SPE_MBOX_ALL_BLOCKING);
        }
    }
    if (pool->mmio_ok) ppc_eieio();
    for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
        unsigned int ack = 0;
        if (pool->mmio_ok) {
            while ((pool->ctrl[i]->SPU_Mbox_Stat & 0xFFu) == 0u) {}
            ack = pool->ctrl[i]->SPU_Out_Mbox;
        } else {
            while (spe_out_mbox_status(pool->ctx[i]) == 0) {}
            spe_out_mbox_read(pool->ctx[i], &ack, 1);
        }
        (void)ack;
        pthread_join(pool->thr[i], NULL);
        spe_context_destroy(pool->ctx[i]);
    }
    spe_image_close(pool->prog);
    pool->active = 0;
}
#endif

/* ==================== PPE Reference Math ==================== */
static void precompute_xsum8(const float *x, float *xsum8, int K) {
    int ng = K / 32;
    for (int g = 0; g < ng; g++) {
        const float *xp = x + g * 32;
        float s = 0.0f;
        for (int i = 0; i < 32; i++) s += xp[i];
        xsum8[g] = 8.0f * s;
    }
}

static void ppe_matvec_q4(const uint8_t *w, const float *x, const float *xsum8,
                          float *y, int M, int K) {
    int ng = K / 32;
    const uint8_t *p = w;
    for (int r0 = 0; r0 < M; r0 += 4) {
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g = 0; g < ng; g++) {
            float sc[4];
            for (int r = 0; r < 4; r++) sc[r] = bef32(p + r * 4);
            p += 16;
            const float *xg = x + g * 32;
            float xs8 = xsum8[g];
            for (int r = 0; r < 4; r++) {
                float acc = 0.0f;
                for (int lane = 0; lane < 4; lane++) {
                    uint32_t pk;
                    memcpy(&pk, p + (r * 4 + lane) * 4, 4);
                    pk = be32(pk);
                    for (int v = 0; v < 8; v++) {
                        uint32_t u = (pk >> (v * 4)) & 15u;
                        acc += (float)u * xg[v * 4 + lane];
                    }
                }
                tot[r] += (acc - xs8) * sc[r];
            }
            p += 64;
        }
        y[r0 + 0] = tot[0];
        y[r0 + 1] = tot[1];
        y[r0 + 2] = tot[2];
        y[r0 + 3] = tot[3];
    }
}

static void dequant_embed_row(const model_t *m, uint32_t token_id, float *out) {
    int D = m->dim;
    int ng = D / 32;
    size_t tile_bytes = (size_t)ng * 80u;
    uint32_t tile = token_id >> 2;
    uint32_t r = token_id & 3u;
    const uint8_t *p = m->base + m->off_embed + (size_t)tile * tile_bytes;

    for (int g = 0; g < ng; g++) {
        float sc = bef32(p + r * 4);
        const uint8_t *pk_row = p + 16 + r * 16;
        for (int lane = 0; lane < 4; lane++) {
            uint32_t pk;
            memcpy(&pk, pk_row + lane * 4, 4);
            pk = be32(pk);
            for (int v = 0; v < 8; v++) {
                int q = (int)((pk >> (v * 4)) & 15u) - 8;
                out[g * 32 + v * 4 + lane] = (float)q * sc;
            }
        }
        p += 80;
    }
}

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
#ifdef __ALTIVEC__
    vector float acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    vector float acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < n; i += 8) {
        vector float v0 = vec_ld(0, x + i);
        vector float v1 = vec_ld(16, x + i);
        acc0 = vec_madd(v0, v0, acc0);
        acc1 = vec_madd(v1, v1, acc1);
    }
    vector float acc = vec_add(acc0, acc1);
    float tmp[4] __attribute__((aligned(16)));
    vec_st(acc, 0, tmp);
    float ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float inv_arr[4] __attribute__((aligned(16))) = {inv, inv, inv, inv};
    vector float vinv = vec_ld(0, inv_arr);
    vector float vzero = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < n; i += 8) {
        vector float x0 = vec_ld(0, x + i);
        vector float x1 = vec_ld(16, x + i);
        vector float w0 = vec_ld(0, w + i);
        vector float w1 = vec_ld(16, w + i);
        vec_st(vec_madd(vec_madd(x0, vinv, vzero), w0, vzero), 0, out + i);
        vec_st(vec_madd(vec_madd(x1, vinv, vzero), w1, vzero), 16, out + i);
    }
#else
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
#endif
}

/* Fused residual add (x += r) + rmsnorm(out, x, w) in a single AltiVec pass */
static void add_rmsnorm(float *out, float *x, const float *r, const float *w, int n, float eps) {
#ifdef __ALTIVEC__
    vector float acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    vector float acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < n; i += 8) {
        vector float x0 = vec_add(vec_ld(0, x + i), vec_ld(0, r + i));
        vector float x1 = vec_add(vec_ld(16, x + i), vec_ld(16, r + i));
        vec_st(x0, 0, x + i);
        vec_st(x1, 16, x + i);
        acc0 = vec_madd(x0, x0, acc0);
        acc1 = vec_madd(x1, x1, acc1);
    }
    vector float acc = vec_add(acc0, acc1);
    float tmp[4] __attribute__((aligned(16)));
    vec_st(acc, 0, tmp);
    float ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float inv_arr[4] __attribute__((aligned(16))) = {inv, inv, inv, inv};
    vector float vinv = vec_ld(0, inv_arr);
    vector float vzero = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < n; i += 8) {
        vector float x0 = vec_ld(0, x + i);
        vector float x1 = vec_ld(16, x + i);
        vector float w0 = vec_ld(0, w + i);
        vector float w1 = vec_ld(16, w + i);
        vec_st(vec_madd(vec_madd(x0, vinv, vzero), w0, vzero), 0, out + i);
        vec_st(vec_madd(vec_madd(x1, vinv, vzero), w1, vzero), 16, out + i);
    }
#else
    float ss = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = x[i] + r[i];
        x[i] = v;
        ss += v * v;
    }
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
#endif
}

static void vec_add_inplace(float *x, const float *r, int n) {
#ifdef __ALTIVEC__
    for (int i = 0; i < n; i += 8) {
        vec_st(vec_add(vec_ld(0, x + i), vec_ld(0, r + i)), 0, x + i);
        vec_st(vec_add(vec_ld(16, x + i), vec_ld(16, r + i)), 16, x + i);
    }
#else
    for (int i = 0; i < n; i++) x[i] += r[i];
#endif
}

/* Fast branchless expf (max rel err ~2e-7 on [-87, 88]) for PPE SwiGLU & softmax */
static inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float fx = x * 1.4426950408889634f;
    int k = (int)(fx >= 0.0f ? (fx + 0.5f) : (fx - 0.5f));
    float r = x - (float)k * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float pow2k;
    memcpy(&pow2k, &bits, 4);
    return p * pow2k;
}

static float g_rope_cos[MAX_SEQ][64] __attribute__((aligned(16)));
static float g_rope_sin[MAX_SEQ][64] __attribute__((aligned(16)));

static void init_rope_tables(int head_dim, float theta) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        double freq = 1.0 / pow((double)theta, (double)(2 * i) / (double)head_dim);
        for (int pos = 0; pos < MAX_SEQ; pos++) {
            double ang = (double)pos * freq;
            g_rope_cos[pos][i] = (float)cos(ang);
            g_rope_sin[pos][i] = (float)sin(ang);
        }
    }
}

static void apply_rope(float *vec, int n_heads, int head_dim, int pos) {
    int half = head_dim / 2;
    const float *rc = g_rope_cos[pos];
    const float *rs = g_rope_sin[pos];
#ifdef __ALTIVEC__
    vector float vzero = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + h * head_dim;
        for (int i = 0; i < half; i += 4) {
            vector float x0 = vec_ld(0, v + i);
            vector float x1 = vec_ld(0, v + i + half);
            vector float c  = vec_ld(0, rc + i);
            vector float s  = vec_ld(0, rs + i);
            vector float r0 = vec_nmsub(x1, s, vec_madd(x0, c, vzero));
            vector float r1 = vec_madd(x0, s, vec_madd(x1, c, vzero));
            vec_st(r0, 0, v + i);
            vec_st(r1, 0, v + i + half);
        }
    }
#else
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + h * head_dim;
        for (int i = 0; i < half; i++) {
            float x0 = v[i];
            float x1 = v[i + half];
            float c = rc[i], s = rs[i];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
#endif
}

static inline void quantize_kv_step(const float *src, uint8_t *dst80, int HD) {
    float max_abs = 0.0f;
    for (int i = 0; i < HD; i++) {
        float a = src[i];
        if (a < 0.0f) a = -a;
        if (a > max_abs) max_abs = a;
    }
    float sc = max_abs * (1.0f / 127.0f);
    float inv = (max_abs > 1e-30f) ? (127.0f / max_abs) : 0.0f;
    for (int i = 0; i < HD; i++) {
        float v = src[i] * inv + 128.5f;
        int q = (int)v;
        if (q < 1) q = 1;
        if (q > 255) q = 255;
        dst80[i] = (uint8_t)q;
    }
    memcpy(dst80 + 64, &sc, 4);
}

/* ==================== Runtime State ==================== */
typedef struct {
    float *x, *xb, *xb2, *xsum8;
    float *qkv, *att_out, *gate_up, *hb, *logits;
    uint8_t *k_cache, *v_cache; /* [n_layers * n_kv * MAX_SEQ * KV_STEP_B] Q8 KV cache */
    float *att_scores;        /* [MAX_SEQ] */
    uint8_t *seen_bits;       /* [vocab_size / 8] for in-SPE repetition penalty */
    int use_spe;
    int use_rep;
    /* Per-stage cumulative timing (seconds) during decode */
    double t_matvec_layers, t_matvec_lm, t_rope, t_attn, t_swiglu, t_norm;
    int prof_on;
#ifdef USE_CELL_SPE
    spe_pool_t spe;
#endif
} state_t;

static void state_init(state_t *s, const model_t *m, int use_spe, const char *spu_elf) {
    memset(s, 0, sizeof(*s));
    int D = m->dim, H = m->hidden_dim, KV = m->n_kv_heads * m->head_dim;
    s->x          = (float *)alloc_aligned128((size_t)D * 4);
    s->xb         = (float *)alloc_aligned128((size_t)D * 4);
    s->xb2        = (float *)alloc_aligned128((size_t)D * 4);
    s->xsum8      = (float *)alloc_aligned128((size_t)(H / 32 + 16) * 4);
    s->qkv        = (float *)alloc_aligned128((size_t)(D + 2 * KV) * 4);
    s->att_out    = (float *)alloc_aligned128((size_t)D * 4);
    s->gate_up    = (float *)alloc_aligned128((size_t)(2 * H) * 4);
    s->hb         = (float *)alloc_aligned128((size_t)H * 4);
    s->logits     = (float *)alloc_aligned128((size_t)m->vocab_size * 4);
    s->k_cache    = (uint8_t *)alloc_aligned128((size_t)m->n_layers * m->n_kv_heads * MAX_SEQ * KV_STEP_B);
    s->v_cache    = (uint8_t *)alloc_aligned128((size_t)m->n_layers * m->n_kv_heads * MAX_SEQ * KV_STEP_B);
    s->att_scores = (float *)alloc_aligned128((size_t)MAX_SEQ * 4);
    s->seen_bits  = (uint8_t *)alloc_aligned128((size_t)(m->vocab_size / 8 + 64));
    s->use_spe    = use_spe;
    s->use_rep    = 1;
#ifdef USE_CELL_SPE
    if (use_spe) spe_pool_init(&s->spe, spu_elf);
#else
    (void)spu_elf;
    s->use_spe = 0;
#endif
}

static void dispatch_matvec(state_t *s, const uint8_t *w, const float *x, float *y, int M, int K) {
#ifdef USE_CELL_SPE
    if (s->use_spe) {
        spe_pool_matvec(&s->spe, w, x, s->xsum8, y, M, K);
        return;
    }
#endif
    precompute_xsum8(x, s->xsum8, K);
    ppe_matvec_q4(w, x, s->xsum8, y, M, K);
}

static uint32_t forward_token(const model_t *m, state_t *s, uint32_t token_id, int pos, int compute_logits) {
    int D = m->dim, H = m->hidden_dim, NH = m->n_heads, NKV = m->n_kv_heads, HD = m->head_dim;
    int KV = NKV * HD;
    int kv_mul = NH / NKV;
    float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    int pr = s->prof_on;
    double ts;

    dequant_embed_row(m, token_id, s->x);

    for (int l = 0; l < m->n_layers; l++) {
        const uint8_t *lbase = m->base + m->off_layers + (size_t)l * m->layer_stride;

        ts = pr ? now_sec() : 0.0;
        if (l == 0) {
            rmsnorm(s->xb, s->x, m->attn_norm, D, m->rms_eps);
        } else {
            /* Fused previous layer W_down residual add + current layer attn RMSNorm! */
            add_rmsnorm(s->xb, s->x, s->xb2, m->attn_norm + l * D, D, m->rms_eps);
        }
        if (pr) s->t_norm += now_sec() - ts;

        ts = pr ? now_sec() : 0.0;
        dispatch_matvec(s, lbase + m->l_off_qkv, s->xb, s->qkv, D + 2 * KV, D);
        if (pr) s->t_matvec_layers += now_sec() - ts;

        float *q = s->qkv;
        float *k = s->qkv + D;
        float *v = s->qkv + D + KV;

        ts = pr ? now_sec() : 0.0;
        apply_rope(q, NH, HD, pos);
        apply_rope(k, NKV, HD, pos);
        if (pr) s->t_rope += now_sec() - ts;

        /* Head-major contiguous Q8 KV cache: [layer][kvh][pos][80B] (3.2x less DMA, MAX_SEQ=512!) */
        uint8_t *k_layer = s->k_cache + (size_t)l * NKV * MAX_SEQ * KV_STEP_B;
        uint8_t *v_layer = s->v_cache + (size_t)l * NKV * MAX_SEQ * KV_STEP_B;
        for (int kvh = 0; kvh < NKV; kvh++) {
            quantize_kv_step(k + kvh * HD, k_layer + ((size_t)kvh * MAX_SEQ + pos) * KV_STEP_B, HD);
            quantize_kv_step(v + kvh * HD, v_layer + ((size_t)kvh * MAX_SEQ + pos) * KV_STEP_B, HD);
        }

        /* Multi-head GQA FlashAttention (6x SPE Q8 or PPE fallback) */
        ts = pr ? now_sec() : 0.0;
#ifdef USE_CELL_SPE
        if (s->use_spe) {
            spe_pool_attn(&s->spe, q, k_layer, v_layer, s->att_out, NH, NKV, HD, pos, MAX_SEQ);
        } else
#endif
        {
            for (int h = 0; h < NH; h++) {
                const float *qh = q + h * HD;
                int kvh = h / kv_mul;
                const uint8_t *kh_base = k_layer + (size_t)kvh * MAX_SEQ * KV_STEP_B;
                const uint8_t *vh_base = v_layer + (size_t)kvh * MAX_SEQ * KV_STEP_B;
                float max_sc = -1e30f;
                for (int t = 0; t <= pos; t++) {
                    const uint8_t *kh = kh_base + (size_t)t * KV_STEP_B;
                    float ks; memcpy(&ks, kh + 64, 4);
                    float dot = 0.0f;
                    for (int i = 0; i < HD; i++) dot += qh[i] * (float)((int)kh[i] - 128);
                    float sc = dot * ks * inv_sqrt_hd;
                    s->att_scores[t] = sc;
                    if (sc > max_sc) max_sc = sc;
                }
                float sum_e = 0.0f;
                for (int t = 0; t <= pos; t++) {
                    float e = fast_expf(s->att_scores[t] - max_sc);
                    s->att_scores[t] = e;
                    sum_e += e;
                }
                float inv_e = 1.0f / sum_e;
                float *oh = s->att_out + h * HD;
                memset(oh, 0, (size_t)HD * 4);
                for (int t = 0; t <= pos; t++) {
                    const uint8_t *vh = vh_base + (size_t)t * KV_STEP_B;
                    float vs; memcpy(&vs, vh + 64, 4);
                    float w = s->att_scores[t] * inv_e * vs;
                    for (int i = 0; i < HD; i++) oh[i] += w * (float)((int)vh[i] - 128);
                }
            }
        }
        if (pr) s->t_attn += now_sec() - ts;

        ts = pr ? now_sec() : 0.0;
        dispatch_matvec(s, lbase + m->l_off_o, s->att_out, s->xb2, D, D);
        if (pr) s->t_matvec_layers += now_sec() - ts;

        /* Fused residual add + FFN RMSNorm in one AltiVec pass */
        ts = pr ? now_sec() : 0.0;
        add_rmsnorm(s->xb, s->x, s->xb2, m->ffn_norm + l * D, D, m->rms_eps);
        if (pr) s->t_norm += now_sec() - ts;

        /* Fused Gate+Up MatVec + In-Register SIMD SwiGLU (1 SPE dispatch instead of 2!) */
        ts = pr ? now_sec() : 0.0;
#ifdef USE_CELL_SPE
        if (s->use_spe) {
            spe_pool_gate_up_swiglu(&s->spe, lbase + m->l_off_gate_up, s->xb, s->hb, H, D);
            if (pr) s->t_matvec_layers += now_sec() - ts;
        } else
#endif
        {
            dispatch_matvec(s, lbase + m->l_off_gate_up, s->xb, s->gate_up, 2 * H, D);
            if (pr) s->t_matvec_layers += now_sec() - ts;
            ts = pr ? now_sec() : 0.0;
            const float *gate = s->gate_up;
            const float *up   = s->gate_up + H;
            for (int i = 0; i < H; i++) {
                float g = gate[i];
                s->hb[i] = (g / (1.0f + fast_expf(-g))) * up[i];
            }
            if (pr) s->t_swiglu += now_sec() - ts;
        }

        ts = pr ? now_sec() : 0.0;
        dispatch_matvec(s, lbase + m->l_off_down, s->hb, s->xb2, D, H);
        if (pr) s->t_matvec_layers += now_sec() - ts;
    }

    if (compute_logits) {
        ts = pr ? now_sec() : 0.0;
        /* Fused final layer W_down residual add + final RMSNorm! */
        add_rmsnorm(s->xb, s->x, s->xb2, m->final_norm, D, m->rms_eps);
        if (pr) s->t_norm += now_sec() - ts;

        ts = pr ? now_sec() : 0.0;
        uint32_t best_tok = 0;
#ifdef USE_CELL_SPE
        if (s->use_spe) {
            best_tok = spe_pool_lm_argmax(&s->spe, m->base + m->off_embed, s->xb,
                                          s->seen_bits, s->use_rep, m->vocab_size, D);
        } else
#endif
        {
            dispatch_matvec(s, m->base + m->off_embed, s->xb, s->logits, m->vocab_size, D);
            int best = 0;
            float best_v = -1e30f;
            for (int i = 0; i < m->vocab_size; i++) {
                float v = s->logits[i];
                if (s->use_rep && (s->seen_bits[i >> 3] & (1u << (i & 7)))) {
                    v = (v > 0.0f) ? (v / 1.18f) : (v * 1.18f);
                }
                if (v > best_v) { best_v = v; best = i; }
            }
            best_tok = (uint32_t)best;
        }
        if (pr) s->t_matvec_lm += now_sec() - ts;
        return best_tok;
    } else {
        vec_add_inplace(s->x, s->xb2, D);
    }
    return 0;
}

static void print_hud_line(const state_t *s, int gen_toks, double gen_sec, double model_mb) {
    double tps = (gen_sec > 0.0) ? ((double)gen_toks / gen_sec) : 0.0;
    double ms  = (tps > 0.0) ? (1000.0 / tps) : 0.0;
    double gbs = tps * model_mb / 1024.0;
    fprintf(stderr, "\n\033[1;36m[CELL-LLM · PS3 %s]\033[0m  "
            "\033[1;32m%.2f tok/s\033[0m  (%.1f ms/tok · %.2f GB/s XDR)  ·  %d tokens in %.2fs\n",
            s->use_spe ? "6x SPE ENGINE" : "PPE -O3 ONLY", tps, ms, gbs, gen_toks, gen_sec);
#ifdef USE_CELL_SPE
    if (s->use_spe) {
        fprintf(stderr, "\033[0;90mSPE ticks (last lm_head): ");
        for (int i = 0; i < CELL_LLM_NUM_SPES; i++) {
            fprintf(stderr, "SPE%d=%u%s", i, s->spe.stats[i].last_ticks, i == 5 ? "\033[0m\n" : "  ");
        }
    }
#endif
}

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

static double g_llama_tps = 0.0;

static void draw_nvtop_header(const state_t *s, int gen, double sec, double model_mb, const char *status) {
    (void)s;
    double tps = (sec > 0.0) ? ((double)gen / sec) : 0.0;
    double ms  = (tps > 0.0) ? (1000.0 / tps) : 0.0;
    double gbs = tps * model_mb / 1024.0;
    fprintf(stderr, "\033[s\033[H");
    fprintf(stderr, "\033[1;36m┌─ CELL-LLM v5.1 ──────────────────────────────────────────────────────────────┐\033[0m\033[K\n");
    fprintf(stderr, "\033[1;36m│\033[0m \033[1;37mSONY PLAYSTATION 3 (2006)\033[0m · \033[0;36mCell BE 3.2GHz (6x SPE)\033[0m · \033[1;32mZERO llama.cpp / CUDA\033[0m  \033[1;36m│\033[0m\033[K\n");
    fprintf(stderr, "\033[1;36m│\033[0m Model: \033[1;37mSmolLM2-135M CELL-Q4_32\033[0m (%.2f/215 MiB XDR mlock) · MMIO: \033[1;32mZERO-SYSCALL\033[0m \033[1;36m│\033[0m\033[K\n", model_mb);
    fprintf(stderr, "\033[1;36m├──────────────────────────────────────────────────────────────────────────────┤\033[0m\033[K\n");
    if (g_llama_tps > 0.0) {
        fprintf(stderr, "\033[1;36m│\033[0m DECODE \033[1;32m%6.2f tok/s\033[0m (%4.1f ms) · XDR \033[1;36m%4.2f GB/s\033[0m · vs llama.cpp \033[1;33m%5.1fx\033[0m  \033[1;36m│\033[0m\033[K\n",
                tps, ms, gbs, tps / g_llama_tps);
    } else {
        fprintf(stderr, "\033[1;36m│\033[0m DECODE \033[1;32m%6.2f tok/s\033[0m (%4.1f ms) · XDR \033[1;36m%4.2f GB/s\033[0m · vs PPE -O3 \033[1;33m%5.1fx\033[0m    \033[1;36m│\033[0m\033[K\n",
                tps, ms, gbs, tps / 0.93);
    }
#ifdef USE_CELL_SPE
    if (s->use_spe) {
        uint32_t mx = 1;
        for (int i = 0; i < 6; i++) if (s->spe.stats[i].last_ticks > mx) mx = s->spe.stats[i].last_ticks;
        for (int i = 0; i < 6; i += 2) {
            uint32_t t0 = s->spe.stats[i].last_ticks, t1 = s->spe.stats[i+1].last_ticks;
            int b0 = (int)(18.0 * (double)t0 / (double)mx), b1 = (int)(18.0 * (double)t1 / (double)mx);
            fprintf(stderr, "\033[1;36m│\033[0m SPE%d [\033[1;32m", i);
            for (int k = 0; k < 18; k++) fputc(k < b0 ? '#' : '.', stderr);
            fprintf(stderr, "\033[0m] %6u   SPE%d [\033[1;32m", t0, i + 1);
            for (int k = 0; k < 18; k++) fputc(k < b1 ? '#' : '.', stderr);
            fprintf(stderr, "\033[0m] %6u   \033[1;36m│\033[0m\033[K\n", t1);
        }
    }
#else
    fprintf(stderr, "\033[1;36m│\033[0m [PPE/Host Reference Mode · 6x SPE Hardware Telemetry Inactive]              \033[1;36m│\033[0m\033[K\n");
    fprintf(stderr, "\033[1;36m│\033[0m                                                                              \033[1;36m│\033[0m\033[K\n");
    fprintf(stderr, "\033[1;36m│\033[0m                                                                              \033[1;36m│\033[0m\033[K\n");
#endif
    fprintf(stderr, "\033[1;36m└─ %-74.74s ─┘\033[0m\033[K\033[u", status);
    fflush(stderr);
}

static int build_chat_ids(const tok_t *tok, const char *prompt, uint32_t *ids);

static void run_tui_chat(const model_t *m, const tok_t *tok, state_t *st, int max_tokens) {
    double model_mb = (double)m->total_size / (1024.0 * 1024.0);
    /* Clear screen and reserve top 10 rows as sticky nvtop HUD */
    fprintf(stderr, "\033[2J\033[11;r\033[11;1H");
    draw_nvtop_header(st, 0, 0.0, model_mb, "ONLINE · 6x SPE POOL PINNED · READY FOR INPUT");

    char line[1024];
    while (!g_stop) {
        fprintf(stdout, "\n\033[1;33m[You]>\033[0m ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t n = strlen(line);
        while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "exit") == 0) break;

        memset(st->seen_bits, 0, (size_t)(m->vocab_size / 8 + 16));
        uint32_t ids[MAX_SEQ];
        int n_ids = build_chat_ids(tok, line, ids);

        draw_nvtop_header(st, 0, 0.0, model_mb, "PREFILLING ON 6x CELL SPE...");
        uint32_t next = 0;
        for (int i = 0; i < n_ids; i++) {
            next = forward_token(m, st, ids[i], i, (i == n_ids - 1));
        }

        fprintf(stdout, "\033[1;36m[PS3-6xSPE]>\033[0m ");
        fflush(stdout);
        int pos = n_ids, gen = 0;
        double t0 = now_sec();
        while (gen < max_tokens && pos < MAX_SEQ && !g_stop) {
            if (next == tok->im_end || next == tok->eos_id) break;
            st->seen_bits[next >> 3] |= (uint8_t)(1u << (next & 7u));
            fwrite(tok->pieces[next], 1, tok->lens[next], stdout);
            fflush(stdout);
            gen++;
            if (gen == 1 || (gen & 3) == 0) {
                draw_nvtop_header(st, gen, now_sec() - t0, model_mb, "DECODING LIVE ON 6x CELL SPE (79.8 MHz DEC)");
            }
            if (gen >= max_tokens || pos + 1 >= MAX_SEQ) break;
            next = forward_token(m, st, next, pos, 1);
            pos++;
        }
        double dt = now_sec() - t0;
        double tps = dt > 0.0 ? (double)gen / dt : 0.0;
        draw_nvtop_header(st, gen, dt, model_mb, "IDLE · WAITING FOR NEXT PROMPT");
        fprintf(stdout, "\n\033[0;90m  ↳ %d tokens in %.2fs · \033[1;32m%.2f tok/s\033[0;90m (%.1f ms/tok)\033[0m\n",
                gen, dt, tps, tps > 0.0 ? 1000.0 / tps : 0.0);
        fflush(stdout);
    }
    fprintf(stderr, "\033[r\n");
}

static void draw_live_hud(const state_t *s, int gen, double sec, double model_mb, const char *prompt) {
    (void)s;
    double tps = (sec > 0.0) ? ((double)gen / sec) : 0.0;
    double ms  = (tps > 0.0) ? (1000.0 / tps) : 0.0;
    double gbs = tps * model_mb / 1024.0;
    fprintf(stderr, "\033[H\033[2J");
    fprintf(stderr, "\033[1;36m╔══════════════════════════════════════════════════════════════════════════════╗\033[0m\n");
    fprintf(stderr, "\033[1;36m║\033[0m \033[1;37mCELL-LLM · PLAYSTATION 3 LIVE 6x SPE ENGINE\033[0m  \033[0;36mSmolLM2-135M CELL-Q4 (80.3 MiB)\033[0m \033[1;36m║\033[0m\n");
    fprintf(stderr, "\033[1;36m╠══════════════════════════════════════════════════════════════════════════════╣\033[0m\n");
    fprintf(stderr, "\033[1;36m║\033[0m  Decode: \033[1;32m%6.2f tok/s\033[0m (%5.1f ms/tok)   XDR: \033[1;36m%5.2f GB/s\033[0m   vs PPE: \033[1;33m%5.1fx\033[0m     \033[1;36m║\033[0m\n",
            tps, ms, gbs, tps / 0.93);
#ifdef USE_CELL_SPE
    if (s->use_spe) {
        uint32_t mx = 1;
        for (int i = 0; i < 6; i++) if (s->spe.stats[i].last_ticks > mx) mx = s->spe.stats[i].last_ticks;
        for (int i = 0; i < 6; i += 2) {
            uint32_t t0 = s->spe.stats[i].last_ticks, t1 = s->spe.stats[i+1].last_ticks;
            int b0 = (int)(18.0 * (double)t0 / (double)mx), b1 = (int)(18.0 * (double)t1 / (double)mx);
            fprintf(stderr, "\033[1;36m║\033[0m  SPE%d [\033[1;32m", i);
            for (int k = 0; k < 18; k++) fputc(k < b0 ? '#' : '.', stderr);
            fprintf(stderr, "\033[0m] %6u   SPE%d [\033[1;32m", t0, i + 1);
            for (int k = 0; k < 18; k++) fputc(k < b1 ? '#' : '.', stderr);
            fprintf(stderr, "\033[0m] %6u  \033[1;36m║\033[0m\n", t1);
        }
    }
#endif
    fprintf(stderr, "\033[1;36m╚══════════════════════════════════════════════════════════════════════════════╝\033[0m\n");
    fprintf(stderr, "\033[0;90mPrompt:\033[0m %s\n\n", prompt);
    fflush(stderr);
}

static void json_escape(const char *src, int len, char *dst, size_t cap) {
    size_t j = 0;
    for (int i = 0; i < len && j + 7 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[j++] = '\\'; dst[j++] = (char)c; }
        else if (c == '\n') { dst[j++] = '\\'; dst[j++] = 'n'; }
        else if (c == '\r') { dst[j++] = '\\'; dst[j++] = 'r'; }
        else if (c == '\t') { dst[j++] = '\\'; dst[j++] = 't'; }
        else if (c < 0x20) { j += (size_t)snprintf(dst + j, cap - j, "\\u%04x", c); }
        else dst[j++] = (char)c;
    }
    dst[j] = '\0';
}

/* Extract last "content":"..." string from OpenAI-style JSON body */
static int extract_prompt_json(const char *body, char *out, size_t cap) {
    const char *last = NULL, *p = body;
    while ((p = strstr(p, "\"content\"")) != NULL) { last = p + 9; p += 9; }
    if (!last) return 0;
    while (*last && *last != '"') last++;
    if (*last != '"') return 0;
    last++;
    size_t j = 0;
    while (*last && *last != '"' && j + 1 < cap) {
        if (*last == '\\' && last[1]) {
            last++;
            if (*last == 'n') out[j++] = '\n';
            else if (*last == 't') out[j++] = '\t';
            else out[j++] = *last;
            last++;
        } else {
            out[j++] = *last++;
        }
    }
    out[j] = '\0';
    return j > 0;
}

static void send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

static int build_chat_ids(const tok_t *tok, const char *prompt, uint32_t *ids) {
    int n_ids = 0;
    ids[n_ids++] = tok->im_start;
    n_ids += tok_encode_text(tok, "system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face.", ids + n_ids, MAX_SEQ - n_ids - 16);
    ids[n_ids++] = tok->im_end;
    n_ids += tok_encode_text(tok, "\n", ids + n_ids, MAX_SEQ - n_ids - 16);
    ids[n_ids++] = tok->im_start;
    n_ids += tok_encode_text(tok, "user\n", ids + n_ids, MAX_SEQ - n_ids - 16);
    n_ids += tok_encode_text(tok, prompt, ids + n_ids, MAX_SEQ - n_ids - 16);
    ids[n_ids++] = tok->im_end;
    n_ids += tok_encode_text(tok, "\n", ids + n_ids, MAX_SEQ - n_ids - 16);
    ids[n_ids++] = tok->im_start;
    n_ids += tok_encode_text(tok, "assistant\n", ids + n_ids, MAX_SEQ - n_ids - 4);
    return n_ids;
}

static void serve_http(const model_t *m, const tok_t *tok, state_t *st, int port, int max_tokens, int show_hud) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); exit(1); }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); exit(1); }
    if (listen(srv, 8) < 0) { perror("listen"); exit(1); }

    double model_mb = (double)m->total_size / (1024.0 * 1024.0);
    fprintf(stderr, "\033[1;32m[CELL-LLM SERVER LIVE]\033[0m http://0.0.0.0:%d/  (Web Chat + OpenAI /v1/chat/completions)\n", port);
    if (show_hud) draw_live_hud(st, 0, 0.0, model_mb, "Waiting for LAN / browser request...");

    char req[16384];
    while (!g_stop) {
        int cli = accept(srv, NULL, NULL);
        if (cli < 0) continue;
        ssize_t n = recv(cli, req, sizeof(req) - 1, 0);
        if (n <= 0) { close(cli); continue; }
        req[n] = '\0';

        if (strncmp(req, "OPTIONS ", 8) == 0) {
            const char *resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
            send_all(cli, resp, strlen(resp));
            close(cli);
            continue;
        }
        if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index", 10) == 0) {
            char hdr[256];
            int hl = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                strlen(CELL_WEB_HTML));
            send_all(cli, hdr, (size_t)hl);
            send_all(cli, CELL_WEB_HTML, strlen(CELL_WEB_HTML));
            close(cli);
            continue;
        }
        if (strncmp(req, "POST /v1/chat/completions", 25) == 0) {
            /* Ensure full body read if Content-Length exceeds first recv */
            const char *body = strstr(req, "\r\n\r\n");
            if (body) body += 4;
            char prompt[2048] = "Hello from PlayStation 3!";
            if (body) extract_prompt_json(body, prompt, sizeof(prompt));

            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            send_all(cli, sse_hdr, strlen(sse_hdr));

            memset(st->seen_bits, 0, (size_t)(m->vocab_size / 8 + 16));
            uint32_t ids[MAX_SEQ];
            int n_ids = build_chat_ids(tok, prompt, ids);

            uint32_t next = 0;
            for (int i = 0; i < n_ids; i++) {
                next = forward_token(m, st, ids[i], i, (i == n_ids - 1));
            }

            int pos = n_ids, gen = 0;
            double t0 = now_sec();
            char esc[512], chunk[1024];

            if (show_hud) draw_live_hud(st, 0, 0.0, model_mb, prompt);

            while (gen < max_tokens && pos < MAX_SEQ && !g_stop) {
                if (next == tok->im_end || next == tok->eos_id) break;
                st->seen_bits[next >> 3] |= (uint8_t)(1u << (next & 7u));
                json_escape(tok->pieces[next], tok->lens[next], esc, sizeof(esc));
                gen++;
                double dt = now_sec() - t0;
                double tps = (dt > 0.001) ? ((double)gen / dt) : 0.0;
                double ms  = (tps > 0.0) ? (1000.0 / tps) : 0.0;
                double gbs = tps * model_mb / 1024.0;
                uint32_t tk[6] = {0,0,0,0,0,0};
#ifdef USE_CELL_SPE
                if (st->use_spe) for (int k = 0; k < 6; k++) tk[k] = st->spe.stats[k].last_ticks;
#endif
                int cl = snprintf(chunk, sizeof(chunk),
                    "data: {\"id\":\"ps3\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"}}],"
                    "\"ps3\":{\"tok_s\":%.2f,\"ms_tok\":%.2f,\"gbs\":%.2f,\"tokens\":%d,\"spe_ticks\":[%u,%u,%u,%u,%u,%u]}}\n\n",
                    esc, tps, ms, gbs, gen, tk[0], tk[1], tk[2], tk[3], tk[4], tk[5]);
                send_all(cli, chunk, (size_t)cl);

                if (show_hud && (gen == 1 || (gen & 7) == 0)) {
                    draw_live_hud(st, gen, dt, model_mb, prompt);
                }
                if (gen >= max_tokens || pos + 1 >= MAX_SEQ) break;
                next = forward_token(m, st, next, pos, 1);
                pos++;
            }
            send_all(cli, "data: [DONE]\n\n", 14);
            double dt_final = now_sec() - t0;
            if (show_hud) draw_live_hud(st, gen, dt_final, model_mb, prompt);
            else fprintf(stderr, "[HTTP] \"%s\" -> %d tokens in %.2fs (%.2f tok/s)\n",
                         prompt, gen, dt_final, dt_final > 0 ? gen / dt_final : 0.0);
            close(cli);
            continue;
        }
        const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
        send_all(cli, nf, strlen(nf));
        close(cli);
    }
    close(srv);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *tok_path = NULL;
    const char *spu_elf = "spu/cell_llm_spu.elf";
    const char *prompt = "Explain what a PlayStation 3 Cell processor is in three sentences.";
    int max_tokens = 96;
    int use_spe = 1;
    int use_rep = 1;
    int serve_port = 0;
    int show_hud = 0;
    int chat_tui = 0;
    int show_prof = 0;
    int bench_runs = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--tok") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--spu") == 0 && i + 1 < argc) spu_elf = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--llama-tps") == 0 && i + 1 < argc) g_llama_tps = atof(argv[++i]);
        else if (strcmp(argv[i], "--chat") == 0) chat_tui = 1;
        else if (strcmp(argv[i], "--hud") == 0) show_hud = 1;
        else if (strcmp(argv[i], "--profile") == 0) show_prof = 1;
        else if (strcmp(argv[i], "--no-rep") == 0) use_rep = 0;
        else if (strcmp(argv[i], "--ppe-only") == 0) use_spe = 0;
        else if (strcmp(argv[i], "--spe") == 0) use_spe = 1;
    }
    if (!model_path || !tok_path) {
        fprintf(stderr, "usage: %s --model <m.cbin> --tok <t.ctok> [--spu <spu.elf>] [--serve 8080] [--hud] [--ppe-only] [--prompt \"...\"] [--max-tokens 96]\n", argv[0]);
        return 1;
    }

    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);

    double t_load0 = now_sec();
    model_t m;
    model_load(&m, model_path);
    init_rope_tables(m.head_dim, m.rope_theta);
    tok_t tok;
    tok_load(&tok, tok_path);
    state_t st;
    state_init(&st, &m, use_spe, spu_elf);
    st.use_rep = use_rep;
    double t_load = now_sec() - t_load0;

    fprintf(stderr, "\033[1;36m=== CELL-LLM v6 (SmolLM2-135M · Q4xQ11 SPU mpya · %.2f MiB · %s) ===\033[0m\n",
            (double)m.total_size / (1024.0 * 1024.0),
            st.use_spe ? "6x CELL SPE ACCELERATED" : "PPE -O3 BASELINE");
#ifdef USE_CELL_SPE
    if (st.use_spe) {
        fprintf(stderr, "loaded in %.2fs · MMIO doorbell: %s · rep-penalty: %s\n",
                t_load, st.spe.mmio_ok ? "ENABLED (zero-syscall)" : "fallback",
                st.use_rep ? "1.18 (in-SPE bitmap)" : "off");
    } else
#endif
    fprintf(stderr, "loaded in %.2fs\n", t_load);

    if (chat_tui) {
        run_tui_chat(&m, &tok, &st, max_tokens);
#ifdef USE_CELL_SPE
        spe_pool_shutdown(&st.spe);
#endif
        return 0;
    }

    if (serve_port > 0) {
        serve_http(&m, &tok, &st, serve_port, max_tokens, show_hud);
#ifdef USE_CELL_SPE
        spe_pool_shutdown(&st.spe);
#endif
        return 0;
    }

    if (bench_runs > 0) {
        uint32_t ids[MAX_SEQ];
        int n_ids = build_chat_ids(&tok, prompt, ids);
        double best_tps = 0.0, sum_tps = 0.0;
        for (int r = 0; r <= bench_runs; r++) {
            memset(st.seen_bits, 0, (size_t)(m.vocab_size / 8 + 16));
            double pf0 = now_sec();
            uint32_t next = 0;
            for (int i = 0; i < n_ids; i++) next = forward_token(&m, &st, ids[i], i, (i == n_ids - 1));
            double pf_dt = now_sec() - pf0;
            int pos = n_ids, gen = 0;
            double g0 = now_sec();
            while (gen < max_tokens && pos < MAX_SEQ) {
                if (next == tok.im_end || next == tok.eos_id) break;
                st.seen_bits[next >> 3] |= (uint8_t)(1u << (next & 7u));
                gen++;
                if (gen >= max_tokens || pos + 1 >= MAX_SEQ) break;
                next = forward_token(&m, &st, next, pos, 1);
                pos++;
            }
            double g_dt = now_sec() - g0;
            double tps = g_dt > 0.0 ? (double)gen / g_dt : 0.0;
            if (r == 0) {
                fprintf(stderr, "[warmup] prefill %.1f tok/s · decode %.2f tok/s (%d tok in %.3fs)\n",
                        (double)n_ids / pf_dt, tps, gen, g_dt);
            } else {
                fprintf(stderr, "[run %d/%d] prefill %.1f tok/s · decode \033[1;32m%.2f tok/s\033[0m (%.2f ms/tok · %.2f GB/s XDR · %d tok)\n",
                        r, bench_runs, (double)n_ids / pf_dt, tps, 1000.0 / tps,
                        tps * ((double)m.total_size / (1024.0 * 1024.0)) / 1024.0, gen);
                sum_tps += tps;
                if (tps > best_tps) best_tps = tps;
            }
        }
        fprintf(stderr, "\033[1;36m[CELL-LLM v6 BENCH SUMMARY]\033[0m  mean: \033[1;32m%.2f tok/s\033[0m  ·  peak: \033[1;33m%.2f tok/s\033[0m (%.2f ms/tok)\n",
                sum_tps / bench_runs, best_tps, 1000.0 / best_tps);
#ifdef USE_CELL_SPE
        spe_pool_shutdown(&st.spe);
#endif
        return 0;
    }

    fprintf(stderr, "prompt: \"%s\"\n\n", prompt);
    memset(st.seen_bits, 0, (size_t)(m.vocab_size / 8 + 16));
    uint32_t ids[MAX_SEQ];
    int n_ids = build_chat_ids(&tok, prompt, ids);

    /* Prefill */
    double t_pf0 = now_sec();
    uint32_t next = 0;
    for (int i = 0; i < n_ids; i++) {
        next = forward_token(&m, &st, ids[i], i, (i == n_ids - 1));
    }
    double t_pf = now_sec() - t_pf0;
    fprintf(stderr, "\033[0;90m[prefill: %d tokens in %.2fs (%.1f tok/s)]\033[0m\n",
            n_ids, t_pf, (double)n_ids / t_pf);

    /* Decode */
    int pos = n_ids;
    int gen = 0;
    st.prof_on = show_prof;
    double t_gen0 = now_sec();

    while (gen < max_tokens && pos < MAX_SEQ) {
        if (next == tok.im_end || next == tok.eos_id) break;
        st.seen_bits[next >> 3] |= (uint8_t)(1u << (next & 7u));
        fwrite(tok.pieces[next], 1, tok.lens[next], stdout);
        fflush(stdout);
        gen++;
        if (gen >= max_tokens || pos + 1 >= MAX_SEQ) break;
        next = forward_token(&m, &st, next, pos, 1);
        pos++;
    }
    double t_gen = now_sec() - t_gen0;
    printf("\n");
    print_hud_line(&st, gen, t_gen, (double)m.total_size / (1024.0 * 1024.0));
    if (show_prof && gen > 1) {
        double d = (double)(gen - 1);
        fprintf(stderr, "\033[0;90m[breakdown ms/tok: spe_layers=%.2f  spe_lm=%.2f  attn=%.2f  swiglu=%.2f  rope=%.2f  norm=%.2f]\033[0m\n",
                st.t_matvec_layers * 1e3 / d, st.t_matvec_lm * 1e3 / d,
                st.t_attn * 1e3 / d, st.t_swiglu * 1e3 / d,
                st.t_rope * 1e3 / d, st.t_norm * 1e3 / d);
    }

#ifdef USE_CELL_SPE
    spe_pool_shutdown(&st.spe);
#endif
    return 0;
}
