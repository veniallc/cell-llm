/*
 * convert_cellq4.c - Convert HuggingFace SmolLM2-135M-Instruct safetensors (BF16)
 * directly into big-endian 16-byte-DMA-aligned CELL-Q4_32 (.cbin) for PlayStation 3 SPEs.
 *
 * Matrix packing for Cell SPU (4-row tiles, group size 32):
 *   For a matrix [M x K] (M % 4 == 0, K % 32 == 0):
 *   Divided into M/4 tiles of 4 rows each.
 *   Each tile has K/32 groups; each group is 80 bytes (16B aligned):
 *     - 4x big-endian float scales[4] (16 bytes) for rows r0..r3
 *     - 4x big-endian vec_uint4 packed[4] (64 bytes):
 *         for row r in 0..3, word w in 0..3 (lane 0..3):
 *           nibble v in 0..7 (bits 4*v..4*v+3) stores weight at col (32*g + 4*v + w),
 *           quantized as u = clamp(round(val / scale) + 8, 0, 15).
 *   On Cell SPU, extracting vector v (cols 4*v..4*v+3) is literally:
 *     vec_uint4 nib = spu_and(spu_rlmask(pk, -(4*v)), spu_splats(15u));
 *     vec_float4 wf = spu_convtf(nib, 0);
 *   Zero shuffles, zero scalar unpack, 100% big-endian native on PS3!
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static uint32_t bswap32(uint32_t x) { return __builtin_bswap32(x); }
static inline uint64_t bswap64(uint64_t x) { return __builtin_bswap64(x); }

static uint32_t f32_to_be(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return bswap32(u);
}

static inline float bf16_to_f32(uint16_t bf) {
    uint32_t u = (uint32_t)bf << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    char name[128];
    uint64_t start;
    uint64_t end;
    int is_f32;
} tensor_t;

static tensor_t g_tensors[512];
static int g_ntensors = 0;

/* Minimal safetensors JSON header parser */
static void parse_header(const char *json, size_t len) {
    const char *p = json;
    const char *end = json + len;
    while (p < end) {
        const char *q = strchr(p, '"');
        if (!q || q >= end) break;
        const char *q2 = strchr(q + 1, '"');
        if (!q2 || q2 >= end) break;
        size_t klen = (size_t)(q2 - q - 1);
        const char *colon = q2 + 1;
        while (colon < end && (*colon == ' ' || *colon == '\n' || *colon == '\t' || *colon == '\r')) colon++;
        if (colon < end && *colon == ':') {
            const char *val = colon + 1;
            while (val < end && (*val == ' ' || *val == '\n' || *val == '\t' || *val == '\r')) val++;
            if (val < end && *val == '{' && klen > 0 && klen < 127 && strncmp(q + 1, "__metadata__", klen) != 0) {
                const char *doff = strstr(val, "\"data_offsets\"");
                const char *rbrace = strchr(val, '}');
                if (doff && rbrace && doff < rbrace) {
                    const char *lbr = strchr(doff, '[');
                    if (lbr && lbr < rbrace) {
                        uint64_t s = 0, e = 0;
                        if (sscanf(lbr + 1, "%llu , %llu", (unsigned long long *)&s, (unsigned long long *)&e) == 2) {
                            tensor_t *t = &g_tensors[g_ntensors++];
                            memcpy(t->name, q + 1, klen);
                            t->name[klen] = '\0';
                            t->start = s;
                            t->end = e;
                            const char *dt = strstr(val, "\"F32\"");
                            t->is_f32 = (dt && dt < rbrace) ? 1 : 0;
                            p = rbrace + 1;
                            continue;
                        }
                    }
                }
            }
        }
        p = q2 + 1;
    }
}

static const tensor_t *find_tensor(const char *name) {
    for (int i = 0; i < g_ntensors; i++) {
        if (strcmp(g_tensors[i].name, name) == 0) return &g_tensors[i];
    }
    fprintf(stderr, "FATAL: tensor not found: %s\n", name);
    exit(1);
}

static void load_f32_rows(const uint8_t *base, const tensor_t *t, float *dst, size_t count) {
    if (t->is_f32) {
        memcpy(dst, base + t->start, count * 4);
    } else {
        const uint16_t *src = (const uint16_t *)(base + t->start);
        for (size_t i = 0; i < count; i++) dst[i] = bf16_to_f32(src[i]);
    }
}

static void write_pad128(FILE *fp) {
    long pos = ftell(fp);
    long rem = pos & 127L;
    if (rem) {
        uint8_t z[128] = {0};
        fwrite(z, 1, (size_t)(128L - rem), fp);
    }
}

/* Quantize M x K matrix (already in float32 row-major) into CELL-Q4_32 big-endian */
static void write_q4_matrix(FILE *fp, const float *w, int M, int K, double *max_rel_err) {
    if ((M & 3) != 0 || (K & 31) != 0) {
        fprintf(stderr, "FATAL: bad dims M=%d K=%d\n", M, K);
        exit(1);
    }
    int n_groups = K / 32;
    uint32_t *buf = (uint32_t *)malloc((size_t)n_groups * 20 * sizeof(uint32_t));
    if (!buf) { perror("malloc"); exit(1); }

    double sq_err = 0.0, sq_ref = 0.0;

    for (int r0 = 0; r0 < M; r0 += 4) {
        uint32_t *out = buf;
        for (int g = 0; g < n_groups; g++) {
            float sc[4];
            uint32_t pk[4][4];
            memset(pk, 0, sizeof(pk));
            for (int r = 0; r < 4; r++) {
                const float *row = w + (size_t)(r0 + r) * (size_t)K + (size_t)g * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float a = fabsf(row[i]);
                    if (a > amax) amax = a;
                }
                float s = amax / 7.0f;
                float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                sc[r] = s;
                for (int v = 0; v < 8; v++) {
                    for (int lane = 0; lane < 4; lane++) {
                        float val = row[v * 4 + lane];
                        int q = (int)lrintf(val * inv);
                        if (q < -8) q = -8;
                        if (q > 7) q = 7;
                        uint32_t u = (uint32_t)(q + 8);
                        pk[r][lane] |= (u << (v * 4));
                        float recon = (float)q * s;
                        double d = (double)recon - (double)val;
                        sq_err += d * d;
                        sq_ref += (double)val * (double)val;
                    }
                }
            }
            for (int r = 0; r < 4; r++) *out++ = f32_to_be(sc[r]);
            for (int r = 0; r < 4; r++)
                for (int lane = 0; lane < 4; lane++)
                    *out++ = bswap32(pk[r][lane]);
        }
        fwrite(buf, sizeof(uint32_t), (size_t)n_groups * 20, fp);
    }
    free(buf);
    double rel = (sq_ref > 0.0) ? sqrt(sq_err / sq_ref) : 0.0;
    if (rel > *max_rel_err) *max_rel_err = rel;
}

static void write_f32_vec_be(FILE *fp, const float *v, int n) {
    uint32_t *be = (uint32_t *)malloc((size_t)n * 4);
    for (int i = 0; i < n; i++) be[i] = f32_to_be(v[i]);
    fwrite(be, 4, (size_t)n, fp);
    free(be);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <model.safetensors> <out.cbin>\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    fstat(fd, &st);
    const uint8_t *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, map, 8);
    parse_header((const char *)(map + 8), (size_t)hdr_len);
    const uint8_t *data = map + 8 + hdr_len;
    printf("parsed %d tensors (header %llu bytes)\n", g_ntensors, (unsigned long long)hdr_len);

    const int D = 576, M_FFN = 1536, L = 30, NH = 9, NKV = 3, HD = 64, V = 49152;
    const int KV = NKV * HD; /* 192 */
    const int QKV = D + 2 * KV; /* 960 */

    FILE *fp = fopen(argv[2], "wb");
    if (!fp) { perror("fopen"); return 1; }

    /* Reserve 256-byte header (filled at end) */
    uint32_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    fwrite(hdr, 4, 64, fp);

    double max_err = 0.0;
    float *tmp = (float *)malloc((size_t)V * (size_t)D * sizeof(float));

    /* 1. Tied embed / lm_head [49152 x 576] */
    write_pad128(fp);
    uint64_t off_embed = (uint64_t)ftell(fp);
    load_f32_rows(data, find_tensor("model.embed_tokens.weight"), tmp, (size_t)V * D);
    write_q4_matrix(fp, tmp, V, D, &max_err);

    /* 2. Norms (all 61 fp32 vectors: 30 attn_norm, 30 ffn_norm, 1 final_norm) */
    write_pad128(fp);
    uint64_t off_norms = (uint64_t)ftell(fp);
    char tname[128];
    for (int l = 0; l < L; l++) {
        snprintf(tname, sizeof(tname), "model.layers.%d.input_layernorm.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp, D);
        write_f32_vec_be(fp, tmp, D);
        snprintf(tname, sizeof(tname), "model.layers.%d.post_attention_layernorm.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp, D);
        write_f32_vec_be(fp, tmp, D);
    }
    load_f32_rows(data, find_tensor("model.norm.weight"), tmp, D);
    write_f32_vec_be(fp, tmp, D);

    /* 3. Layers: each layer has 4 fused 128B-aligned Q4 matrices:
     *    W_qkv [960 x 576], W_o [576 x 576], W_gate_up [3072 x 576], W_down [576 x 1536] */
    write_pad128(fp);
    uint64_t off_layers = (uint64_t)ftell(fp);
    uint64_t layer_stride = 0;

    for (int l = 0; l < L; l++) {
        uint64_t lstart = (uint64_t)ftell(fp);
        /* Fused QKV [960 x 576] */
        snprintf(tname, sizeof(tname), "model.layers.%d.self_attn.q_proj.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp, (size_t)D * D);
        snprintf(tname, sizeof(tname), "model.layers.%d.self_attn.k_proj.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp + (size_t)D * D, (size_t)KV * D);
        snprintf(tname, sizeof(tname), "model.layers.%d.self_attn.v_proj.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp + (size_t)(D + KV) * D, (size_t)KV * D);
        write_q4_matrix(fp, tmp, QKV, D, &max_err);
        write_pad128(fp);

        /* W_o [576 x 576] */
        snprintf(tname, sizeof(tname), "model.layers.%d.self_attn.o_proj.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp, (size_t)D * D);
        write_q4_matrix(fp, tmp, D, D, &max_err);
        write_pad128(fp);

        /* Fused gate + up [3072 x 576] */
        snprintf(tname, sizeof(tname), "model.layers.%d.mlp.gate_proj.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp, (size_t)M_FFN * D);
        snprintf(tname, sizeof(tname), "model.layers.%d.mlp.up_proj.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp + (size_t)M_FFN * D, (size_t)M_FFN * D);
        write_q4_matrix(fp, tmp, 2 * M_FFN, D, &max_err);
        write_pad128(fp);

        /* W_down [576 x 1536] */
        snprintf(tname, sizeof(tname), "model.layers.%d.mlp.down_proj.weight", l);
        load_f32_rows(data, find_tensor(tname), tmp, (size_t)D * M_FFN);
        write_q4_matrix(fp, tmp, D, M_FFN, &max_err);
        write_pad128(fp);

        uint64_t lsize = (uint64_t)ftell(fp) - lstart;
        if (l == 0) layer_stride = lsize;
        else if (lsize != layer_stride) {
            fprintf(stderr, "FATAL: layer stride mismatch %llu vs %llu\n",
                    (unsigned long long)lsize, (unsigned long long)layer_stride);
            return 1;
        }
    }

    uint64_t total_size = (uint64_t)ftell(fp);

    /* Fill 256-byte big-endian header */
    hdr[0] = bswap32(0x434C4C4Du); /* "CLLM" */
    hdr[1] = bswap32(1u);          /* version */
    hdr[2] = bswap32((uint32_t)D);
    hdr[3] = bswap32((uint32_t)M_FFN);
    hdr[4] = bswap32((uint32_t)L);
    hdr[5] = bswap32((uint32_t)NH);
    hdr[6] = bswap32((uint32_t)NKV);
    hdr[7] = bswap32((uint32_t)HD);
    hdr[8] = bswap32((uint32_t)V);
    hdr[9] = bswap32(32u);         /* group_size */
    hdr[10] = f32_to_be(1e-5f);    /* rms_eps */
    hdr[11] = f32_to_be(100000.0f);/* rope_theta */
    /* 64-bit offsets stored as hi/lo big-endian u32 pairs */
    hdr[12] = bswap32((uint32_t)(off_embed >> 32));
    hdr[13] = bswap32((uint32_t)(off_embed & 0xFFFFFFFFu));
    hdr[14] = bswap32((uint32_t)(off_norms >> 32));
    hdr[15] = bswap32((uint32_t)(off_norms & 0xFFFFFFFFu));
    hdr[16] = bswap32((uint32_t)(off_layers >> 32));
    hdr[17] = bswap32((uint32_t)(off_layers & 0xFFFFFFFFu));
    hdr[18] = bswap32((uint32_t)(layer_stride >> 32));
    hdr[19] = bswap32((uint32_t)(layer_stride & 0xFFFFFFFFu));
    hdr[20] = bswap32((uint32_t)(total_size >> 32));
    hdr[21] = bswap32((uint32_t)(total_size & 0xFFFFFFFFu));

    fseek(fp, 0, SEEK_SET);
    fwrite(hdr, 4, 64, fp);
    fclose(fp);
    free(tmp);
    munmap((void *)map, (size_t)st.st_size);
    close(fd);

    printf("SUCCESS: wrote %s (%.2f MiB, layer_stride=%llu B, max_q4_rel_err=%.4f)\n",
           argv[2], (double)total_size / (1024.0 * 1024.0),
           (unsigned long long)layer_stride, max_err);
    return 0;
}
