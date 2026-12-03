/*
 * cell_llm_spu.c - Dual-issue Cell Broadband Engine SPE worker:
 *   - CELL_CMD_MATVEC : 4-row CELL-Q4_32 matvec (ODD-pipe shufb + EVEN-pipe FMA, 16 KiB double-buffered DMA)
 *   - CELL_CMD_SWIGLU : 4-wide SIMD SiLU(gate) * up across all 6 SPEs
 *   - CELL_CMD_ATTN   : Online FlashAttention-2 (GQA, head_dim=64) across all 6 SPEs
 */
#include "../include/cell_llm_ipc.h"
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <stdint.h>

#define MAX_K         2048u
#define MAX_GROUPS    (MAX_K / 32u)
#define W_BUF_BYTES   16384u
#define MAX_OUT_CHUNK 1024u

#define TAG_CTRL  0u
#define TAG_W0    1u
#define TAG_W1    2u
#define TAG_W2    3u
#define TAG_PUT0  4u
#define TAG_PUT1  5u
#define TAG_PUT2  6u

static cell_spe_init_t g_init __attribute__((aligned(128)));
static cell_job_t      g_job  __attribute__((aligned(128)));
static cell_spe_stat_t g_stat __attribute__((aligned(128)));

static vec_float4 g_x[MAX_K / 4u]                __attribute__((aligned(128)));
static float      g_xsum8[MAX_GROUPS + 16u]      __attribute__((aligned(128)));
static uint8_t    g_wbuf[3][W_BUF_BYTES]         __attribute__((aligned(128)));
static vec_float4 g_ybuf[3][MAX_OUT_CHUNK / 4u]  __attribute__((aligned(128)));
static uint8_t    g_seen[1024u]                  __attribute__((aligned(128))); /* 8192 vocab bits/SPE */

/* Dedicated double buffers for FlashAttention K/V chunks (32 timesteps * 64 floats = 8 KiB each) */
#define ATTN_BLK 32u
static vec_float4 g_kbuf[2][ATTN_BLK * 16u]      __attribute__((aligned(128)));
static vec_float4 g_vbuf[2][ATTN_BLK * 16u]      __attribute__((aligned(128)));
static vec_float4 g_qvec[16u]                    __attribute__((aligned(128)));
static vec_float4 g_ovec[16u]                    __attribute__((aligned(128)));

static inline void dma_wait(uint32_t mask) {
    mfc_write_tag_mask(mask);
    mfc_read_tag_status_all();
}

/* Fast 4-wide SIMD expf on Cell SPU (~2e-7 rel err on [-87, 88]) */
static inline vec_float4 spu_fast_expf(vec_float4 x) {
    const vec_float4 lo   = spu_splats(-87.0f);
    const vec_float4 hi   = spu_splats(88.0f);
    const vec_float4 log2e = spu_splats(1.4426950408889634f);
    const vec_float4 ln2  = spu_splats(0.6931471805599453f);
    const vec_float4 half = spu_splats(0.5f);
    const vec_float4 nhalf = spu_splats(-0.5f);
    const vec_float4 zero = spu_splats(0.0f);
    const vec_float4 c1   = spu_splats(1.0f);
    const vec_float4 c2   = spu_splats(0.5f);
    const vec_float4 c3   = spu_splats(0.16666667f);
    const vec_float4 c4   = spu_splats(0.041666668f);
    const vec_float4 c5   = spu_splats(0.008333334f);
    const vec_int4   bias = spu_splats(127);

    vec_uint4 under = spu_cmpgt(lo, x);
    x = spu_sel(x, lo, under);
    x = spu_sel(x, hi, spu_cmpgt(x, hi));

    vec_float4 fx = spu_mul(x, log2e);
    vec_float4 rnd = spu_sel(nhalf, half, spu_cmpgt(fx, zero));
    vec_int4 k = spu_convts(spu_add(fx, rnd), 0);
    vec_float4 kf = spu_convtf(k, 0);
    vec_float4 r = spu_nmsub(kf, ln2, x);

    vec_float4 p = spu_madd(r, c5, c4);
    p = spu_madd(r, p, c3);
    p = spu_madd(r, p, c2);
    p = spu_madd(r, p, c1);
    p = spu_madd(r, p, c1);

    vec_float4 pow2k = (vec_float4)spu_sl(spu_add(k, bias), 23u);
    vec_float4 res = spu_mul(p, pow2k);
    return spu_sel(res, zero, under);
}

static inline vec_float4 spu_fast_recip(vec_float4 a) {
    vec_float4 y = spu_re(a);
    const vec_float4 one = spu_splats(1.0f);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    return y;
}

static inline float hsum_f4(vec_float4 v) {
    vec_float4 s1 = spu_add(v, spu_rlqwbyte(v, 8));
    vec_float4 s2 = spu_add(s1, spu_rlqwbyte(s1, 4));
    return spu_extract(s2, 0);
}

static inline float scalar_fast_expf(float x) {
    return spu_extract(spu_fast_expf(spu_splats(x)), 0);
}

/* ==================== CELL_CMD_MATVEC (8-accum software-pipelined) ==================== */
static inline vec_float4 matvec_4rows(const vec_uint4 *tile, uint32_t n_groups) {
    const vec_uint4 mask0f = spu_splats(0x0F0F0F0Fu);
    const vec_uint4 vzero  = spu_splats(0u);

    const vec_uchar16 p_b3 = { 0,0,0,19, 0,0,0,23, 0,0,0,27, 0,0,0,31 };
    const vec_uchar16 p_b2 = { 0,0,0,18, 0,0,0,22, 0,0,0,26, 0,0,0,30 };
    const vec_uchar16 p_b1 = { 0,0,0,17, 0,0,0,21, 0,0,0,25, 0,0,0,29 };
    const vec_uchar16 p_b0 = { 0,0,0,16, 0,0,0,20, 0,0,0,24, 0,0,0,28 };

    const vec_uchar16 sh_lo = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
    const vec_uchar16 sh_hi = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
    const vec_uchar16 sh_p0 = { 0,1,2,3, 4,5,6,7, 16,17,18,19, 20,21,22,23 };
    const vec_uchar16 sh_p1 = { 8,9,10,11, 12,13,14,15, 24,25,26,27, 28,29,30,31 };

    vec_float4 total = spu_splats(0.0f);
    const vec_float4 *xp = g_x;

    #pragma GCC unroll 2
    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 scales = (vec_float4)tile[0];
        vec_uint4 pk0 = tile[1];
        vec_uint4 pk1 = tile[2];
        vec_uint4 pk2 = tile[3];
        vec_uint4 pk3 = tile[4];
        tile += 5;

        vec_uint4 lo0 = spu_and(pk0, mask0f);
        vec_uint4 lo1 = spu_and(pk1, mask0f);
        vec_uint4 lo2 = spu_and(pk2, mask0f);
        vec_uint4 lo3 = spu_and(pk3, mask0f);

        vec_uint4 hi0 = spu_and(spu_rlmask(pk0, -4), mask0f);
        vec_uint4 hi1 = spu_and(spu_rlmask(pk1, -4), mask0f);
        vec_uint4 hi2 = spu_and(spu_rlmask(pk2, -4), mask0f);
        vec_uint4 hi3 = spu_and(spu_rlmask(pk3, -4), mask0f);

        vec_float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        vec_float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        xp += 8;

        /* Software-pipelined: issue 4 cuflt ahead of 4 mul/madd with dual accumulators a0..3 & b0..3 */
        vec_float4 w0 = spu_convtf(spu_shuffle(vzero, lo0, p_b3), 0);
        vec_float4 w1 = spu_convtf(spu_shuffle(vzero, lo1, p_b3), 0);
        vec_float4 w2 = spu_convtf(spu_shuffle(vzero, lo2, p_b3), 0);
        vec_float4 w3 = spu_convtf(spu_shuffle(vzero, lo3, p_b3), 0);
        vec_float4 u0 = spu_convtf(spu_shuffle(vzero, hi0, p_b3), 0);
        vec_float4 u1 = spu_convtf(spu_shuffle(vzero, hi1, p_b3), 0);
        vec_float4 u2 = spu_convtf(spu_shuffle(vzero, hi2, p_b3), 0);
        vec_float4 u3 = spu_convtf(spu_shuffle(vzero, hi3, p_b3), 0);

        vec_float4 a0 = spu_mul(w0, x0);
        vec_float4 a1 = spu_mul(w1, x0);
        vec_float4 a2 = spu_mul(w2, x0);
        vec_float4 a3 = spu_mul(w3, x0);
        vec_float4 b0 = spu_mul(u0, x1);
        vec_float4 b1 = spu_mul(u1, x1);
        vec_float4 b2 = spu_mul(u2, x1);
        vec_float4 b3 = spu_mul(u3, x1);

        w0 = spu_convtf(spu_shuffle(vzero, lo0, p_b2), 0);
        w1 = spu_convtf(spu_shuffle(vzero, lo1, p_b2), 0);
        w2 = spu_convtf(spu_shuffle(vzero, lo2, p_b2), 0);
        w3 = spu_convtf(spu_shuffle(vzero, lo3, p_b2), 0);
        u0 = spu_convtf(spu_shuffle(vzero, hi0, p_b2), 0);
        u1 = spu_convtf(spu_shuffle(vzero, hi1, p_b2), 0);
        u2 = spu_convtf(spu_shuffle(vzero, hi2, p_b2), 0);
        u3 = spu_convtf(spu_shuffle(vzero, hi3, p_b2), 0);

        a0 = spu_madd(w0, x2, a0);
        a1 = spu_madd(w1, x2, a1);
        a2 = spu_madd(w2, x2, a2);
        a3 = spu_madd(w3, x2, a3);
        b0 = spu_madd(u0, x3, b0);
        b1 = spu_madd(u1, x3, b1);
        b2 = spu_madd(u2, x3, b2);
        b3 = spu_madd(u3, x3, b3);

        w0 = spu_convtf(spu_shuffle(vzero, lo0, p_b1), 0);
        w1 = spu_convtf(spu_shuffle(vzero, lo1, p_b1), 0);
        w2 = spu_convtf(spu_shuffle(vzero, lo2, p_b1), 0);
        w3 = spu_convtf(spu_shuffle(vzero, lo3, p_b1), 0);
        u0 = spu_convtf(spu_shuffle(vzero, hi0, p_b1), 0);
        u1 = spu_convtf(spu_shuffle(vzero, hi1, p_b1), 0);
        u2 = spu_convtf(spu_shuffle(vzero, hi2, p_b1), 0);
        u3 = spu_convtf(spu_shuffle(vzero, hi3, p_b1), 0);

        a0 = spu_madd(w0, x4, a0);
        a1 = spu_madd(w1, x4, a1);
        a2 = spu_madd(w2, x4, a2);
        a3 = spu_madd(w3, x4, a3);
        b0 = spu_madd(u0, x5, b0);
        b1 = spu_madd(u1, x5, b1);
        b2 = spu_madd(u2, x5, b2);
        b3 = spu_madd(u3, x5, b3);

        w0 = spu_convtf(spu_shuffle(vzero, lo0, p_b0), 0);
        w1 = spu_convtf(spu_shuffle(vzero, lo1, p_b0), 0);
        w2 = spu_convtf(spu_shuffle(vzero, lo2, p_b0), 0);
        w3 = spu_convtf(spu_shuffle(vzero, lo3, p_b0), 0);
        u0 = spu_convtf(spu_shuffle(vzero, hi0, p_b0), 0);
        u1 = spu_convtf(spu_shuffle(vzero, hi1, p_b0), 0);
        u2 = spu_convtf(spu_shuffle(vzero, hi2, p_b0), 0);
        u3 = spu_convtf(spu_shuffle(vzero, hi3, p_b0), 0);

        a0 = spu_madd(w0, x6, a0);
        a1 = spu_madd(w1, x6, a1);
        a2 = spu_madd(w2, x6, a2);
        a3 = spu_madd(w3, x6, a3);
        b0 = spu_madd(u0, x7, b0);
        b1 = spu_madd(u1, x7, b1);
        b2 = spu_madd(u2, x7, b2);
        b3 = spu_madd(u3, x7, b3);

        a0 = spu_add(a0, b0);
        a1 = spu_add(a1, b1);
        a2 = spu_add(a2, b2);
        a3 = spu_add(a3, b3);

        vec_float4 t0 = spu_shuffle(a0, a1, sh_lo);
        vec_float4 t1 = spu_shuffle(a0, a1, sh_hi);
        vec_float4 t2 = spu_shuffle(a2, a3, sh_lo);
        vec_float4 t3 = spu_shuffle(a2, a3, sh_hi);

        vec_float4 c0 = spu_shuffle(t0, t2, sh_p0);
        vec_float4 c1 = spu_shuffle(t0, t2, sh_p1);
        vec_float4 c2 = spu_shuffle(t1, t3, sh_p0);
        vec_float4 c3 = spu_shuffle(t1, t3, sh_p1);

        vec_float4 rsum = spu_add(spu_add(c0, c1), spu_add(c2, c3));
        vec_float4 adj  = spu_sub(rsum, spu_splats(g_xsum8[g]));
        total = spu_madd(adj, scales, total);
    }
    return total;
}

static void compute_xsum8_spu(uint32_t n_groups) {
    const vec_float4 *xp = g_x;
    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 s0 = spu_add(spu_add(xp[0], xp[1]), spu_add(xp[2], xp[3]));
        vec_float4 s1 = spu_add(spu_add(xp[4], xp[5]), spu_add(xp[6], xp[7]));
        g_xsum8[g] = 8.0f * hsum_f4(spu_add(s0, s1));
        xp += 8;
    }
}

static void run_matvec(int argmax_only) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    /* Precomputed by PPE to eliminate 32-cycle SPU software integer divisions */
    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;

    uint32_t x_bytes = K * 4u;
    mfc_get(g_x, g_job.ea_x, x_bytes, TAG_CTRL, 0, 0);
    int use_rep = (argmax_only && g_job.ea_xsum8 != 0ULL && g_job.p2 != 0u);
    if (use_rep) {
        /* Each SPE owns 8192 vocab rows = 1024 bytes of the seen-token bitmap */
        uint32_t seen_bytes = (tiles_per_spe >> 1);
        uint32_t seen_off   = g_init.spe_id * seen_bytes;
        mfc_get(g_seen, g_job.ea_xsum8 + seen_off, (seen_bytes + 15u) & ~15u, TAG_CTRL, 0, 0);
    }

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_y = g_job.ea_y + (uint64_t)tile_start * 16ULL;

    /* 3-deep DMA pipeline: prime up to 2 weight batches immediately */
    uint32_t rem_tiles = tiles_per_spe;
    uint32_t slot_tiles[3] = {0, 0, 0};

    for (uint32_t s = 0; s < 2u && rem_tiles > 0; s++) {
        uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
        mfc_get(g_wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem_tiles -= take;
        slot_tiles[s] = take;
    }

    /* Wait for x and compute x_sum8 in SIMD while 2 weight DMAs are in flight! */
    dma_wait(1u << TAG_CTRL);
    compute_xsum8_spu(n_groups);

    uint32_t cur = 0;
    uint32_t put_in_flight = 0;

    float best_v = -1e30f;
    uint32_t best_i = tile_start * 4u;
    uint32_t row_base = tile_start * 4u;
    uint32_t local_row = 0;
    const float rep_pen = 1.18f;
    const float inv_rep = 1.0f / 1.18f;

    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        slot_tiles[cur] = 0;

        /* Issue prefetch into slot (cur + 2) % 3 to keep 2 DMAs in flight */
        uint32_t pf = (cur + 2u == 3u) ? 0u : (cur + 2u == 4u ? 1u : cur + 2u);
        if (rem_tiles > 0) {
            uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
            mfc_get(g_wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem_tiles -= take;
            slot_tiles[pf] = take;
        }

        uint32_t wmask = 1u << (TAG_W0 + cur);
        if (!argmax_only && (put_in_flight & (1u << cur))) {
            wmask |= 1u << (TAG_PUT0 + cur);
        }
        dma_wait(wmask);

        const uint8_t *wp = g_wbuf[cur];
        if (argmax_only) {
            for (uint32_t t = 0; t < cur_tiles; t++) {
                vec_float4 r = matvec_4rows((const vec_uint4 *)wp, n_groups);
                wp += tile_bytes;
                float v0 = spu_extract(r, 0);
                float v1 = spu_extract(r, 1);
                float v2 = spu_extract(r, 2);
                float v3 = spu_extract(r, 3);
                if (use_rep) {
                    uint32_t bits = (g_seen[local_row >> 3] >> (local_row & 7u)) & 15u;
                    if (bits) {
                        if (bits & 1u) v0 = (v0 > 0.0f) ? (v0 * inv_rep) : (v0 * rep_pen);
                        if (bits & 2u) v1 = (v1 > 0.0f) ? (v1 * inv_rep) : (v1 * rep_pen);
                        if (bits & 4u) v2 = (v2 > 0.0f) ? (v2 * inv_rep) : (v2 * rep_pen);
                        if (bits & 8u) v3 = (v3 > 0.0f) ? (v3 * inv_rep) : (v3 * rep_pen);
                    }
                }
                if (v0 > best_v) { best_v = v0; best_i = row_base + 0; }
                if (v1 > best_v) { best_v = v1; best_i = row_base + 1; }
                if (v2 > best_v) { best_v = v2; best_i = row_base + 2; }
                if (v3 > best_v) { best_v = v3; best_i = row_base + 3; }
                row_base += 4u;
                local_row += 4u;
            }
        } else {
            vec_float4 *yp = g_ybuf[cur];
            for (uint32_t t = 0; t < cur_tiles; t++) {
                yp[t] = matvec_4rows((const vec_uint4 *)wp, n_groups);
                wp += tile_bytes;
            }
            uint32_t out_bytes = cur_tiles * 16u;
            mfc_put(g_ybuf[cur], ea_y, out_bytes, TAG_PUT0 + cur, 0, 0);
            ea_y += (uint64_t)out_bytes;
            put_in_flight |= (1u << cur);
        }

        cur = (cur == 2u) ? 0u : (cur + 1u);
    }

    if (argmax_only) {
        g_stat.best_idx = best_i;
        g_stat.best_val = best_v;
    } else {
        uint32_t pmask = 0;
        if (put_in_flight & 1u) pmask |= (1u << TAG_PUT0);
        if (put_in_flight & 2u) pmask |= (1u << TAG_PUT1);
        if (put_in_flight & 4u) pmask |= (1u << TAG_PUT2);
        if (pmask) dma_wait(pmask);
    }

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + x_bytes;
    g_stat.total_flops += 2ULL * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

/* ==================== CELL_CMD_SWIGLU ==================== */
static void run_swiglu(void) {
    uint32_t H = g_job.M; /* 1536 -> 256 floats/SPE = 64 vec_float4 = 1024 B */
    uint32_t per_spe = H / g_job.spe_count;
    uint32_t off_bytes = g_init.spe_id * per_spe * 4u;
    uint32_t bytes = per_spe * 4u;
    uint32_t nvec = per_spe >> 2;

    vec_float4 *gate = (vec_float4 *)g_wbuf[0];
    vec_float4 *up   = (vec_float4 *)g_wbuf[1];
    vec_float4 *out  = g_ybuf[0];

    mfc_get(gate, g_job.ea_w + off_bytes, bytes, TAG_W0, 0, 0);
    mfc_get(up,   g_job.ea_x + off_bytes, bytes, TAG_W0, 0, 0);
    dma_wait(1u << TAG_W0);

    const vec_float4 one = spu_splats(1.0f);
    const vec_float4 neg = spu_splats(-1.0f);
    for (uint32_t i = 0; i < nvec; i++) {
        vec_float4 g = gate[i];
        vec_float4 e = spu_fast_expf(spu_mul(g, neg));
        vec_float4 sig = spu_fast_recip(spu_add(one, e));
        out[i] = spu_mul(spu_mul(g, sig), up[i]);
    }

    mfc_put(out, g_job.ea_y + off_bytes, bytes, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);
}

/* ==================== CELL_CMD_ATTN (Online FlashAttention-2) ==================== */
static void run_attn(void) {
    uint32_t n_heads    = g_job.M;
    uint32_t seq_len    = g_job.K + 1u;
    uint32_t n_kv_heads = g_job.p0;
    uint32_t max_seq    = g_job.p1;
    uint32_t kv_mul     = n_heads / n_kv_heads;
    const float inv_sqrt_hd = 0.125f; /* 1 / sqrt(64) */
    uint64_t kv_head_bytes = (uint64_t)max_seq * 256ULL; /* 64 floats * 4B = 256B/step */

    for (uint32_t h = g_init.spe_id; h < n_heads; h += g_job.spe_count) {
        uint32_t kvh = h / kv_mul;
        uint64_t ea_k_base = g_job.ea_x     + (uint64_t)kvh * kv_head_bytes;
        uint64_t ea_v_base = g_job.ea_xsum8 + (uint64_t)kvh * kv_head_bytes;

        /* Fetch Q[h] (256 B = 16 vec_float4) */
        mfc_get(g_qvec, g_job.ea_w + (uint64_t)h * 256ULL, 256u, TAG_CTRL, 0, 0);

        /* Prime first K/V block */
        uint32_t cur_n = seq_len > ATTN_BLK ? ATTN_BLK : seq_len;
        uint32_t t_done = 0;
        uint32_t next_t = cur_n;
        mfc_get(g_kbuf[0], ea_k_base, cur_n * 256u, TAG_W0, 0, 0);
        mfc_get(g_vbuf[0], ea_v_base, cur_n * 256u, TAG_W0, 0, 0);

        dma_wait(1u << TAG_CTRL);

        float run_max = -1e30f;
        float run_sum = 0.0f;
        for (uint32_t j = 0; j < 16u; j++) g_ovec[j] = spu_splats(0.0f);

        uint32_t cur = 0;
        for (;;) {
            uint32_t next = cur ^ 1u;
            uint32_t rem = seq_len - next_t;
            uint32_t next_n = 0;
            if (rem > 0) {
                next_n = rem > ATTN_BLK ? ATTN_BLK : rem;
                uint64_t off = (uint64_t)next_t * 256ULL;
                mfc_get(g_kbuf[next], ea_k_base + off, next_n * 256u, TAG_W0 + next, 0, 0);
                mfc_get(g_vbuf[next], ea_v_base + off, next_n * 256u, TAG_W0 + next, 0, 0);
            }

            dma_wait(1u << (TAG_W0 + cur));

            /* Compute scores for this block of up to 32 timesteps */
            float scores[ATTN_BLK];
            float blk_max = -1e30f;
            const vec_float4 *kp = g_kbuf[cur];
            for (uint32_t b = 0; b < cur_n; b++) {
                vec_float4 d0 = spu_mul(g_qvec[0], kp[0]);
                vec_float4 d1 = spu_mul(g_qvec[1], kp[1]);
                vec_float4 d2 = spu_mul(g_qvec[2], kp[2]);
                vec_float4 d3 = spu_mul(g_qvec[3], kp[3]);
                d0 = spu_madd(g_qvec[4],  kp[4],  d0);
                d1 = spu_madd(g_qvec[5],  kp[5],  d1);
                d2 = spu_madd(g_qvec[6],  kp[6],  d2);
                d3 = spu_madd(g_qvec[7],  kp[7],  d3);
                d0 = spu_madd(g_qvec[8],  kp[8],  d0);
                d1 = spu_madd(g_qvec[9],  kp[9],  d1);
                d2 = spu_madd(g_qvec[10], kp[10], d2);
                d3 = spu_madd(g_qvec[11], kp[11], d3);
                d0 = spu_madd(g_qvec[12], kp[12], d0);
                d1 = spu_madd(g_qvec[13], kp[13], d1);
                d2 = spu_madd(g_qvec[14], kp[14], d2);
                d3 = spu_madd(g_qvec[15], kp[15], d3);
                kp += 16;
                float sc = hsum_f4(spu_add(spu_add(d0, d1), spu_add(d2, d3))) * inv_sqrt_hd;
                scores[b] = sc;
                if (sc > blk_max) blk_max = sc;
            }

            /* Online FlashAttention rescale */
            float new_max = blk_max > run_max ? blk_max : run_max;
            if (t_done > 0 && new_max > run_max) {
                float alpha = scalar_fast_expf(run_max - new_max);
                vec_float4 va = spu_splats(alpha);
                run_sum *= alpha;
                for (uint32_t j = 0; j < 16u; j++) g_ovec[j] = spu_mul(g_ovec[j], va);
            }
            run_max = new_max;

            const vec_float4 *vp = g_vbuf[cur];
            for (uint32_t b = 0; b < cur_n; b++) {
                float w = scalar_fast_expf(scores[b] - run_max);
                run_sum += w;
                vec_float4 vw = spu_splats(w);
                for (uint32_t j = 0; j < 16u; j++) {
                    g_ovec[j] = spu_madd(vw, vp[j], g_ovec[j]);
                }
                vp += 16;
            }

            t_done += cur_n;
            if (next_n == 0) break;
            cur = next;
            cur_n = next_n;
            next_t += next_n;
        }

        /* Normalize output vector and write back */
        vec_float4 inv = spu_fast_recip(spu_splats(run_sum));
        for (uint32_t j = 0; j < 16u; j++) g_ovec[j] = spu_mul(g_ovec[j], inv);

        mfc_put(g_ovec, g_job.ea_y + (uint64_t)h * 256ULL, 256u, TAG_PUT0, 0, 0);
        dma_wait(1u << TAG_PUT0);
    }
}

int main(unsigned long long speid, unsigned long long argp, unsigned long long envp) {
    (void)speid;
    (void)envp;

    mfc_get(&g_init, argp, sizeof(g_init), TAG_CTRL, 0, 0);
    dma_wait(1u << TAG_CTRL);

    g_stat.spe_id = g_init.spe_id;
    g_stat.last_ticks = 0;
    g_stat.total_ticks = 0;
    g_stat.total_bytes = 0;
    g_stat.total_flops = 0;
    g_stat.jobs_done = 0;

    uint64_t my_stat_ea = g_init.ea_stats + (uint64_t)g_init.spe_id * sizeof(cell_spe_stat_t);

    spu_write_out_mbox(0xCAFE0000u | g_init.spe_id);

    for (;;) {
        uint32_t seq = spu_read_in_mbox();
        mfc_get(&g_job, g_init.ea_job, sizeof(g_job), TAG_CTRL, 0, 0);
        dma_wait(1u << TAG_CTRL);

        if (g_job.cmd == CELL_CMD_SHUTDOWN) {
            mfc_put(&g_stat, my_stat_ea, sizeof(g_stat), TAG_CTRL, 0, 0);
            dma_wait(1u << TAG_CTRL);
            spu_write_out_mbox(seq);
            break;
        }

        spu_write_decrementer(0xFFFFFFFFu);
        uint32_t t0 = spu_read_decrementer();

        if (g_job.cmd == CELL_CMD_MATVEC) {
            run_matvec(0);
        } else if (g_job.cmd == CELL_CMD_LM_ARGMAX) {
            run_matvec(1);
        } else if (g_job.cmd == CELL_CMD_SWIGLU) {
            run_swiglu();
        } else if (g_job.cmd == CELL_CMD_ATTN) {
            run_attn();
        }

        uint32_t t1 = spu_read_decrementer();
        uint32_t dt = t0 - t1;
        if (g_job.cmd == CELL_CMD_LM_ARGMAX || (g_job.cmd == CELL_CMD_MATVEC && g_job.M >= 4096u)) {
            g_stat.last_ticks = dt;
            g_stat.total_ticks += dt;
            mfc_put(&g_stat, my_stat_ea, sizeof(g_stat), TAG_CTRL, 0, 0);
            dma_wait(1u << TAG_CTRL);
        } else {
            g_stat.total_ticks += dt;
        }

        spu_write_out_mbox(seq);
    }
    return 0;
}
