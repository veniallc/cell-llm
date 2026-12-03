/*
 * cell_llm_spu.c - v6 Bare-Metal Cell Broadband Engine SPE worker:
 *   - CELL_CMD_MATVEC         : Q4 x Q11 integer mpya/mpyhha matvec (0 cuflt, 0 rotm, 16 shufb, 3-deep 16 KiB DMA)
 *   - CELL_CMD_LM_ARGMAX      : Tied LM head + branchless SIMD argmax + 1 KiB/SPE rep-penalty bitmap
 *   - CELL_CMD_GATE_UP_SWIGLU : Fused gate+up matvec + in-register SIMD SiLU(gate)*up (saves 30 dispatches/tok)
 *   - CELL_CMD_SWIGLU         : Standalone 4-wide SIMD SiLU(gate)*up
 *   - CELL_CMD_ATTN           : Online FlashAttention-2 (GQA, head_dim=64) across all 6 SPEs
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
#define TAG_W3    4u
#define TAG_PUT0  5u
#define TAG_PUT1  6u
#define TAG_PUT2  7u
#define TAG_PUT3  8u

static cell_spe_init_t g_init __attribute__((aligned(128)));
static cell_job_t      g_job  __attribute__((aligned(128)));
static cell_spe_stat_t g_stat __attribute__((aligned(128)));

static vec_float4 g_x[MAX_K / 2u]                                  __attribute__((aligned(128))); /* 16 KiB: holds 4x576 in 1 DMA! */
/* Quantized Q11 activation buffers for up to CELL_MAX_BATCH tokens: [0] is also used by B=1 */
static vec_short8 g_xq_b[CELL_MAX_BATCH][MAX_GROUPS * 4u]          __attribute__((aligned(128)));
static vec_int4   g_xsum128_v[CELL_MAX_BATCH][MAX_GROUPS]          __attribute__((aligned(128)));
static vec_float4 g_xscale_v[CELL_MAX_BATCH][MAX_GROUPS]           __attribute__((aligned(128)));
#define g_xq (g_xq_b[0])

static uint8_t    g_wbuf[4][W_BUF_BYTES]                           __attribute__((aligned(128)));
static vec_float4 g_ybuf_b[CELL_MAX_BATCH][MAX_OUT_CHUNK / 4u]     __attribute__((aligned(128)));
#define g_ybuf      (g_ybuf_b[0])
static vec_float4 g_gate_ls[512u]                                  __attribute__((aligned(128))); /* B=1: 2048 rows; B=4: 4x512 rows */
static uint8_t    g_seen[1024u]                                    __attribute__((aligned(128))); /* 8192 vocab bits/SPE */

/* Dedicated double buffers for Q8 FlashAttention K/V chunks (128 timesteps * 80B = 10,240B = 80*128B each!) */
#define ATTN_BLK    128u
#define KV_STEP_B   80u   /* 64 uint8 (q+128) + 1 float scale + 12B pad (16B aligned) */
static uint8_t    g_kbuf[2][ATTN_BLK * KV_STEP_B]                  __attribute__((aligned(128)));
static uint8_t    g_vbuf[2][ATTN_BLK * KV_STEP_B]                  __attribute__((aligned(128)));
static vec_float4 g_qvec_b[CELL_MAX_BATCH][32u]                    __attribute__((aligned(128))); /* up to 4x2 Q heads */
static vec_float4 g_ovec_b[CELL_MAX_BATCH][32u]                    __attribute__((aligned(128))); /* up to 4x2 O heads */
#define g_qvec      (g_qvec_b[0])
#define g_ovec      (g_ovec_b[0])

static inline void dma_wait(uint32_t mask) {
    mfc_write_tag_mask(mask);
    mfc_read_tag_status_all();
}

/* Fast 4-wide SIMD expf on Cell SPU (~2e-7 rel err on [-87, 88]) */
static inline vec_float4 spu_fast_expf(vec_float4 x) {
    const vec_float4 lo    = spu_splats(-87.0f);
    const vec_float4 hi    = spu_splats(88.0f);
    const vec_float4 log2e = spu_splats(1.4426950408889634f);
    const vec_float4 ln2   = spu_splats(0.6931471805599453f);
    const vec_float4 half  = spu_splats(0.5f);
    const vec_float4 nhalf = spu_splats(-0.5f);
    const vec_float4 zero  = spu_splats(0.0f);
    const vec_float4 c1    = spu_splats(1.0f);
    const vec_float4 c2    = spu_splats(0.5f);
    const vec_float4 c3    = spu_splats(0.16666667f);
    const vec_float4 c4    = spu_splats(0.041666668f);
    const vec_float4 c5    = spu_splats(0.008333334f);
    const vec_int4   bias  = spu_splats(127);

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

static inline int32_t hsum_i4(vec_int4 v) {
    vec_int4 s1 = spu_add(v, spu_rlqwbyte(v, 8));
    vec_int4 s2 = spu_add(s1, spu_rlqwbyte(s1, 4));
    return spu_extract(s2, 0);
}

static inline float hmax_f4(vec_float4 v) {
    vec_float4 v1 = spu_rlqwbyte(v, 8);
    v = spu_sel(v1, v, spu_cmpgt(v, v1));
    vec_float4 v2 = spu_rlqwbyte(v, 4);
    v = spu_sel(v2, v, spu_cmpgt(v, v2));
    return spu_extract(v, 0);
}

static inline float scalar_fast_expf(float x) {
    return spu_extract(spu_fast_expf(spu_splats(x)), 0);
}

/*
 * Quantize input vector x (n_groups * 32 floats) to Q11 signed int16 pairs
 * tailored for zero-cuflt Cell SPU mpya + mpyhha dot products:
 *   - xl0, xl1 store (q << 4) in [-32752, +32752] to match unshifted (pk & 0x0F)
 *   - xh0, xh1 store (q)      in [ -2047,  +2047] to match unshifted (pk & 0xF0) = 16*hi
 * Both halves share the exact factor 16 -> zero rotm shifts and 11-bit precision (0.05%)!
 */
static void quantize_x_spu_from(const vec_float4 *xp, uint32_t slot, uint32_t n_groups) {
    const vec_uint4  absmask = spu_splats(0x7FFFFFFFu);
    const vec_float4 zero    = spu_splats(0.0f);
    const vec_float4 half    = spu_splats(0.5f);
    const vec_float4 nhalf   = spu_splats(-0.5f);
    const vec_uchar16 pack_s16 = {
         2, 3, 18,19,
         6, 7, 22,23,
        10,11, 26,27,
        14,15, 30,31
    };

    vec_short8 *qp    = g_xq_b[slot];
    vec_int4   *xs128 = g_xsum128_v[slot];
    vec_float4 *xsc   = g_xscale_v[slot];

    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        vec_float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        xp += 8;

        vec_float4 a0 = (vec_float4)spu_and((vec_uint4)x0, absmask);
        vec_float4 a1 = (vec_float4)spu_and((vec_uint4)x1, absmask);
        vec_float4 a2 = (vec_float4)spu_and((vec_uint4)x2, absmask);
        vec_float4 a3 = (vec_float4)spu_and((vec_uint4)x3, absmask);
        vec_float4 a4 = (vec_float4)spu_and((vec_uint4)x4, absmask);
        vec_float4 a5 = (vec_float4)spu_and((vec_uint4)x5, absmask);
        vec_float4 a6 = (vec_float4)spu_and((vec_uint4)x6, absmask);
        vec_float4 a7 = (vec_float4)spu_and((vec_uint4)x7, absmask);

        vec_float4 m0 = spu_sel(a1, a0, spu_cmpgt(a0, a1));
        vec_float4 m1 = spu_sel(a3, a2, spu_cmpgt(a2, a3));
        vec_float4 m2 = spu_sel(a5, a4, spu_cmpgt(a4, a5));
        vec_float4 m3 = spu_sel(a7, a6, spu_cmpgt(a6, a7));
        vec_float4 m4 = spu_sel(m1, m0, spu_cmpgt(m0, m1));
        vec_float4 m5 = spu_sel(m3, m2, spu_cmpgt(m2, m3));
        float max_abs = hmax_f4(spu_sel(m5, m4, spu_cmpgt(m4, m5)));

        float inv = (max_abs > 1e-30f) ? (2047.0f * spu_extract(spu_fast_recip(spu_splats(max_abs)), 0)) : 0.0f;
        xsc[g] = spu_splats(max_abs * (1.0f / 32752.0f));
        vec_float4 vinv = spu_splats(inv);

        vec_float4 f0 = spu_mul(x0, vinv);
        vec_float4 f1 = spu_mul(x1, vinv);
        vec_float4 f2 = spu_mul(x2, vinv);
        vec_float4 f3 = spu_mul(x3, vinv);
        vec_float4 f4 = spu_mul(x4, vinv);
        vec_float4 f5 = spu_mul(x5, vinv);
        vec_float4 f6 = spu_mul(x6, vinv);
        vec_float4 f7 = spu_mul(x7, vinv);

        vec_int4 q0 = spu_convts(spu_add(f0, spu_sel(nhalf, half, spu_cmpgt(f0, zero))), 0);
        vec_int4 q1 = spu_convts(spu_add(f1, spu_sel(nhalf, half, spu_cmpgt(f1, zero))), 0);
        vec_int4 q2 = spu_convts(spu_add(f2, spu_sel(nhalf, half, spu_cmpgt(f2, zero))), 0);
        vec_int4 q3 = spu_convts(spu_add(f3, spu_sel(nhalf, half, spu_cmpgt(f3, zero))), 0);
        vec_int4 q4 = spu_convts(spu_add(f4, spu_sel(nhalf, half, spu_cmpgt(f4, zero))), 0);
        vec_int4 q5 = spu_convts(spu_add(f5, spu_sel(nhalf, half, spu_cmpgt(f5, zero))), 0);
        vec_int4 q6 = spu_convts(spu_add(f6, spu_sel(nhalf, half, spu_cmpgt(f6, zero))), 0);
        vec_int4 q7 = spu_convts(spu_add(f7, spu_sel(nhalf, half, spu_cmpgt(f7, zero))), 0);

        vec_int4 s0 = spu_add(spu_add(q0, q1), spu_add(q2, q3));
        vec_int4 s1 = spu_add(spu_add(q4, q5), spu_add(q6, q7));
        xs128[g] = spu_splats(hsum_i4(spu_add(s0, s1)) << 7);

        /* Lo nibble activations pre-shifted by << 4; Hi nibble activations unshifted */
        qp[0] = (vec_short8)spu_shuffle(spu_sl(q0, 4u), spu_sl(q2, 4u), pack_s16);
        qp[1] = (vec_short8)spu_shuffle(spu_sl(q4, 4u), spu_sl(q6, 4u), pack_s16);
        qp[2] = (vec_short8)spu_shuffle(q1, q3, pack_s16);
        qp[3] = (vec_short8)spu_shuffle(q5, q7, pack_s16);
        qp += 4;
    }
}

static inline void quantize_x_spu(uint32_t n_groups) {
    quantize_x_spu_from(g_x, 0u, n_groups);
}

static void fetch_and_quantize_x_batch(uint32_t B, uint32_t K, uint32_t n_groups) {
    uint32_t x_bytes = K * 4u;
    uint32_t tot_bytes = B * x_bytes;
    if (tot_bytes <= 16384u) {
        /* Single MFC DMA for all B tokens (e.g., 4 x 576 = 9,216 B in 1 transfer!) */
        mfc_get(g_x, g_job.ea_x, tot_bytes, TAG_CTRL, 0, 0);
        dma_wait(1u << TAG_CTRL);
        for (uint32_t b = 0; b < B; b++) {
            quantize_x_spu_from(g_x + b * (K >> 2), b, n_groups);
        }
    } else {
        /* 2 tokens per DMA for large K (e.g., 2 x 1536 = 12,288 B -> only 2 DMAs!) */
        uint32_t done = 0;
        while (done < B) {
            uint32_t take = (B - done >= 2u && 2u * x_bytes <= 16384u) ? 2u : 1u;
            mfc_get(g_x, g_job.ea_x + (uint64_t)done * (uint64_t)x_bytes, take * x_bytes, TAG_CTRL, 0, 0);
            dma_wait(1u << TAG_CTRL);
            for (uint32_t j = 0; j < take; j++) {
                quantize_x_spu_from(g_x + j * (K >> 2), done + j, n_groups);
            }
            done += take;
        }
    }
    /* Zero unused slots up to 4 so B=3 can safely use fast matvec_4rows_b4! */
    for (uint32_t b = B; b < CELL_MAX_BATCH; b++) {
        for (uint32_t g = 0; g < n_groups; g++) {
            g_xsum128_v[b][g] = spu_splats(0);
            g_xscale_v[b][g]  = spu_splats(0.0f);
        }
    }
}

/*
 * v6 Integer Q4 x Q11 matvec_4rows:
 *   - 0 spu_convtf (cuflt) on weights (down from 32!)
 *   - 0 spu_rlmask (rotm) on packed nibbles (down from 4!)
 *   - 16 spu_shuffle per 4x32 tile (down from 32!)
 *   - 8 dual int32 accumulators (a0..a3, b0..b3) hiding full 7-cycle mpya/mpyhha latency!
 */
static inline vec_float4 matvec_4rows(const vec_uint4 *tile, uint32_t n_groups) {
    const vec_uint4 mask0f = spu_splats(0x0F0F0F0Fu);
    const vec_uint4 maskf0 = spu_splats(0xF0F0F0F0u);
    const vec_uint4 vzero  = spu_splats(0u);

    const vec_uchar16 sh_32 = { 0,19, 0,18,  0,23, 0,22,  0,27, 0,26,  0,31, 0,30 };
    const vec_uchar16 sh_10 = { 0,17, 0,16,  0,21, 0,20,  0,25, 0,24,  0,29, 0,28 };

    const vec_uchar16 sh_lo = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
    const vec_uchar16 sh_hi = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
    const vec_uchar16 sh_p0 = { 0,1,2,3, 4,5,6,7, 16,17,18,19, 20,21,22,23 };
    const vec_uchar16 sh_p1 = { 8,9,10,11, 12,13,14,15, 24,25,26,27, 28,29,30,31 };

    vec_float4 total = spu_splats(0.0f);
    const vec_short8 *qp = g_xq;

    #pragma GCC unroll 2
    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 scales = (vec_float4)tile[0];
        vec_uint4 pk0 = tile[1];
        vec_uint4 pk1 = tile[2];
        vec_uint4 pk2 = tile[3];
        vec_uint4 pk3 = tile[4];
        tile += 5;

        vec_short8 xl0 = qp[0], xl1 = qp[1], xh0 = qp[2], xh1 = qp[3];
        qp += 4;

        vec_uint4 lo0 = spu_and(pk0, mask0f);
        vec_uint4 lo1 = spu_and(pk1, mask0f);
        vec_uint4 lo2 = spu_and(pk2, mask0f);
        vec_uint4 lo3 = spu_and(pk3, mask0f);

        vec_uint4 hi0 = spu_and(pk0, maskf0);
        vec_uint4 hi1 = spu_and(pk1, maskf0);
        vec_uint4 hi2 = spu_and(pk2, maskf0);
        vec_uint4 hi3 = spu_and(pk3, maskf0);

        /* Pass 1: lo bytes [3,2] -> 8 halfwords per row -> mule (even) + mulo (odd) */
        vec_short8 w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_32);
        vec_short8 w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_32);
        vec_short8 w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_32);
        vec_short8 w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_32);

        vec_int4 a0 = spu_mule(w0, xl0);
        vec_int4 a1 = spu_mule(w1, xl0);
        vec_int4 a2 = spu_mule(w2, xl0);
        vec_int4 a3 = spu_mule(w3, xl0);
        vec_int4 b0 = spu_mulo(w0, xl0);
        vec_int4 b1 = spu_mulo(w1, xl0);
        vec_int4 b2 = spu_mulo(w2, xl0);
        vec_int4 b3 = spu_mulo(w3, xl0);

        /* Pass 2: lo bytes [1,0] */
        w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_10);

        a0 = spu_mhhadd(w0, xl1, a0);
        a1 = spu_mhhadd(w1, xl1, a1);
        a2 = spu_mhhadd(w2, xl1, a2);
        a3 = spu_mhhadd(w3, xl1, a3);
        b0 = spu_madd(w0, xl1, b0);
        b1 = spu_madd(w1, xl1, b1);
        b2 = spu_madd(w2, xl1, b2);
        b3 = spu_madd(w3, xl1, b3);

        /* Pass 3: hi bytes [3,2] (unshifted 16*hi) */
        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_32);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_32);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_32);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_32);

        a0 = spu_mhhadd(w0, xh0, a0);
        a1 = spu_mhhadd(w1, xh0, a1);
        a2 = spu_mhhadd(w2, xh0, a2);
        a3 = spu_mhhadd(w3, xh0, a3);
        b0 = spu_madd(w0, xh0, b0);
        b1 = spu_madd(w1, xh0, b1);
        b2 = spu_madd(w2, xh0, b2);
        b3 = spu_madd(w3, xh0, b3);

        /* Pass 4: hi bytes [1,0] (unshifted 16*hi) */
        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_10);

        a0 = spu_mhhadd(w0, xh1, a0);
        a1 = spu_mhhadd(w1, xh1, a1);
        a2 = spu_mhhadd(w2, xh1, a2);
        a3 = spu_mhhadd(w3, xh1, a3);
        b0 = spu_madd(w0, xh1, b0);
        b1 = spu_madd(w1, xh1, b1);
        b2 = spu_madd(w2, xh1, b2);
        b3 = spu_madd(w3, xh1, b3);

        /* Combine dual accumulators and 4x4 transpose int32 sums */
        a0 = spu_add(a0, b0);
        a1 = spu_add(a1, b1);
        a2 = spu_add(a2, b2);
        a3 = spu_add(a3, b3);

        vec_int4 t0 = spu_shuffle(a0, a1, sh_lo);
        vec_int4 t1 = spu_shuffle(a0, a1, sh_hi);
        vec_int4 t2 = spu_shuffle(a2, a3, sh_lo);
        vec_int4 t3 = spu_shuffle(a2, a3, sh_hi);

        vec_int4 c0 = spu_shuffle(t0, t2, sh_p0);
        vec_int4 c1 = spu_shuffle(t0, t2, sh_p1);
        vec_int4 c2 = spu_shuffle(t1, t3, sh_p0);
        vec_int4 c3 = spu_shuffle(t1, t3, sh_p1);

        vec_int4 rsum = spu_add(spu_add(c0, c1), spu_add(c2, c3));
        vec_int4 adj_i = spu_sub(rsum, g_xsum128_v[0][g]);
        vec_float4 eff_s = spu_mul(scales, g_xscale_v[0][g]);
        total = spu_madd(spu_convtf(adj_i, 0), eff_s, total);
    }
    return total;
}

/*
 * v7.1 Register-Blocked B=4 Integer Q4 x Q11 GEMM Microkernel (matvec_4rows_b4):
 *   - Unpacks each 4x32 CELL-Q4_32 weight tile ONCE and multiplies against 4 tokens simultaneously!
 *   - Pre-splatted vec_int4/vec_float4 xsum128 & xscale (zero rotqby+shufb scalar splats!)
 *   - 16 single-register int32 accumulators (a00..a33): hides 7-cycle SPU multiply latency with 0 stalls!
 *   - Unrolled by 2 groups so TRANSPOSE_SCALE_ACC of group g overlaps with group g+1!
 */
#define TRANSPOSE_SCALE_ACC(A0, A1, A2, A3, SLOT, TOT) do { \
    vec_int4 _t0 = spu_shuffle(A0, A1, sh_lo); \
    vec_int4 _t1 = spu_shuffle(A0, A1, sh_hi); \
    vec_int4 _t2 = spu_shuffle(A2, A3, sh_lo); \
    vec_int4 _t3 = spu_shuffle(A2, A3, sh_hi); \
    vec_int4 _c0 = spu_shuffle(_t0, _t2, sh_p0); \
    vec_int4 _c1 = spu_shuffle(_t0, _t2, sh_p1); \
    vec_int4 _c2 = spu_shuffle(_t1, _t3, sh_p0); \
    vec_int4 _c3 = spu_shuffle(_t1, _t3, sh_p1); \
    vec_int4 _rs = spu_add(spu_add(_c0, _c1), spu_add(_c2, _c3)); \
    vec_int4 _aj = spu_sub(_rs, g_xsum128_v[SLOT][g]); \
    vec_float4 _es = spu_mul(scales, g_xscale_v[SLOT][g]); \
    TOT = spu_madd(spu_convtf(_aj, 0), _es, TOT); \
} while (0)

static void __attribute__((noinline)) matvec_4rows_b4(const vec_uint4 *tile, uint32_t n_groups,
                                                      vec_float4 *out0, vec_float4 *out1,
                                                      vec_float4 *out2, vec_float4 *out3) {
    const vec_uint4 mask0f = spu_splats(0x0F0F0F0Fu);
    const vec_uint4 maskf0 = spu_splats(0xF0F0F0F0u);
    const vec_uint4 vzero  = spu_splats(0u);

    const vec_uchar16 sh_32 = { 0,19, 0,18,  0,23, 0,22,  0,27, 0,26,  0,31, 0,30 };
    const vec_uchar16 sh_10 = { 0,17, 0,16,  0,21, 0,20,  0,25, 0,24,  0,29, 0,28 };
    const vec_uchar16 sh_lo = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
    const vec_uchar16 sh_hi = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
    const vec_uchar16 sh_p0 = { 0,1,2,3, 4,5,6,7, 16,17,18,19, 20,21,22,23 };
    const vec_uchar16 sh_p1 = { 8,9,10,11, 12,13,14,15, 24,25,26,27, 28,29,30,31 };

    vec_float4 tot0 = spu_splats(0.0f);
    vec_float4 tot1 = spu_splats(0.0f);
    vec_float4 tot2 = spu_splats(0.0f);
    vec_float4 tot3 = spu_splats(0.0f);

    const vec_short8 *qp0 = g_xq_b[0];
    const vec_short8 *qp1 = g_xq_b[1];
    const vec_short8 *qp2 = g_xq_b[2];
    const vec_short8 *qp3 = g_xq_b[3];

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
        vec_uint4 hi0 = spu_and(pk0, maskf0);
        vec_uint4 hi1 = spu_and(pk1, maskf0);
        vec_uint4 hi2 = spu_and(pk2, maskf0);
        vec_uint4 hi3 = spu_and(pk3, maskf0);

        /* Pass 1: lo [3,2] */
        vec_short8 w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_32);
        vec_short8 w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_32);
        vec_short8 w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_32);
        vec_short8 w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_32);
        vec_short8 x0 = qp0[0], x1 = qp1[0], x2 = qp2[0], x3 = qp3[0];

        vec_int4 a00 = spu_mule(w0, x0), a01 = spu_mule(w1, x0), a02 = spu_mule(w2, x0), a03 = spu_mule(w3, x0);
        vec_int4 a10 = spu_mule(w0, x1), a11 = spu_mule(w1, x1), a12 = spu_mule(w2, x1), a13 = spu_mule(w3, x1);
        vec_int4 a20 = spu_mule(w0, x2), a21 = spu_mule(w1, x2), a22 = spu_mule(w2, x2), a23 = spu_mule(w3, x2);
        vec_int4 a30 = spu_mule(w0, x3), a31 = spu_mule(w1, x3), a32 = spu_mule(w2, x3), a33 = spu_mule(w3, x3);

        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);
        a20 = spu_madd(w0, x2, a20); a21 = spu_madd(w1, x2, a21); a22 = spu_madd(w2, x2, a22); a23 = spu_madd(w3, x2, a23);
        a30 = spu_madd(w0, x3, a30); a31 = spu_madd(w1, x3, a31); a32 = spu_madd(w2, x3, a32); a33 = spu_madd(w3, x3, a33);

        /* Pass 2: lo [1,0] */
        w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_10);
        x0 = qp0[1]; x1 = qp1[1]; x2 = qp2[1]; x3 = qp3[1];

        a00 = spu_mhhadd(w0, x0, a00); a01 = spu_mhhadd(w1, x0, a01); a02 = spu_mhhadd(w2, x0, a02); a03 = spu_mhhadd(w3, x0, a03);
        a10 = spu_mhhadd(w0, x1, a10); a11 = spu_mhhadd(w1, x1, a11); a12 = spu_mhhadd(w2, x1, a12); a13 = spu_mhhadd(w3, x1, a13);
        a20 = spu_mhhadd(w0, x2, a20); a21 = spu_mhhadd(w1, x2, a21); a22 = spu_mhhadd(w2, x2, a22); a23 = spu_mhhadd(w3, x2, a23);
        a30 = spu_mhhadd(w0, x3, a30); a31 = spu_mhhadd(w1, x3, a31); a32 = spu_mhhadd(w2, x3, a32); a33 = spu_mhhadd(w3, x3, a33);

        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);
        a20 = spu_madd(w0, x2, a20); a21 = spu_madd(w1, x2, a21); a22 = spu_madd(w2, x2, a22); a23 = spu_madd(w3, x2, a23);
        a30 = spu_madd(w0, x3, a30); a31 = spu_madd(w1, x3, a31); a32 = spu_madd(w2, x3, a32); a33 = spu_madd(w3, x3, a33);

        /* Pass 3: hi [3,2] */
        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_32);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_32);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_32);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_32);
        x0 = qp0[2]; x1 = qp1[2]; x2 = qp2[2]; x3 = qp3[2];

        a00 = spu_mhhadd(w0, x0, a00); a01 = spu_mhhadd(w1, x0, a01); a02 = spu_mhhadd(w2, x0, a02); a03 = spu_mhhadd(w3, x0, a03);
        a10 = spu_mhhadd(w0, x1, a10); a11 = spu_mhhadd(w1, x1, a11); a12 = spu_mhhadd(w2, x1, a12); a13 = spu_mhhadd(w3, x1, a13);
        a20 = spu_mhhadd(w0, x2, a20); a21 = spu_mhhadd(w1, x2, a21); a22 = spu_mhhadd(w2, x2, a22); a23 = spu_mhhadd(w3, x2, a23);
        a30 = spu_mhhadd(w0, x3, a30); a31 = spu_mhhadd(w1, x3, a31); a32 = spu_mhhadd(w2, x3, a32); a33 = spu_mhhadd(w3, x3, a33);

        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);
        a20 = spu_madd(w0, x2, a20); a21 = spu_madd(w1, x2, a21); a22 = spu_madd(w2, x2, a22); a23 = spu_madd(w3, x2, a23);
        a30 = spu_madd(w0, x3, a30); a31 = spu_madd(w1, x3, a31); a32 = spu_madd(w2, x3, a32); a33 = spu_madd(w3, x3, a33);

        vec_float4 eff_s0 = spu_mul(scales, g_xscale_v[0][g]);
        vec_float4 eff_s1 = spu_mul(scales, g_xscale_v[1][g]);
        vec_float4 eff_s2 = spu_mul(scales, g_xscale_v[2][g]);
        vec_float4 eff_s3 = spu_mul(scales, g_xscale_v[3][g]);

        /* Pass 4: hi [1,0] — interleave each token's transpose with the remaining tokens' mpya! */
        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_10);
        x0 = qp0[3]; x1 = qp1[3]; x2 = qp2[3]; x3 = qp3[3];
        qp0 += 4; qp1 += 4; qp2 += 4; qp3 += 4;

        a00 = spu_mhhadd(w0, x0, a00); a01 = spu_mhhadd(w1, x0, a01); a02 = spu_mhhadd(w2, x0, a02); a03 = spu_mhhadd(w3, x0, a03);
        a10 = spu_mhhadd(w0, x1, a10); a11 = spu_mhhadd(w1, x1, a11); a12 = spu_mhhadd(w2, x1, a12); a13 = spu_mhhadd(w3, x1, a13);
        a20 = spu_mhhadd(w0, x2, a20); a21 = spu_mhhadd(w1, x2, a21); a22 = spu_mhhadd(w2, x2, a22); a23 = spu_mhhadd(w3, x2, a23);
        a30 = spu_mhhadd(w0, x3, a30); a31 = spu_mhhadd(w1, x3, a31); a32 = spu_mhhadd(w2, x3, a32); a33 = spu_mhhadd(w3, x3, a33);

        /* Finish token 0 mpya, then run token 0 transpose in parallel with tokens 1..3 mpya! */
        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);
        vec_int4 t00 = spu_shuffle(a00, a01, sh_lo), t01 = spu_shuffle(a00, a01, sh_hi);
        vec_int4 t02 = spu_shuffle(a02, a03, sh_lo), t03 = spu_shuffle(a02, a03, sh_hi);
        a20 = spu_madd(w0, x2, a20); a21 = spu_madd(w1, x2, a21); a22 = spu_madd(w2, x2, a22); a23 = spu_madd(w3, x2, a23);
        vec_int4 t10 = spu_shuffle(a10, a11, sh_lo), t11 = spu_shuffle(a10, a11, sh_hi);
        vec_int4 t12 = spu_shuffle(a12, a13, sh_lo), t13 = spu_shuffle(a12, a13, sh_hi);
        a30 = spu_madd(w0, x3, a30); a31 = spu_madd(w1, x3, a31); a32 = spu_madd(w2, x3, a32); a33 = spu_madd(w3, x3, a33);

        vec_int4 c00 = spu_shuffle(t00, t02, sh_p0), c01 = spu_shuffle(t00, t02, sh_p1);
        vec_int4 c02 = spu_shuffle(t01, t03, sh_p0), c03 = spu_shuffle(t01, t03, sh_p1);
        vec_int4 c10 = spu_shuffle(t10, t12, sh_p0), c11 = spu_shuffle(t10, t12, sh_p1);
        vec_int4 c12 = spu_shuffle(t11, t13, sh_p0), c13 = spu_shuffle(t11, t13, sh_p1);

        vec_int4 t20 = spu_shuffle(a20, a21, sh_lo), t21 = spu_shuffle(a20, a21, sh_hi);
        vec_int4 t22 = spu_shuffle(a22, a23, sh_lo), t23 = spu_shuffle(a22, a23, sh_hi);
        vec_int4 t30 = spu_shuffle(a30, a31, sh_lo), t31 = spu_shuffle(a30, a31, sh_hi);
        vec_int4 t32 = spu_shuffle(a32, a33, sh_lo), t33 = spu_shuffle(a32, a33, sh_hi);

        vec_int4 r0 = spu_sub(spu_add(spu_add(c00, c01), spu_add(c02, c03)), g_xsum128_v[0][g]);
        vec_int4 r1 = spu_sub(spu_add(spu_add(c10, c11), spu_add(c12, c13)), g_xsum128_v[1][g]);

        vec_int4 c20 = spu_shuffle(t20, t22, sh_p0), c21 = spu_shuffle(t20, t22, sh_p1);
        vec_int4 c22 = spu_shuffle(t21, t23, sh_p0), c23 = spu_shuffle(t21, t23, sh_p1);
        vec_int4 c30 = spu_shuffle(t30, t32, sh_p0), c31 = spu_shuffle(t30, t32, sh_p1);
        vec_int4 c32 = spu_shuffle(t31, t33, sh_p0), c33 = spu_shuffle(t31, t33, sh_p1);

        vec_float4 f0 = spu_convtf(r0, 0);
        vec_float4 f1 = spu_convtf(r1, 0);
        vec_int4 r2 = spu_sub(spu_add(spu_add(c20, c21), spu_add(c22, c23)), g_xsum128_v[2][g]);
        vec_int4 r3 = spu_sub(spu_add(spu_add(c30, c31), spu_add(c32, c33)), g_xsum128_v[3][g]);
        vec_float4 f2 = spu_convtf(r2, 0);
        vec_float4 f3 = spu_convtf(r3, 0);

        tot0 = spu_madd(f0, eff_s0, tot0);
        tot1 = spu_madd(f1, eff_s1, tot1);
        tot2 = spu_madd(f2, eff_s2, tot2);
        tot3 = spu_madd(f3, eff_s3, tot3);
    }

    *out0 = tot0; *out1 = tot1; *out2 = tot2; *out3 = tot3;
}

/* Hand-unrolled B=2 fast kernel (~1.35ms LM head for 2 tokens!) */
static void __attribute__((noinline)) matvec_4rows_b2(const vec_uint4 *tile, uint32_t n_groups,
                                                      vec_float4 *out0, vec_float4 *out1) {
    const vec_uint4 mask0f = spu_splats(0x0F0F0F0Fu);
    const vec_uint4 maskf0 = spu_splats(0xF0F0F0F0u);
    const vec_uint4 vzero  = spu_splats(0u);
    const vec_uchar16 sh_32 = { 0,19, 0,18,  0,23, 0,22,  0,27, 0,26,  0,31, 0,30 };
    const vec_uchar16 sh_10 = { 0,17, 0,16,  0,21, 0,20,  0,25, 0,24,  0,29, 0,28 };
    const vec_uchar16 sh_lo = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
    const vec_uchar16 sh_hi = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
    const vec_uchar16 sh_p0 = { 0,1,2,3, 4,5,6,7, 16,17,18,19, 20,21,22,23 };
    const vec_uchar16 sh_p1 = { 8,9,10,11, 12,13,14,15, 24,25,26,27, 28,29,30,31 };

    vec_float4 tot0 = spu_splats(0.0f), tot1 = spu_splats(0.0f);
    const vec_short8 *qp0 = g_xq_b[0];
    const vec_short8 *qp1 = g_xq_b[1];

    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 scales = (vec_float4)tile[0];
        vec_uint4 pk0 = tile[1], pk1 = tile[2], pk2 = tile[3], pk3 = tile[4];
        tile += 5;

        vec_uint4 lo0 = spu_and(pk0, mask0f), lo1 = spu_and(pk1, mask0f);
        vec_uint4 lo2 = spu_and(pk2, mask0f), lo3 = spu_and(pk3, mask0f);
        vec_uint4 hi0 = spu_and(pk0, maskf0), hi1 = spu_and(pk1, maskf0);
        vec_uint4 hi2 = spu_and(pk2, maskf0), hi3 = spu_and(pk3, maskf0);

        vec_short8 w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_32);
        vec_short8 w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_32);
        vec_short8 w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_32);
        vec_short8 w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_32);
        vec_short8 x0 = qp0[0], x1 = qp1[0];
        vec_int4 a00 = spu_mule(w0, x0), a01 = spu_mule(w1, x0), a02 = spu_mule(w2, x0), a03 = spu_mule(w3, x0);
        vec_int4 a10 = spu_mule(w0, x1), a11 = spu_mule(w1, x1), a12 = spu_mule(w2, x1), a13 = spu_mule(w3, x1);
        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);

        w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_10);
        x0 = qp0[1]; x1 = qp1[1];
        a00 = spu_mhhadd(w0, x0, a00); a01 = spu_mhhadd(w1, x0, a01); a02 = spu_mhhadd(w2, x0, a02); a03 = spu_mhhadd(w3, x0, a03);
        a10 = spu_mhhadd(w0, x1, a10); a11 = spu_mhhadd(w1, x1, a11); a12 = spu_mhhadd(w2, x1, a12); a13 = spu_mhhadd(w3, x1, a13);
        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);

        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_32);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_32);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_32);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_32);
        x0 = qp0[2]; x1 = qp1[2];
        a00 = spu_mhhadd(w0, x0, a00); a01 = spu_mhhadd(w1, x0, a01); a02 = spu_mhhadd(w2, x0, a02); a03 = spu_mhhadd(w3, x0, a03);
        a10 = spu_mhhadd(w0, x1, a10); a11 = spu_mhhadd(w1, x1, a11); a12 = spu_mhhadd(w2, x1, a12); a13 = spu_mhhadd(w3, x1, a13);
        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);

        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_10);
        x0 = qp0[3]; x1 = qp1[3];
        qp0 += 4; qp1 += 4;
        a00 = spu_mhhadd(w0, x0, a00); a01 = spu_mhhadd(w1, x0, a01); a02 = spu_mhhadd(w2, x0, a02); a03 = spu_mhhadd(w3, x0, a03);
        a10 = spu_mhhadd(w0, x1, a10); a11 = spu_mhhadd(w1, x1, a11); a12 = spu_mhhadd(w2, x1, a12); a13 = spu_mhhadd(w3, x1, a13);
        a00 = spu_madd(w0, x0, a00); a01 = spu_madd(w1, x0, a01); a02 = spu_madd(w2, x0, a02); a03 = spu_madd(w3, x0, a03);
        a10 = spu_madd(w0, x1, a10); a11 = spu_madd(w1, x1, a11); a12 = spu_madd(w2, x1, a12); a13 = spu_madd(w3, x1, a13);

        TRANSPOSE_SCALE_ACC(a00, a01, a02, a03, 0, tot0);
        TRANSPOSE_SCALE_ACC(a10, a11, a12, a13, 1, tot1);
    }
    *out0 = tot0; *out1 = tot1;
}

static inline void matvec_4rows_bn(const vec_uint4 *tile, uint32_t n_groups, uint32_t B, vec_float4 *out) {
    if (B == 1u) {
        out[0] = matvec_4rows(tile, n_groups);
    } else if (B == 2u) {
        matvec_4rows_b2(tile, n_groups, &out[0], &out[1]);
    } else {
        /* Both B=3 and B=4 use the fast register-blocked B=4 kernel (~2x faster than generic loop!) */
        matvec_4rows_b4(tile, n_groups, &out[0], &out[1], &out[2], &out[3]);
    }
}

static void run_matvec_out(void) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;

    uint32_t x_bytes = K * 4u;
    mfc_get(g_x, g_job.ea_x, x_bytes, TAG_CTRL, 0, 0);

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_y = g_job.ea_y + (uint64_t)tile_start * 16ULL;

    /* 4-deep power-of-2 DMA ring: prime 3 weight batches immediately */
    uint32_t rem_tiles = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};

    for (uint32_t s = 0; s < 3u && rem_tiles > 0; s++) {
        uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
        mfc_get(g_wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem_tiles -= take;
        slot_tiles[s] = take;
    }

    dma_wait(1u << TAG_CTRL);
    quantize_x_spu(n_groups);

    uint32_t cur = 0;
    uint32_t out_idx = 0;

    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        slot_tiles[cur] = 0;

        uint32_t pf = (cur + 3u) & 3u;
        if (rem_tiles > 0) {
            uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
            mfc_get(g_wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem_tiles -= take;
            slot_tiles[pf] = take;
        }

        dma_wait(1u << (TAG_W0 + cur));

        const uint8_t *wp = g_wbuf[cur];
        vec_float4 *yp = g_ybuf + out_idx;
        for (uint32_t t = 0; t < cur_tiles; t++) {
            yp[t] = matvec_4rows((const vec_uint4 *)wp, n_groups);
            wp += tile_bytes;
        }
        out_idx += cur_tiles;
        cur = (cur + 1u) & 3u;
    }

    mfc_put(g_ybuf, ea_y, tiles_per_spe * 16u, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + x_bytes;
    g_stat.total_flops += 2ULL * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

static void run_lm_argmax(void) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;

    uint32_t x_bytes = K * 4u;
    mfc_get(g_x, g_job.ea_x, x_bytes, TAG_CTRL, 0, 0);
    int use_rep = (g_job.ea_xsum8 != 0ULL && g_job.p2 != 0u);
    if (use_rep) {
        uint32_t seen_bytes = (tiles_per_spe >> 1);
        uint32_t seen_off   = g_init.spe_id * seen_bytes;
        mfc_get(g_seen, g_job.ea_xsum8 + seen_off, (seen_bytes + 15u) & ~15u, TAG_CTRL, 0, 0);
    }

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;

    /* 4-deep power-of-2 DMA ring: keep 3 128B-aligned weight batches in flight */
    uint32_t rem_tiles = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};

    for (uint32_t s = 0; s < 3u && rem_tiles > 0; s++) {
        uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
        mfc_get(g_wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem_tiles -= take;
        slot_tiles[s] = take;
    }

    dma_wait(1u << TAG_CTRL);
    quantize_x_spu(n_groups);

    uint32_t cur = 0;
    uint32_t row_base = tile_start * 4u;
    vec_float4 vbest = spu_splats(-1e30f);
    vec_uint4  vidx  = { row_base, row_base + 1u, row_base + 2u, row_base + 3u };
    vec_uint4  vcur  = vidx;
    const vec_uint4 vfour = spu_splats(4u);
    uint32_t local_row = 0;
    const float rep_pen = 1.18f;
    const float inv_rep = 1.0f / 1.18f;

    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        slot_tiles[cur] = 0;

        uint32_t pf = (cur + 3u) & 3u;
        if (rem_tiles > 0) {
            uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
            mfc_get(g_wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem_tiles -= take;
            slot_tiles[pf] = take;
        }

        dma_wait(1u << (TAG_W0 + cur));

        const uint8_t *wp = g_wbuf[cur];
        for (uint32_t t = 0; t < cur_tiles; t++) {
            vec_float4 r = matvec_4rows((const vec_uint4 *)wp, n_groups);
            wp += tile_bytes;
            if (use_rep) {
                uint32_t bits = (g_seen[local_row >> 3] >> (local_row & 7u)) & 15u;
                if (__builtin_expect(bits != 0u, 0)) {
                    float v0 = spu_extract(r, 0), v1 = spu_extract(r, 1);
                    float v2 = spu_extract(r, 2), v3 = spu_extract(r, 3);
                    if (bits & 1u) v0 = (v0 > 0.0f) ? (v0 * inv_rep) : (v0 * rep_pen);
                    if (bits & 2u) v1 = (v1 > 0.0f) ? (v1 * inv_rep) : (v1 * rep_pen);
                    if (bits & 4u) v2 = (v2 > 0.0f) ? (v2 * inv_rep) : (v2 * rep_pen);
                    if (bits & 8u) v3 = (v3 > 0.0f) ? (v3 * inv_rep) : (v3 * rep_pen);
                    vec_float4 rr = { v0, v1, v2, v3 };
                    r = rr;
                }
                local_row += 4u;
            }
            vec_uint4 gt = spu_cmpgt(r, vbest);
            vbest = spu_sel(vbest, r, gt);
            vidx  = spu_sel(vidx, vcur, gt);
            vcur  = spu_add(vcur, vfour);
        }
        cur = (cur + 1u) & 3u;
    }

    float best_v = spu_extract(vbest, 0);
    uint32_t best_i = spu_extract(vidx, 0);
    for (int lane = 1; lane < 4; lane++) {
        float v = spu_extract(vbest, lane);
        if (v > best_v) { best_v = v; best_i = spu_extract(vidx, lane); }
    }
    g_stat.best_idx = best_i;
    g_stat.best_val = best_v;

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + x_bytes;
    g_stat.total_flops += 2ULL * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

/* ==================== CELL_CMD_GATE_UP_SWIGLU (Fused FFN Gate+Up+SiLU) ==================== */
static void run_gate_up_swiglu(void) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;
    uint64_t up_byte_off   = g_job.ea_xsum8;

    uint32_t x_bytes = K * 4u;
    mfc_get(g_x, g_job.ea_x, x_bytes, TAG_CTRL, 0, 0);

    uint64_t ea_gate = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_up   = g_job.ea_w + up_byte_off + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_y    = g_job.ea_y + (uint64_t)tile_start * 16ULL;

    uint32_t rem_g = tiles_per_spe;
    uint32_t rem_u = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};
    uint32_t slot_phase[4] = {0, 0, 0, 0};

    for (uint32_t s = 0; s < 3u; s++) {
        if (rem_g > 0) {
            uint32_t take = rem_g > batch_tiles ? batch_tiles : rem_g;
            mfc_get(g_wbuf[s], ea_gate, take * tile_bytes, TAG_W0 + s, 0, 0);
            ea_gate += (uint64_t)take * (uint64_t)tile_bytes;
            rem_g -= take;
            slot_tiles[s] = take;
            slot_phase[s] = 0u;
        } else if (rem_u > 0) {
            uint32_t take = rem_u > batch_tiles ? batch_tiles : rem_u;
            mfc_get(g_wbuf[s], ea_up, take * tile_bytes, TAG_W0 + s, 0, 0);
            ea_up += (uint64_t)take * (uint64_t)tile_bytes;
            rem_u -= take;
            slot_tiles[s] = take;
            slot_phase[s] = 1u;
        }
    }

    dma_wait(1u << TAG_CTRL);
    quantize_x_spu(n_groups);

    const vec_float4 one = spu_splats(1.0f);
    const vec_float4 neg = spu_splats(-1.0f);

    uint32_t cur = 0;
    uint32_t g_out_idx = 0;
    uint32_t u_out_idx = 0;

    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        uint32_t cur_ph    = slot_phase[cur];
        slot_tiles[cur] = 0;

        uint32_t pf = (cur + 3u) & 3u;
        if (rem_g > 0) {
            uint32_t take = rem_g > batch_tiles ? batch_tiles : rem_g;
            mfc_get(g_wbuf[pf], ea_gate, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_gate += (uint64_t)take * (uint64_t)tile_bytes;
            rem_g -= take;
            slot_tiles[pf] = take;
            slot_phase[pf] = 0u;
        } else if (rem_u > 0) {
            uint32_t take = rem_u > batch_tiles ? batch_tiles : rem_u;
            mfc_get(g_wbuf[pf], ea_up, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_up += (uint64_t)take * (uint64_t)tile_bytes;
            rem_u -= take;
            slot_tiles[pf] = take;
            slot_phase[pf] = 1u;
        }

        dma_wait(1u << (TAG_W0 + cur));

        const uint8_t *wp = g_wbuf[cur];
        if (cur_ph == 0u) {
            for (uint32_t t = 0; t < cur_tiles; t++) {
                g_gate_ls[g_out_idx++] = matvec_4rows((const vec_uint4 *)wp, n_groups);
                wp += tile_bytes;
            }
        } else {
            for (uint32_t t = 0; t < cur_tiles; t++) {
                vec_float4 u = matvec_4rows((const vec_uint4 *)wp, n_groups);
                wp += tile_bytes;
                vec_float4 gv = g_gate_ls[u_out_idx];
                vec_float4 e  = spu_fast_expf(spu_mul(gv, neg));
                vec_float4 sig = spu_fast_recip(spu_add(one, e));
                g_ybuf[u_out_idx++] = spu_mul(spu_mul(gv, sig), u);
            }
        }

        cur = (cur + 1u) & 3u;
    }

    mfc_put(g_ybuf, ea_y, tiles_per_spe * 16u, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);

    g_stat.total_bytes += 2ULL * (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + x_bytes;
    g_stat.total_flops += 4ULL * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

/* ==================== v7 Batched 6-SPE Kernels (B <= 4) ==================== */
static void run_matvec_batch(void) {
    uint32_t B = g_job.batch;
    if (B > CELL_MAX_BATCH) B = CELL_MAX_BATCH;
    uint32_t M = g_job.M;
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;

    /* Prime 3 128B-aligned weight batches immediately while fetching/quantizing X[0..B-1] */
    uint32_t rem_tiles = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};
    for (uint32_t s = 0; s < 3u && rem_tiles > 0; s++) {
        uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
        mfc_get(g_wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem_tiles -= take;
        slot_tiles[s] = take;
    }

    fetch_and_quantize_x_batch(B, K, n_groups);

    uint32_t cur = 0;
    uint32_t out_idx = 0;
    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        slot_tiles[cur] = 0;

        uint32_t pf = (cur + 3u) & 3u;
        if (rem_tiles > 0) {
            uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
            mfc_get(g_wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem_tiles -= take;
            slot_tiles[pf] = take;
        }

        dma_wait(1u << (TAG_W0 + cur));

        const uint8_t *wp = g_wbuf[cur];
        if (B == 4u) {
            for (uint32_t t = 0; t < cur_tiles; t++) {
                matvec_4rows_b4((const vec_uint4 *)wp, n_groups,
                                &g_ybuf_b[0][out_idx + t], &g_ybuf_b[1][out_idx + t],
                                &g_ybuf_b[2][out_idx + t], &g_ybuf_b[3][out_idx + t]);
                wp += tile_bytes;
            }
        } else {
            vec_float4 tmp[CELL_MAX_BATCH];
            for (uint32_t t = 0; t < cur_tiles; t++) {
                matvec_4rows_bn((const vec_uint4 *)wp, n_groups, B, tmp);
                wp += tile_bytes;
                for (uint32_t b = 0; b < B; b++) g_ybuf_b[b][out_idx + t] = tmp[b];
            }
        }
        out_idx += cur_tiles;
        cur = (cur + 1u) & 3u;
    }

    uint32_t out_bytes = tiles_per_spe * 16u;
    uint64_t row_stride = (uint64_t)M * 4ULL;
    uint64_t spe_off    = (uint64_t)tile_start * 16ULL;
    for (uint32_t b = 0; b < B; b++) {
        mfc_put(g_ybuf_b[b], g_job.ea_y + (uint64_t)b * row_stride + spe_off, out_bytes, TAG_PUT0, 0, 0);
    }
    dma_wait(1u << TAG_PUT0);

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + (uint64_t)B * (uint64_t)K * 4ULL;
    g_stat.total_flops += 2ULL * (uint64_t)B * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

static void run_gate_up_swiglu_batch(void) {
    uint32_t B = g_job.batch;
    if (B > CELL_MAX_BATCH) B = CELL_MAX_BATCH;
    uint32_t H = g_job.M;
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;
    uint64_t up_byte_off   = g_job.ea_xsum8;

    uint64_t ea_gate = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_up   = g_job.ea_w + up_byte_off + (uint64_t)tile_start * (uint64_t)tile_bytes;

    uint32_t rem_g = tiles_per_spe;
    uint32_t rem_u = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};
    uint32_t slot_phase[4] = {0, 0, 0, 0};

    for (uint32_t s = 0; s < 3u; s++) {
        if (rem_g > 0) {
            uint32_t take = rem_g > batch_tiles ? batch_tiles : rem_g;
            mfc_get(g_wbuf[s], ea_gate, take * tile_bytes, TAG_W0 + s, 0, 0);
            ea_gate += (uint64_t)take * (uint64_t)tile_bytes;
            rem_g -= take;
            slot_tiles[s] = take;
            slot_phase[s] = 0u;
        } else if (rem_u > 0) {
            uint32_t take = rem_u > batch_tiles ? batch_tiles : rem_u;
            mfc_get(g_wbuf[s], ea_up, take * tile_bytes, TAG_W0 + s, 0, 0);
            ea_up += (uint64_t)take * (uint64_t)tile_bytes;
            rem_u -= take;
            slot_tiles[s] = take;
            slot_phase[s] = 1u;
        }
    }

    fetch_and_quantize_x_batch(B, K, n_groups);

    const vec_float4 one = spu_splats(1.0f);
    const vec_float4 neg = spu_splats(-1.0f);
    /* Partition g_gate_ls[512] into 4 slots of 128 tiles (512 rows/SPE/token) */
    vec_float4 *g_ls0 = g_gate_ls + 0u;
    vec_float4 *g_ls1 = g_gate_ls + 128u;
    vec_float4 *g_ls2 = g_gate_ls + 256u;
    vec_float4 *g_ls3 = g_gate_ls + 384u;

    uint32_t cur = 0;
    uint32_t g_out_idx = 0;
    uint32_t u_out_idx = 0;

    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        uint32_t cur_ph    = slot_phase[cur];
        slot_tiles[cur] = 0;

        uint32_t pf = (cur + 3u) & 3u;
        if (rem_g > 0) {
            uint32_t take = rem_g > batch_tiles ? batch_tiles : rem_g;
            mfc_get(g_wbuf[pf], ea_gate, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_gate += (uint64_t)take * (uint64_t)tile_bytes;
            rem_g -= take;
            slot_tiles[pf] = take;
            slot_phase[pf] = 0u;
        } else if (rem_u > 0) {
            uint32_t take = rem_u > batch_tiles ? batch_tiles : rem_u;
            mfc_get(g_wbuf[pf], ea_up, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_up += (uint64_t)take * (uint64_t)tile_bytes;
            rem_u -= take;
            slot_tiles[pf] = take;
            slot_phase[pf] = 1u;
        }

        dma_wait(1u << (TAG_W0 + cur));

        const uint8_t *wp = g_wbuf[cur];
        if (cur_ph == 0u) {
            if (B == 4u) {
                for (uint32_t t = 0; t < cur_tiles; t++) {
                    matvec_4rows_b4((const vec_uint4 *)wp, n_groups,
                                    &g_ls0[g_out_idx], &g_ls1[g_out_idx],
                                    &g_ls2[g_out_idx], &g_ls3[g_out_idx]);
                    wp += tile_bytes;
                    g_out_idx++;
                }
            } else {
                vec_float4 tmp[CELL_MAX_BATCH];
                for (uint32_t t = 0; t < cur_tiles; t++) {
                    matvec_4rows_bn((const vec_uint4 *)wp, n_groups, B, tmp);
                    wp += tile_bytes;
                    for (uint32_t b = 0; b < B; b++) g_gate_ls[b * 128u + g_out_idx] = tmp[b];
                    g_out_idx++;
                }
            }
        } else {
            vec_float4 uv[CELL_MAX_BATCH];
            for (uint32_t t = 0; t < cur_tiles; t++) {
                if (B == 4u) {
                    matvec_4rows_b4((const vec_uint4 *)wp, n_groups, &uv[0], &uv[1], &uv[2], &uv[3]);
                } else {
                    matvec_4rows_bn((const vec_uint4 *)wp, n_groups, B, uv);
                }
                wp += tile_bytes;
                for (uint32_t b = 0; b < B; b++) {
                    vec_float4 gv = g_gate_ls[b * 128u + u_out_idx];
                    vec_float4 e  = spu_fast_expf(spu_mul(gv, neg));
                    vec_float4 sig = spu_fast_recip(spu_add(one, e));
                    g_ybuf_b[b][u_out_idx] = spu_mul(spu_mul(gv, sig), uv[b]);
                }
                u_out_idx++;
            }
        }
        cur = (cur + 1u) & 3u;
    }

    uint32_t out_bytes = tiles_per_spe * 16u;
    uint64_t row_stride = (uint64_t)H * 4ULL;
    uint64_t spe_off    = (uint64_t)tile_start * 16ULL;
    for (uint32_t b = 0; b < B; b++) {
        mfc_put(g_ybuf_b[b], g_job.ea_y + (uint64_t)b * row_stride + spe_off, out_bytes, TAG_PUT0, 0, 0);
    }
    dma_wait(1u << TAG_PUT0);

    g_stat.total_bytes += 2ULL * (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + (uint64_t)B * (uint64_t)K * 4ULL;
    g_stat.total_flops += 4ULL * (uint64_t)B * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

static inline vec_float4 apply_rep_4(vec_float4 r, uint32_t bits, float rep_pen, float inv_rep) {
    float v0 = spu_extract(r, 0), v1 = spu_extract(r, 1);
    float v2 = spu_extract(r, 2), v3 = spu_extract(r, 3);
    if (bits & 1u) v0 = (v0 > 0.0f) ? (v0 * inv_rep) : (v0 * rep_pen);
    if (bits & 2u) v1 = (v1 > 0.0f) ? (v1 * inv_rep) : (v1 * rep_pen);
    if (bits & 4u) v2 = (v2 > 0.0f) ? (v2 * inv_rep) : (v2 * rep_pen);
    if (bits & 8u) v3 = (v3 > 0.0f) ? (v3 * inv_rep) : (v3 * rep_pen);
    vec_float4 rr = { v0, v1, v2, v3 };
    return rr;
}

static void run_lm_argmax_batch(void) {
    uint32_t B = g_job.batch;
    if (B > CELL_MAX_BATCH) B = CELL_MAX_BATCH;
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;
    uint32_t row_base      = tile_start * 4u;

    int use_rep = (g_job.ea_xsum8 != 0ULL && g_job.p2 != 0u);
    if (use_rep) {
        uint32_t seen_bytes = (tiles_per_spe >> 1);
        uint32_t seen_off   = g_init.spe_id * seen_bytes;
        mfc_get(g_seen, g_job.ea_xsum8 + seen_off, (seen_bytes + 15u) & ~15u, TAG_CTRL, 0, 0);
    }

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint32_t rem_tiles = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};
    for (uint32_t s = 0; s < 3u && rem_tiles > 0; s++) {
        uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
        mfc_get(g_wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem_tiles -= take;
        slot_tiles[s] = take;
    }

    if (use_rep) dma_wait(1u << TAG_CTRL);
    fetch_and_quantize_x_batch(B, K, n_groups);

    uint32_t dt_tile[3] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    uint32_t dt_bit[3]  = { 0u, 0u, 0u };
    if (use_rep) {
        uint32_t n_rows = tiles_per_spe * 4u;
        for (uint32_t j = 0; j + 1u < B && j < 3u; j++) {
            uint32_t dt = g_job.draft_toks[j];
            if (dt >= row_base && dt < row_base + n_rows) {
                uint32_t lr = dt - row_base;
                dt_tile[j] = lr >> 2;
                dt_bit[j]  = 1u << (lr & 3u);
            }
        }
    }

    vec_float4 vbest[CELL_MAX_BATCH];
    vec_uint4  vidx[CELL_MAX_BATCH];
    vec_uint4  vinit = { row_base, row_base + 1u, row_base + 2u, row_base + 3u };
    for (uint32_t b = 0; b < B; b++) {
        vbest[b] = spu_splats(-1e30f);
        vidx[b]  = vinit;
    }
    vec_uint4 vcur = vinit;
    const vec_uint4 vfour = spu_splats(4u);
    uint32_t local_row = 0;
    const float rep_pen = 1.18f;
    const float inv_rep = 1.0f / 1.18f;

    uint32_t cur = 0;
    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        slot_tiles[cur] = 0;

        uint32_t pf = (cur + 3u) & 3u;
        if (rem_tiles > 0) {
            uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
            mfc_get(g_wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem_tiles -= take;
            slot_tiles[pf] = take;
        }

        dma_wait(1u << (TAG_W0 + cur));

        const uint8_t *wp = g_wbuf[cur];
        vec_float4 r[CELL_MAX_BATCH];
        for (uint32_t t = 0; t < cur_tiles; t++) {
            if (B == 4u) {
                matvec_4rows_b4((const vec_uint4 *)wp, n_groups, &r[0], &r[1], &r[2], &r[3]);
            } else {
                matvec_4rows_bn((const vec_uint4 *)wp, n_groups, B, r);
            }
            wp += tile_bytes;

            if (use_rep) {
                uint32_t t_idx = local_row >> 2;
                uint32_t base_bits = (g_seen[local_row >> 3] >> (local_row & 7u)) & 15u;
                if (__builtin_expect(base_bits != 0u || t_idx == dt_tile[0] || t_idx == dt_tile[1] || t_idx == dt_tile[2], 0)) {
                    uint32_t bits = base_bits;
                    for (uint32_t b = 0; b < B; b++) {
                        if (b > 0u && t_idx == dt_tile[b - 1u]) bits |= dt_bit[b - 1u];
                        if (bits != 0u) r[b] = apply_rep_4(r[b], bits, rep_pen, inv_rep);
                    }
                }
                local_row += 4u;
            }

            for (uint32_t b = 0; b < B; b++) {
                vec_uint4 gt = spu_cmpgt(r[b], vbest[b]);
                vbest[b] = spu_sel(vbest[b], r[b], gt);
                vidx[b]  = spu_sel(vidx[b], vcur, gt);
            }
            vcur = spu_add(vcur, vfour);
        }
        cur = (cur + 1u) & 3u;
    }

    for (uint32_t b = 0; b < B; b++) {
        float best_v = spu_extract(vbest[b], 0);
        uint32_t best_i = spu_extract(vidx[b], 0);
        for (int lane = 1; lane < 4; lane++) {
            float v = spu_extract(vbest[b], lane);
            if (v > best_v) { best_v = v; best_i = spu_extract(vidx[b], lane); }
        }
        g_stat.best_idx_b[b] = best_i;
        g_stat.best_val_b[b] = best_v;
    }
    g_stat.best_idx = g_stat.best_idx_b[0];
    g_stat.best_val = g_stat.best_val_b[0];

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + (uint64_t)B * (uint64_t)K * 4ULL;
    g_stat.total_flops += 2ULL * (uint64_t)B * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

/* ==================== CELL_CMD_SWIGLU ==================== */
static void run_swiglu(void) {
    uint32_t H = g_job.M;
    uint32_t per_spe = H / g_job.spe_count;
    uint32_t off_bytes = g_init.spe_id * per_spe * 4u;
    uint32_t bytes = per_spe * 4u;
    uint32_t nvec = per_spe >> 2;

    vec_float4 *gate = (vec_float4 *)g_wbuf[0];
    vec_float4 *up   = (vec_float4 *)g_wbuf[1];
    vec_float4 *out  = g_ybuf;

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

/* ==================== CELL_CMD_ATTN (Q8 KV Cache + GQA-Paired 4-Wide SIMD FlashAttention-2) ==================== */
static void quantize_q64_spu(const vec_float4 *q, vec_short8 *qq_out, int32_t *qsum128_out, float *qscale_out) {
    const vec_uint4  absmask = spu_splats(0x7FFFFFFFu);
    const vec_float4 zero    = spu_splats(0.0f);
    const vec_float4 half    = spu_splats(0.5f);
    const vec_float4 nhalf   = spu_splats(-0.5f);
    const vec_uchar16 pack_s16 = {
         2, 3,  6, 7, 10,11, 14,15,
        18,19, 22,23, 26,27, 30,31
    };
    vec_float4 mx = zero;
    for (uint32_t j = 0; j < 16u; j++) {
        vec_float4 a = (vec_float4)spu_and((vec_uint4)q[j], absmask);
        mx = spu_sel(mx, a, spu_cmpgt(a, mx));
    }
    float max_abs = hmax_f4(mx);
    float inv = (max_abs > 1e-30f) ? (2047.0f * spu_extract(spu_fast_recip(spu_splats(max_abs)), 0)) : 0.0f;
    *qscale_out = max_abs * (1.0f / 2047.0f) * 0.125f; /* includes 1/sqrt(64) = 0.125 */
    vec_float4 vinv = spu_splats(inv);
    vec_int4 sumv = spu_splats(0);
    for (uint32_t j = 0; j < 8u; j++) {
        vec_float4 f0 = spu_mul(q[2*j],     vinv);
        vec_float4 f1 = spu_mul(q[2*j + 1], vinv);
        vec_int4   i0 = spu_convts(spu_add(f0, spu_sel(nhalf, half, spu_cmpgt(f0, zero))), 0);
        vec_int4   i1 = spu_convts(spu_add(f1, spu_sel(nhalf, half, spu_cmpgt(f1, zero))), 0);
        sumv = spu_add(sumv, spu_add(i0, i1));
        qq_out[j] = (vec_short8)spu_shuffle(i0, i1, pack_s16);
    }
    *qsum128_out = hsum_i4(sumv) << 7;
}

static void run_attn_group_ea(uint32_t n_h, uint64_t ea_q, uint64_t ea_k_base,
                              uint64_t ea_v_base, uint64_t ea_o, uint32_t seq_len) {
    mfc_get(g_qvec, ea_q, n_h * 256u, TAG_CTRL, 0, 0);

    uint32_t cur_n = seq_len > ATTN_BLK ? ATTN_BLK : seq_len;
    uint32_t t_done = 0;
    uint32_t next_t = cur_n;
    /* Round DMA size up to 128-byte Cell cache-line boundary (always <= 10,240B in-bounds!) */
    uint32_t cur_dma = (cur_n * KV_STEP_B + 127u) & ~127u;
    mfc_get(g_kbuf[0], ea_k_base, cur_dma, TAG_W0, 0, 0);
    mfc_get(g_vbuf[0], ea_v_base, cur_dma, TAG_W0, 0, 0);

    dma_wait(1u << TAG_CTRL);

    vec_short8 qq[2][8] __attribute__((aligned(16)));
    int32_t qsum128[2] = {0, 0};
    float   qscale[2]  = {0.0f, 0.0f};
    for (uint32_t hi = 0; hi < n_h; hi++) {
        quantize_q64_spu(g_qvec + hi * 16u, qq[hi], &qsum128[hi], &qscale[hi]);
    }

    const vec_uint4   vzero  = spu_splats(0u);
    const vec_uchar16 u8_lo8 = { 0,16, 0,17, 0,18, 0,19, 0,20, 0,21, 0,22, 0,23 };
    const vec_uchar16 u8_hi8 = { 0,24, 0,25, 0,26, 0,27, 0,28, 0,29, 0,30, 0,31 };
    const vec_uchar16 u8_w0  = { 0,0,0,16, 0,0,0,17, 0,0,0,18, 0,0,0,19 };
    const vec_uchar16 u8_w1  = { 0,0,0,20, 0,0,0,21, 0,0,0,22, 0,0,0,23 };
    const vec_uchar16 u8_w2  = { 0,0,0,24, 0,0,0,25, 0,0,0,26, 0,0,0,27 };
    const vec_uchar16 u8_w3  = { 0,0,0,28, 0,0,0,29, 0,0,0,30, 0,0,0,31 };

    float run_max[2] = { -1e30f, -1e30f };
    float run_sum[2] = { 0.0f, 0.0f };
    float run_vbias[2] = { 0.0f, 0.0f };
    for (uint32_t j = 0; j < n_h * 16u; j++) g_ovec[j] = spu_splats(0.0f);

    float scores[2][ATTN_BLK + 4u] __attribute__((aligned(16)));
    uint32_t cur = 0;

    for (;;) {
        uint32_t next = cur ^ 1u;
        uint32_t rem = seq_len - next_t;
        uint32_t next_n = 0;
        if (rem > 0) {
            next_n = rem > ATTN_BLK ? ATTN_BLK : rem;
            uint64_t off = (uint64_t)next_t * (uint64_t)KV_STEP_B;
            uint32_t next_dma = (next_n * KV_STEP_B + 127u) & ~127u;
            mfc_get(g_kbuf[next], ea_k_base + off, next_dma, TAG_W0 + next, 0, 0);
            mfc_get(g_vbuf[next], ea_v_base + off, next_dma, TAG_W0 + next, 0, 0);
        }

        dma_wait(1u << (TAG_W0 + cur));

        /* Integer mpya/mpyhha QK^T dot product directly on Q8 K cache! */
        float blk_max[2] = { -1e30f, -1e30f };
        const uint8_t *kp = g_kbuf[cur];
        for (uint32_t b = 0; b < cur_n; b++) {
            const vec_uint4 *kv = (const vec_uint4 *)kp;
            float ks = spu_extract((vec_float4)kv[4], 0);
            vec_short8 k0 = (vec_short8)spu_shuffle(vzero, kv[0], u8_lo8);
            vec_short8 k1 = (vec_short8)spu_shuffle(vzero, kv[0], u8_hi8);
            vec_short8 k2 = (vec_short8)spu_shuffle(vzero, kv[1], u8_lo8);
            vec_short8 k3 = (vec_short8)spu_shuffle(vzero, kv[1], u8_hi8);
            vec_short8 k4 = (vec_short8)spu_shuffle(vzero, kv[2], u8_lo8);
            vec_short8 k5 = (vec_short8)spu_shuffle(vzero, kv[2], u8_hi8);
            vec_short8 k6 = (vec_short8)spu_shuffle(vzero, kv[3], u8_lo8);
            vec_short8 k7 = (vec_short8)spu_shuffle(vzero, kv[3], u8_hi8);
            kp += KV_STEP_B;

            vec_int4 a0 = spu_mule(qq[0][0], k0);
            vec_int4 a1 = spu_mulo(qq[0][0], k0);
            a0 = spu_mhhadd(qq[0][1], k1, a0); a1 = spu_madd(qq[0][1], k1, a1);
            a0 = spu_mhhadd(qq[0][2], k2, a0); a1 = spu_madd(qq[0][2], k2, a1);
            a0 = spu_mhhadd(qq[0][3], k3, a0); a1 = spu_madd(qq[0][3], k3, a1);
            a0 = spu_mhhadd(qq[0][4], k4, a0); a1 = spu_madd(qq[0][4], k4, a1);
            a0 = spu_mhhadd(qq[0][5], k5, a0); a1 = spu_madd(qq[0][5], k5, a1);
            a0 = spu_mhhadd(qq[0][6], k6, a0); a1 = spu_madd(qq[0][6], k6, a1);
            a0 = spu_mhhadd(qq[0][7], k7, a0); a1 = spu_madd(qq[0][7], k7, a1);
            float sa = (float)(hsum_i4(spu_add(a0, a1)) - qsum128[0]) * (qscale[0] * ks);
            scores[0][b] = sa;
            if (sa > blk_max[0]) blk_max[0] = sa;

            if (n_h == 2u) {
                vec_int4 b0 = spu_mule(qq[1][0], k0);
                vec_int4 b1 = spu_mulo(qq[1][0], k0);
                b0 = spu_mhhadd(qq[1][1], k1, b0); b1 = spu_madd(qq[1][1], k1, b1);
                b0 = spu_mhhadd(qq[1][2], k2, b0); b1 = spu_madd(qq[1][2], k2, b1);
                b0 = spu_mhhadd(qq[1][3], k3, b0); b1 = spu_madd(qq[1][3], k3, b1);
                b0 = spu_mhhadd(qq[1][4], k4, b0); b1 = spu_madd(qq[1][4], k4, b1);
                b0 = spu_mhhadd(qq[1][5], k5, b0); b1 = spu_madd(qq[1][5], k5, b1);
                b0 = spu_mhhadd(qq[1][6], k6, b0); b1 = spu_madd(qq[1][6], k6, b1);
                b0 = spu_mhhadd(qq[1][7], k7, b0); b1 = spu_madd(qq[1][7], k7, b1);
                float sb = (float)(hsum_i4(spu_add(b0, b1)) - qsum128[1]) * (qscale[1] * ks);
                scores[1][b] = sb;
                if (sb > blk_max[1]) blk_max[1] = sb;
            }
        }

        /* 4-wide SIMD expf + Online FlashAttention-2 rescale & SHARED Q8 V unpack! */
        for (uint32_t hi = 0; hi < n_h; hi++) {
            float new_max = blk_max[hi] > run_max[hi] ? blk_max[hi] : run_max[hi];
            vec_float4 *ov = g_ovec + hi * 16u;
            if (t_done > 0 && new_max > run_max[hi]) {
                float alpha = scalar_fast_expf(run_max[hi] - new_max);
                vec_float4 va = spu_splats(alpha);
                run_sum[hi] *= alpha;
                run_vbias[hi] *= alpha;
                for (uint32_t j = 0; j < 16u; j++) ov[j] = spu_mul(ov[j], va);
            }
            run_max[hi] = new_max;
            uint32_t n4 = (cur_n + 3u) & ~3u;
            for (uint32_t b = cur_n; b < n4; b++) scores[hi][b] = -100.0f;
            vec_float4 vmax = spu_splats(new_max);
            vec_float4 *sp = (vec_float4 *)scores[hi];
            for (uint32_t b = 0; b < (n4 >> 2); b++) {
                sp[b] = spu_fast_expf(spu_sub(sp[b], vmax));
            }
        }
        {
            const uint8_t *vp = g_vbuf[cur];
            vec_float4 *ova = g_ovec;
            vec_float4 *ovb = g_ovec + 16u;
            float ssum0 = 0.0f, vbias0 = 0.0f;
            float ssum1 = 0.0f, vbias1 = 0.0f;
            for (uint32_t b = 0; b < cur_n; b++) {
                const vec_uint4 *vv = (const vec_uint4 *)vp;
                float vs = spu_extract((vec_float4)vv[4], 0);
                vp += KV_STEP_B;
                vec_float4 v0  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w0), 0);
                vec_float4 v1  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w1), 0);
                vec_float4 v2  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w2), 0);
                vec_float4 v3  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w3), 0);
                vec_float4 v4  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w0), 0);
                vec_float4 v5  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w1), 0);
                vec_float4 v6  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w2), 0);
                vec_float4 v7  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w3), 0);
                vec_float4 v8  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w0), 0);
                vec_float4 v9  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w1), 0);
                vec_float4 v10 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w2), 0);
                vec_float4 v11 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w3), 0);
                vec_float4 v12 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w0), 0);
                vec_float4 v13 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w1), 0);
                vec_float4 v14 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w2), 0);
                vec_float4 v15 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w3), 0);

                float w0 = scores[0][b];
                ssum0 += w0;
                float we0 = w0 * vs;
                vbias0 += we0;
                vec_float4 vw0 = spu_splats(we0);
                ova[0]  = spu_madd(vw0, v0,  ova[0]);  ova[1]  = spu_madd(vw0, v1,  ova[1]);
                ova[2]  = spu_madd(vw0, v2,  ova[2]);  ova[3]  = spu_madd(vw0, v3,  ova[3]);
                ova[4]  = spu_madd(vw0, v4,  ova[4]);  ova[5]  = spu_madd(vw0, v5,  ova[5]);
                ova[6]  = spu_madd(vw0, v6,  ova[6]);  ova[7]  = spu_madd(vw0, v7,  ova[7]);
                ova[8]  = spu_madd(vw0, v8,  ova[8]);  ova[9]  = spu_madd(vw0, v9,  ova[9]);
                ova[10] = spu_madd(vw0, v10, ova[10]); ova[11] = spu_madd(vw0, v11, ova[11]);
                ova[12] = spu_madd(vw0, v12, ova[12]); ova[13] = spu_madd(vw0, v13, ova[13]);
                ova[14] = spu_madd(vw0, v14, ova[14]); ova[15] = spu_madd(vw0, v15, ova[15]);

                if (n_h == 2u) {
                    float w1 = scores[1][b];
                    ssum1 += w1;
                    float we1 = w1 * vs;
                    vbias1 += we1;
                    vec_float4 vw1 = spu_splats(we1);
                    ovb[0]  = spu_madd(vw1, v0,  ovb[0]);  ovb[1]  = spu_madd(vw1, v1,  ovb[1]);
                    ovb[2]  = spu_madd(vw1, v2,  ovb[2]);  ovb[3]  = spu_madd(vw1, v3,  ovb[3]);
                    ovb[4]  = spu_madd(vw1, v4,  ovb[4]);  ovb[5]  = spu_madd(vw1, v5,  ovb[5]);
                    ovb[6]  = spu_madd(vw1, v6,  ovb[6]);  ovb[7]  = spu_madd(vw1, v7,  ovb[7]);
                    ovb[8]  = spu_madd(vw1, v8,  ovb[8]);  ovb[9]  = spu_madd(vw1, v9,  ovb[9]);
                    ovb[10] = spu_madd(vw1, v10, ovb[10]); ovb[11] = spu_madd(vw1, v11, ovb[11]);
                    ovb[12] = spu_madd(vw1, v12, ovb[12]); ovb[13] = spu_madd(vw1, v13, ovb[13]);
                    ovb[14] = spu_madd(vw1, v14, ovb[14]); ovb[15] = spu_madd(vw1, v15, ovb[15]);
                }
            }
            run_sum[0] += ssum0; run_vbias[0] += vbias0;
            if (n_h == 2u) { run_sum[1] += ssum1; run_vbias[1] += vbias1; }
        }

        t_done += cur_n;
        if (next_n == 0) break;
        cur = next;
        cur_n = next_n;
        next_t += next_n;
    }

    for (uint32_t hi = 0; hi < n_h; hi++) {
        vec_float4 inv = spu_fast_recip(spu_splats(run_sum[hi]));
        vec_float4 bias = spu_splats(128.0f * run_vbias[hi]);
        vec_float4 *ov = g_ovec + hi * 16u;
        for (uint32_t j = 0; j < 16u; j++) ov[j] = spu_mul(spu_sub(ov[j], bias), inv);
    }

    mfc_put(g_ovec, ea_o, n_h * 256u, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);
}

static inline void run_attn_group(uint32_t h0, uint32_t n_h, uint32_t kvh, uint32_t seq_len, uint32_t max_seq) {
    uint64_t kv_head_bytes = (uint64_t)max_seq * (uint64_t)KV_STEP_B;
    uint64_t ea_k_base = g_job.ea_x     + (uint64_t)kvh * kv_head_bytes;
    uint64_t ea_v_base = g_job.ea_xsum8 + (uint64_t)kvh * kv_head_bytes;
    run_attn_group_ea(n_h, g_job.ea_w + (uint64_t)h0 * 256ULL, ea_k_base, ea_v_base,
                      g_job.ea_y + (uint64_t)h0 * 256ULL, seq_len);
}

static void run_attn_group_batch_causal(uint32_t h0, uint32_t n_h, uint32_t kvh,
                                        uint32_t B, uint32_t n_heads, uint32_t max_seq) {
    uint64_t kv_head_bytes = (uint64_t)max_seq * (uint64_t)KV_STEP_B;
    uint64_t ea_k_base = g_job.ea_x     + (uint64_t)kvh * kv_head_bytes;
    uint64_t ea_v_base = g_job.ea_xsum8 + (uint64_t)kvh * kv_head_bytes;
    uint64_t q_stride  = (uint64_t)g_job.p2 * 4ULL; /* zero-copy Q stride inside QKV! */
    uint64_t o_stride  = (uint64_t)n_heads * 256ULL;

    for (uint32_t bi = 0; bi < B; bi++) {
        mfc_get(g_qvec_b[bi], g_job.ea_w + (uint64_t)bi * q_stride + (uint64_t)h0 * 256ULL,
                n_h * 256u, TAG_CTRL, 0, 0);
    }

    uint32_t max_seq_len = 0;
    for (uint32_t bi = 0; bi < B; bi++) {
        uint32_t sl = g_job.pos_b[bi] + 1u;
        if (sl > max_seq_len) max_seq_len = sl;
    }

    uint32_t cur_n = max_seq_len > ATTN_BLK ? ATTN_BLK : max_seq_len;
    uint32_t t_done = 0;
    uint32_t next_t = cur_n;
    uint32_t cur_dma = (cur_n * KV_STEP_B + 127u) & ~127u;
    mfc_get(g_kbuf[0], ea_k_base, cur_dma, TAG_W0, 0, 0);
    mfc_get(g_vbuf[0], ea_v_base, cur_dma, TAG_W0, 0, 0);

    dma_wait(1u << TAG_CTRL);

    vec_short8 qq[CELL_MAX_BATCH][2][8] __attribute__((aligned(16)));
    int32_t qsum128[CELL_MAX_BATCH][2];
    float   qscale[CELL_MAX_BATCH][2];
    float   run_max[CELL_MAX_BATCH][2];
    float   run_sum[CELL_MAX_BATCH][2];
    float   run_vbias[CELL_MAX_BATCH][2];

    for (uint32_t bi = 0; bi < B; bi++) {
        for (uint32_t hi = 0; hi < n_h; hi++) {
            quantize_q64_spu(g_qvec_b[bi] + hi * 16u, qq[bi][hi], &qsum128[bi][hi], &qscale[bi][hi]);
            run_max[bi][hi]   = -1e30f;
            run_sum[bi][hi]   = 0.0f;
            run_vbias[bi][hi] = 0.0f;
        }
        for (uint32_t j = 0; j < n_h * 16u; j++) g_ovec_b[bi][j] = spu_splats(0.0f);
    }

    const vec_uint4   vzero  = spu_splats(0u);
    const vec_uchar16 u8_lo8 = { 0,16, 0,17, 0,18, 0,19, 0,20, 0,21, 0,22, 0,23 };
    const vec_uchar16 u8_hi8 = { 0,24, 0,25, 0,26, 0,27, 0,28, 0,29, 0,30, 0,31 };
    const vec_uchar16 u8_w0  = { 0,0,0,16, 0,0,0,17, 0,0,0,18, 0,0,0,19 };
    const vec_uchar16 u8_w1  = { 0,0,0,20, 0,0,0,21, 0,0,0,22, 0,0,0,23 };
    const vec_uchar16 u8_w2  = { 0,0,0,24, 0,0,0,25, 0,0,0,26, 0,0,0,27 };
    const vec_uchar16 u8_w3  = { 0,0,0,28, 0,0,0,29, 0,0,0,30, 0,0,0,31 };

    float scores[CELL_MAX_BATCH][2][ATTN_BLK + 4u] __attribute__((aligned(16)));
    uint32_t cur = 0;

    for (;;) {
        uint32_t next = cur ^ 1u;
        uint32_t rem = max_seq_len - next_t;
        uint32_t next_n = 0;
        if (rem > 0) {
            next_n = rem > ATTN_BLK ? ATTN_BLK : rem;
            uint64_t off = (uint64_t)next_t * (uint64_t)KV_STEP_B;
            uint32_t next_dma = (next_n * KV_STEP_B + 127u) & ~127u;
            mfc_get(g_kbuf[next], ea_k_base + off, next_dma, TAG_W0 + next, 0, 0);
            mfc_get(g_vbuf[next], ea_v_base + off, next_dma, TAG_W0 + next, 0, 0);
        }

        dma_wait(1u << (TAG_W0 + cur));

        uint32_t valid_n[CELL_MAX_BATCH];
        float blk_max[CELL_MAX_BATCH][2];
        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t sl = g_job.pos_b[bi] + 1u;
            if (t_done >= sl) valid_n[bi] = 0;
            else {
                uint32_t r = sl - t_done;
                valid_n[bi] = r > cur_n ? cur_n : r;
            }
            blk_max[bi][0] = -1e30f;
            blk_max[bi][1] = -1e30f;
        }

        /* Shared Q8 K unpack across all B tokens and up to 2 GQA heads! */
        const uint8_t *kp = g_kbuf[cur];
        for (uint32_t t = 0; t < cur_n; t++) {
            const vec_uint4 *kv = (const vec_uint4 *)kp;
            float ks = spu_extract((vec_float4)kv[4], 0);
            vec_short8 k0 = (vec_short8)spu_shuffle(vzero, kv[0], u8_lo8);
            vec_short8 k1 = (vec_short8)spu_shuffle(vzero, kv[0], u8_hi8);
            vec_short8 k2 = (vec_short8)spu_shuffle(vzero, kv[1], u8_lo8);
            vec_short8 k3 = (vec_short8)spu_shuffle(vzero, kv[1], u8_hi8);
            vec_short8 k4 = (vec_short8)spu_shuffle(vzero, kv[2], u8_lo8);
            vec_short8 k5 = (vec_short8)spu_shuffle(vzero, kv[2], u8_hi8);
            vec_short8 k6 = (vec_short8)spu_shuffle(vzero, kv[3], u8_lo8);
            vec_short8 k7 = (vec_short8)spu_shuffle(vzero, kv[3], u8_hi8);
            kp += KV_STEP_B;

            for (uint32_t bi = 0; bi < B; bi++) {
                if (t >= valid_n[bi]) continue;
                for (uint32_t hi = 0; hi < n_h; hi++) {
                    vec_int4 a0 = spu_mule(qq[bi][hi][0], k0);
                    vec_int4 a1 = spu_mulo(qq[bi][hi][0], k0);
                    a0 = spu_mhhadd(qq[bi][hi][1], k1, a0); a1 = spu_madd(qq[bi][hi][1], k1, a1);
                    a0 = spu_mhhadd(qq[bi][hi][2], k2, a0); a1 = spu_madd(qq[bi][hi][2], k2, a1);
                    a0 = spu_mhhadd(qq[bi][hi][3], k3, a0); a1 = spu_madd(qq[bi][hi][3], k3, a1);
                    a0 = spu_mhhadd(qq[bi][hi][4], k4, a0); a1 = spu_madd(qq[bi][hi][4], k4, a1);
                    a0 = spu_mhhadd(qq[bi][hi][5], k5, a0); a1 = spu_madd(qq[bi][hi][5], k5, a1);
                    a0 = spu_mhhadd(qq[bi][hi][6], k6, a0); a1 = spu_madd(qq[bi][hi][6], k6, a1);
                    a0 = spu_mhhadd(qq[bi][hi][7], k7, a0); a1 = spu_madd(qq[bi][hi][7], k7, a1);
                    float sa = (float)(hsum_i4(spu_add(a0, a1)) - qsum128[bi][hi]) * (qscale[bi][hi] * ks);
                    scores[bi][hi][t] = sa;
                    if (sa > blk_max[bi][hi]) blk_max[bi][hi] = sa;
                }
            }
        }

        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t vn = valid_n[bi];
            if (vn == 0) continue;
            for (uint32_t hi = 0; hi < n_h; hi++) {
                float new_max = blk_max[bi][hi] > run_max[bi][hi] ? blk_max[bi][hi] : run_max[bi][hi];
                vec_float4 *ov = g_ovec_b[bi] + hi * 16u;
                if (t_done > 0 && new_max > run_max[bi][hi]) {
                    float alpha = scalar_fast_expf(run_max[bi][hi] - new_max);
                    vec_float4 va = spu_splats(alpha);
                    run_sum[bi][hi] *= alpha;
                    run_vbias[bi][hi] *= alpha;
                    for (uint32_t j = 0; j < 16u; j++) ov[j] = spu_mul(ov[j], va);
                }
                run_max[bi][hi] = new_max;
                uint32_t n4 = (vn + 3u) & ~3u;
                for (uint32_t t = vn; t < n4; t++) scores[bi][hi][t] = -100.0f;
                vec_float4 vmax = spu_splats(new_max);
                vec_float4 *sp = (vec_float4 *)scores[bi][hi];
                for (uint32_t t = 0; t < (n4 >> 2); t++) {
                    sp[t] = spu_fast_expf(spu_sub(sp[t], vmax));
                }
            }
        }

        /* Shared Q8 V unpack across all B tokens and up to 2 GQA heads! */
        const uint8_t *vp = g_vbuf[cur];
        for (uint32_t t = 0; t < cur_n; t++) {
            const vec_uint4 *vv = (const vec_uint4 *)vp;
            float vs = spu_extract((vec_float4)vv[4], 0);
            vp += KV_STEP_B;
            vec_float4 v0  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w0), 0);
            vec_float4 v1  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w1), 0);
            vec_float4 v2  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w2), 0);
            vec_float4 v3  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w3), 0);
            vec_float4 v4  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w0), 0);
            vec_float4 v5  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w1), 0);
            vec_float4 v6  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w2), 0);
            vec_float4 v7  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w3), 0);
            vec_float4 v8  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w0), 0);
            vec_float4 v9  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w1), 0);
            vec_float4 v10 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w2), 0);
            vec_float4 v11 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w3), 0);
            vec_float4 v12 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w0), 0);
            vec_float4 v13 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w1), 0);
            vec_float4 v14 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w2), 0);
            vec_float4 v15 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w3), 0);

            for (uint32_t bi = 0; bi < B; bi++) {
                if (t >= valid_n[bi]) continue;
                for (uint32_t hi = 0; hi < n_h; hi++) {
                    float w = scores[bi][hi][t];
                    run_sum[bi][hi] += w;
                    float we = w * vs;
                    run_vbias[bi][hi] += we;
                    vec_float4 vw = spu_splats(we);
                    vec_float4 *ov = g_ovec_b[bi] + hi * 16u;
                    ov[0]  = spu_madd(vw, v0,  ov[0]);  ov[1]  = spu_madd(vw, v1,  ov[1]);
                    ov[2]  = spu_madd(vw, v2,  ov[2]);  ov[3]  = spu_madd(vw, v3,  ov[3]);
                    ov[4]  = spu_madd(vw, v4,  ov[4]);  ov[5]  = spu_madd(vw, v5,  ov[5]);
                    ov[6]  = spu_madd(vw, v6,  ov[6]);  ov[7]  = spu_madd(vw, v7,  ov[7]);
                    ov[8]  = spu_madd(vw, v8,  ov[8]);  ov[9]  = spu_madd(vw, v9,  ov[9]);
                    ov[10] = spu_madd(vw, v10, ov[10]); ov[11] = spu_madd(vw, v11, ov[11]);
                    ov[12] = spu_madd(vw, v12, ov[12]); ov[13] = spu_madd(vw, v13, ov[13]);
                    ov[14] = spu_madd(vw, v14, ov[14]); ov[15] = spu_madd(vw, v15, ov[15]);
                }
            }
        }

        t_done += cur_n;
        if (next_n == 0) break;
        cur = next;
        cur_n = next_n;
        next_t += next_n;
    }

    for (uint32_t bi = 0; bi < B; bi++) {
        for (uint32_t hi = 0; hi < n_h; hi++) {
            vec_float4 inv = spu_fast_recip(spu_splats(run_sum[bi][hi]));
            vec_float4 bias = spu_splats(128.0f * run_vbias[bi][hi]);
            vec_float4 *ov = g_ovec_b[bi] + hi * 16u;
            for (uint32_t j = 0; j < 16u; j++) ov[j] = spu_mul(spu_sub(ov[j], bias), inv);
        }
        mfc_put(g_ovec_b[bi], g_job.ea_y + (uint64_t)bi * o_stride + (uint64_t)h0 * 256ULL,
                n_h * 256u, TAG_PUT0, 0, 0);
    }
    dma_wait(1u << TAG_PUT0);
}

static void run_attn_batch(void) {
    uint32_t B = g_job.batch;
    if (B > CELL_MAX_BATCH) B = CELL_MAX_BATCH;
    uint32_t n_heads    = g_job.M;
    uint32_t n_kv_heads = g_job.p0;
    uint32_t max_seq    = g_job.p1;
    uint32_t id         = g_init.spe_id;
    uint32_t kv_stride_slots = g_job.attn_kv_stride_slots;

    if (kv_stride_slots == 0u) {
        /* Mode A: Shared causal KV cache (Batched Prefill & Speculative Verification) */
        if (n_heads == 9u && n_kv_heads == 3u && g_job.spe_count == 6u) {
            uint32_t kvh = id >> 1;
            if ((id & 1u) == 0u) {
                run_attn_group_batch_causal(kvh * 3u, 2u, kvh, B, n_heads, max_seq);
            } else {
                run_attn_group_batch_causal(kvh * 3u + 2u, 1u, kvh, B, n_heads, max_seq);
            }
            return;
        }
        uint32_t kv_mul = n_heads / n_kv_heads;
        for (uint32_t h = id; h < n_heads; h += g_job.spe_count) {
            run_attn_group_batch_causal(h, 1u, h / kv_mul, B, n_heads, max_seq);
        }
    } else {
        /* Mode B: Independent per-stream KV caches (Concurrent Multi-Request Batching) */
        uint64_t q_stride      = (uint64_t)g_job.p2 * 4ULL;
        uint64_t o_stride      = (uint64_t)n_heads * 256ULL;
        uint64_t kv_head_bytes = (uint64_t)max_seq * (uint64_t)KV_STEP_B;
        uint64_t kv_strm_bytes = (uint64_t)kv_stride_slots * (uint64_t)KV_STEP_B;
        if (n_heads == 9u && n_kv_heads == 3u && g_job.spe_count == 6u) {
            uint32_t kvh = id >> 1;
            uint32_t h0  = ((id & 1u) == 0u) ? (kvh * 3u) : (kvh * 3u + 2u);
            uint32_t n_h = ((id & 1u) == 0u) ? 2u : 1u;
            for (uint32_t bi = 0; bi < B; bi++) {
                uint64_t ea_k = g_job.ea_x     + (uint64_t)bi * kv_strm_bytes + (uint64_t)kvh * kv_head_bytes;
                uint64_t ea_v = g_job.ea_xsum8 + (uint64_t)bi * kv_strm_bytes + (uint64_t)kvh * kv_head_bytes;
                run_attn_group_ea(n_h,
                                  g_job.ea_w + (uint64_t)bi * q_stride + (uint64_t)h0 * 256ULL,
                                  ea_k, ea_v,
                                  g_job.ea_y + (uint64_t)bi * o_stride + (uint64_t)h0 * 256ULL,
                                  g_job.pos_b[bi] + 1u);
            }
            return;
        }
        uint32_t kv_mul = n_heads / n_kv_heads;
        for (uint32_t bi = 0; bi < B; bi++) {
            for (uint32_t h = id; h < n_heads; h += g_job.spe_count) {
                uint32_t kvh = h / kv_mul;
                uint64_t ea_k = g_job.ea_x     + (uint64_t)bi * kv_strm_bytes + (uint64_t)kvh * kv_head_bytes;
                uint64_t ea_v = g_job.ea_xsum8 + (uint64_t)bi * kv_strm_bytes + (uint64_t)kvh * kv_head_bytes;
                run_attn_group_ea(1u,
                                  g_job.ea_w + (uint64_t)bi * q_stride + (uint64_t)h * 256ULL,
                                  ea_k, ea_v,
                                  g_job.ea_y + (uint64_t)bi * o_stride + (uint64_t)h * 256ULL,
                                  g_job.pos_b[bi] + 1u);
            }
        }
    }
}

static void run_attn(void) {
    uint32_t n_heads    = g_job.M;
    uint32_t seq_len    = g_job.K + 1u;
    uint32_t n_kv_heads = g_job.p0;
    uint32_t max_seq    = g_job.p1;
    uint32_t id         = g_init.spe_id;

    /* Fast GQA-paired path for 9 Q heads / 3 KV heads across 6 SPEs:
       SPE 0 -> heads 0,1 (kvh 0) | SPE 1 -> head 2 (kvh 0)
       SPE 2 -> heads 3,4 (kvh 1) | SPE 3 -> head 5 (kvh 1)
       SPE 4 -> heads 6,7 (kvh 2) | SPE 5 -> head 8 (kvh 2)
       Halves K/V DMA traffic on the critical 2-head SPEs! */
    if (n_heads == 9u && n_kv_heads == 3u && g_job.spe_count == 6u) {
        uint32_t kvh = id >> 1;
        if ((id & 1u) == 0u) {
            run_attn_group(kvh * 3u, 2u, kvh, seq_len, max_seq);
        } else {
            run_attn_group(kvh * 3u + 2u, 1u, kvh, seq_len, max_seq);
        }
        return;
    }

    uint32_t kv_mul = n_heads / n_kv_heads;
    for (uint32_t h = id; h < n_heads; h += g_job.spe_count) {
        run_attn_group(h, 1u, h / kv_mul, seq_len, max_seq);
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

        int want_stat = (g_job.cmd == CELL_CMD_LM_ARGMAX ||
                         g_job.cmd == CELL_CMD_LM_ARGMAX_BATCH ||
                         (g_job.cmd == CELL_CMD_MATVEC && g_job.M >= 4096u));
        uint32_t t0 = 0;
        if (want_stat) {
            spu_write_decrementer(0xFFFFFFFFu);
            t0 = spu_read_decrementer();
        }

        if (g_job.cmd == CELL_CMD_MATVEC) {
            run_matvec_out();
        } else if (g_job.cmd == CELL_CMD_LM_ARGMAX) {
            run_lm_argmax();
        } else if (g_job.cmd == CELL_CMD_GATE_UP_SWIGLU) {
            run_gate_up_swiglu();
        } else if (g_job.cmd == CELL_CMD_SWIGLU) {
            run_swiglu();
        } else if (g_job.cmd == CELL_CMD_ATTN) {
            run_attn();
        } else if (g_job.cmd == CELL_CMD_MATVEC_BATCH) {
            run_matvec_batch();
        } else if (g_job.cmd == CELL_CMD_GATE_UP_SWIGLU_BATCH) {
            run_gate_up_swiglu_batch();
        } else if (g_job.cmd == CELL_CMD_LM_ARGMAX_BATCH) {
            run_lm_argmax_batch();
        } else if (g_job.cmd == CELL_CMD_ATTN_BATCH) {
            run_attn_batch();
        }

        if (want_stat) {
            uint32_t t1 = spu_read_decrementer();
            uint32_t dt = t0 - t1;
            g_stat.last_ticks = dt;
            g_stat.total_ticks += dt;
            mfc_put(&g_stat, my_stat_ea, sizeof(g_stat), TAG_CTRL, 0, 0);
            dma_wait(1u << TAG_CTRL);
        }

        spu_write_out_mbox(seq);
    }
    return 0;
}
