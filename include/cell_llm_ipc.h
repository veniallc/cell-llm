#ifndef CELL_LLM_IPC_H
#define CELL_LLM_IPC_H

#include <stdint.h>

#define CELL_LLM_NUM_SPES 6
#define CELL_LLM_MAGIC    0x434C4C4Du /* "CLLM" */
#define CELL_MAX_BATCH    4u

#define CELL_CMD_SHUTDOWN             0u
#define CELL_CMD_MATVEC               1u
#define CELL_CMD_SWIGLU               2u
#define CELL_CMD_ATTN                 3u
#define CELL_CMD_LM_ARGMAX            4u
#define CELL_CMD_GATE_UP_SWIGLU       5u
#define CELL_CMD_MATVEC_BATCH         6u
#define CELL_CMD_GATE_UP_SWIGLU_BATCH 7u
#define CELL_CMD_LM_ARGMAX_BATCH      8u
#define CELL_CMD_ATTN_BATCH           9u

/*
 * 128-byte aligned job descriptor read by all 6 SPEs on each MMIO mailbox doorbell.
 */
typedef struct {
    uint64_t ea_w;      /* MATVEC: W_q4 | SWIGLU: gate | ATTN: Q [B * n_heads * 64] */
    uint64_t ea_x;      /* MATVEC: x    | SWIGLU: up   | ATTN: K_layer [n_kv * max_seq * 64] */
    uint64_t ea_xsum8;  /* MATVEC: xs8  | GATE_UP: up_off | LM: seen_bits | ATTN: V_layer */
    uint64_t ea_y;      /* MATVEC: y    | SWIGLU: hb   | ATTN: att_out [B * n_heads * 64] */
    uint64_t ea_stats;  /* base EA of cell_spe_stat_t[6] (128B aligned) */
    uint32_t cmd;       /* CELL_CMD_* */
    uint32_t seq;       /* monotonic job sequence number */
    uint32_t M;         /* MATVEC: M | SWIGLU: H | ATTN: n_heads */
    uint32_t K;         /* MATVEC: K | ATTN: pos0 (inclusive base pos) */
    uint32_t spe_count; /* active SPE count (6) */
    uint32_t p0;        /* MATVEC: tiles_per_spe | ATTN: n_kv_heads */
    uint32_t p1;        /* MATVEC: batch_tiles   | ATTN: max_seq */
    uint32_t p2;        /* LM: use_rep           | ATTN: head_dim (64) */
    uint32_t batch;     /* batch size B in [1..CELL_MAX_BATCH] for *_BATCH cmds */
    uint32_t draft_toks[CELL_MAX_BATCH]; /* LM_ARGMAX_BATCH: speculative tokens for exact rep-pen */
    uint32_t pos_b[CELL_MAX_BATCH];      /* ATTN_BATCH: per-slot causal pos (or KV stream offset) */
    uint32_t attn_kv_stride_slots;       /* ATTN_BATCH: 0=shared causal KV, >0=multi-stream KV stride (in KV_STEP_B units) */
    uint32_t pad[4];
} __attribute__((aligned(128))) cell_job_t;

typedef struct {
    uint32_t spe_id;
    uint32_t last_ticks;
    uint64_t total_ticks;
    uint64_t total_bytes;
    uint64_t total_flops;
    uint32_t jobs_done;
    uint32_t best_idx;
    float    best_val;
    uint32_t best_idx_b[CELL_MAX_BATCH];
    float    best_val_b[CELL_MAX_BATCH];
    uint32_t pad[13];
} __attribute__((aligned(128))) cell_spe_stat_t;

typedef struct {
    uint64_t ea_job;
    uint64_t ea_stats;
    uint32_t spe_id;
    uint32_t spe_count;
    uint32_t pad[26];
} __attribute__((aligned(128))) cell_spe_init_t;

typedef char cell_chk_job_size[(sizeof(cell_job_t) == 128) ? 1 : -1];
typedef char cell_chk_stat_size[(sizeof(cell_spe_stat_t) == 128) ? 1 : -1];
typedef char cell_chk_init_size[(sizeof(cell_spe_init_t) == 128) ? 1 : -1];

#endif /* CELL_LLM_IPC_H */
