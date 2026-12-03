#ifndef CELL_LLM_IPC_H
#define CELL_LLM_IPC_H

#include <stdint.h>

#define CELL_LLM_NUM_SPES 6
#define CELL_LLM_MAGIC    0x434C4C4Du /* "CLLM" */

#define CELL_CMD_SHUTDOWN       0u
#define CELL_CMD_MATVEC         1u
#define CELL_CMD_SWIGLU         2u
#define CELL_CMD_ATTN           3u
#define CELL_CMD_LM_ARGMAX      4u
#define CELL_CMD_GATE_UP_SWIGLU 5u

/*
 * 128-byte aligned job descriptor read by all 6 SPEs on each MMIO mailbox doorbell.
 */
typedef struct {
    uint64_t ea_w;      /* MATVEC: W_q4 | SWIGLU: gate | ATTN: Q [n_heads * 64] */
    uint64_t ea_x;      /* MATVEC: x    | SWIGLU: up   | ATTN: K_layer [n_kv * max_seq * 64] */
    uint64_t ea_xsum8;  /* MATVEC: xs8  | SWIGLU: -    | ATTN: V_layer [n_kv * max_seq * 64] */
    uint64_t ea_y;      /* MATVEC: y    | SWIGLU: hb   | ATTN: att_out [n_heads * 64] */
    uint64_t ea_stats;  /* base EA of cell_spe_stat_t[6] (128B aligned) */
    uint32_t cmd;       /* CELL_CMD_* */
    uint32_t seq;       /* monotonic job sequence number */
    uint32_t M;         /* MATVEC: M | SWIGLU: H | ATTN: n_heads */
    uint32_t K;         /* MATVEC: K | SWIGLU: - | ATTN: pos (inclusive, seq_len = pos + 1) */
    uint32_t spe_count; /* active SPE count (6) */
    uint32_t p0;        /* ATTN: n_kv_heads */
    uint32_t p1;        /* ATTN: max_seq */
    uint32_t p2;        /* ATTN: head_dim (64) */
    uint32_t pad[14];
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
    uint32_t pad[21];
} __attribute__((aligned(128))) cell_spe_stat_t;

typedef struct {
    uint64_t ea_job;
    uint64_t ea_stats;
    uint32_t spe_id;
    uint32_t spe_count;
    uint32_t pad[26];
} __attribute__((aligned(128))) cell_spe_init_t;

#endif /* CELL_LLM_IPC_H */
