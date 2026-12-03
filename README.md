# cell-llm

Bare-metal-style LLM inference engine written from scratch in pure C + Cell SPU intrinsics for a **2006 Sony PlayStation 3** (Cell Broadband Engine: 1 PowerPC PPE + 6 Synergistic Processing Elements, 215 MiB usable XDR DRAM).

- **Zero `llama.cpp`, zero CUDA, zero Python runtime, zero ML frameworks**
- **`224.32 tok/s`** peak concurrent 4-stream serving (`215.53 tok/s` mean, `4.46 ms/tok` effective — breaking the PS3's theoretical single-token XDR DRAM bandwidth ceiling of `~217 tok/s`), **`289.5 tok/s`** batched `B=4` prefill, **`192.83 tok/s`** lossless single-stream speculative decoding (`--spec`, 100% bit-identical greedy output), and **`155.17 tok/s`** peak single-token `B=1` decode running `SmolLM2-135M-Instruct` (Q4) 100% resident in PS3 XDR DRAM
- **`141.1×` faster** single-token (`B=1`), **`175.3×` faster** lossless speculative (`--spec`), **`203.9×` faster** concurrent 4-stream (`--batch-bench`), and **`208.3×` faster** prefill than tuned 2-thread upstream `llama.cpp` (`1.10 tok/s` decode / `1.39 tok/s` prefill) on the exact same PlayStation 3 (`675×` faster than default 4-thread `llama.cpp` at `0.23 tok/s`)
- **`96.7 GFLOP/s` effective on 4-bit compressed weights** (`B=4` LM head at `187.1k` ticks / `2.34 ms`, **`0.05%` spread** across `SPE0`–`SPE5`) and **`17.36 GB/s` sustained `B=1` LM-head XDR bandwidth**
- **`54.4 KiB` SPU `.text`** (`234.1 KiB / 256 KiB` Local Store, `28 KiB` stack headroom) vs `12 MB` stripped `llama.cpp`

---

## Verified Real PlayStation 3 Benchmarks (`v7`)

Hardware: **2006 Sony PlayStation 3** (`Linux 6.12.62 ppc64`, Cell Broadband Engine `3.192 GHz`, 6 active SPUs, `79.8 MHz` decrementer, `215 MiB` visible XDR DRAM).
Model: `HuggingFaceTB/SmolLM2-135M-Instruct` (30 layers, `dim=576`, `hidden=1536`, GQA `9/3`, `vocab=49,152`, 4-bit block-32 quantization, `MAX_SEQ=512` Q8 KV cache — 100% backwards-compatible `.cbin` v1 format).

| Metric | Upstream `llama.cpp` (`ee46715`, 2-thr best) | `cell-llm` (PPE `-O3` baseline) | `cell-llm v6` (6× SPE `B=1`) | **`cell-llm v7` (6× SPE Batched `B=4`)** | Speedup vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **Prefill (41 tokens)** | `29.45 s` (`1.39 tok/s`) | `37.2 s` (`1.1 tok/s`) | `0.22 s` (`185.8 tok/s`) | **`0.14 s` (`289.5 tok/s` peak, `269.7` mean)** | **`208.3×`** |
| **Single-Token Decode (`B=1`)** | `1.10 tok/s` (`908.9 ms/tok`)* | `0.93 tok/s` (`1,074 ms/tok`) | `150.72 tok/s` (`6.63 ms/tok`) | **`155.17 tok/s` peak** (`6.44 ms/tok`)** | **`141.1×`** |
| **Lossless Speculative (`--spec`, RAG 96% acc)** | `1.10 tok/s` | `0.93 tok/s` | `150.72 tok/s` | **`192.83 tok/s` peak** (`182.32` mean, `5.19 ms/tok`) | **`175.3×`** |
| **Concurrent 4-Stream (`--batch-bench 7`)** | `1.10 tok/s` | — | — | **`224.32 tok/s` peak** (`215.53` mean, `4.46 ms/tok`) | **`203.9×`** |
| **Model Load Time** | `33.36 s` (BE GGUF) | `~6 s` | `5.3–8.3 s` (`mlock()`) | **`5.3–8.3 s`** (`mlock()`) | **`4.0× – 6.3×`** |
| **Weight File Size** | `85.93 MiB` (`Q4_0` BE GGUF) | `80.29 MiB` (`CELL-Q4_32`) | `80.29 MiB` (`CELL-Q4_32`) | **`80.29 MiB` (`CELL-Q4_32`)** | `1.07×` smaller |
| **Context / KV Cache** | fp16 KV | fp32 KV | `512` tok (`7.03 MiB` Q8) | **`512` tok (`7.03 MiB` Q8)** | `2×` ctx / `40%` less RAM |
| **SPU `.text` / Local Store** | `12 MB` stripped (`18 MB` raw) | `67 KB` | `24.7 KiB` `.text` (`156.8 KiB` LS) | **`54.4 KiB` `.text` (`234.1 / 256 KiB` LS)** | **`>40×` smaller** |

*\*Upstream `llama.cpp` compiled natively on the PS3 with `libggml`/`libggml-cpu` at `-O3 -mcpu=cell -mtune=cell` (PowerPC AltiVec quants enabled) and endian-swapped `SmolLM2-135M-Instruct-Q4_0-BE.gguf`. Default `n_threads=4` scored `0.23 tok/s` (`4,380 ms/tok`, `675×` slower than `v7` `B=1`); `n_threads=1` scored `1.03 tok/s`; `n_threads=2` (matching the PPE's 2 SMT threads) was `llama.cpp`'s best score at `1.10 tok/s`.*
*\*\*Measured with `--bench 7` on the live PS3 desktop (which wakes once per second for the status bar; clean runs consistently hit `154.5–155.2 tok/s` `B=1`, `288–289.5 tok/s` prefill, `192.8 tok/s` `--spec`, and `218–224.3 tok/s` `--batch-bench`).*

### Per-Step Millisecond Breakdown (`v7` Batched `B=4`, 4 Tokens/Step, `18.55 ms` profiled / `17.83 ms` unprofiled)
- **30-Layer Batched `B=4` Q4×Q11 GEMM (`QKV`, `W_o`, fused `gate+up+SwiGLU`, `W_down`):** `12.15 ms` (`3.04 ms/tok`)
- **Batched `B=4` Tied LM Head (`49,152 × 576`) + SIMD Argmax + Exact Per-Slot Rep Penalty:** `2.48 ms` (`0.62 ms/tok`, **`96.7 GFLOP/s` effective on 4-bit weights**)
- **6-SPE GQA-Paired Q8 FlashAttention-2 (`B=4` causal shared KV or 4 independent KV streams):** `1.90 ms` (`0.48 ms/tok`)
- **PowerPC AltiVec Fused `add_rmsnorm` + AltiVec RoPE + AltiVec Q8 `quantize_kv_step` (PPE):** `2.02 ms` (`1.14 ms` norm + `0.88 ms` RoPE+KV)
- **6-SPE Hardware Decrementer Balance (`79.8 MHz`, `B=4` LM head):** `187,114` – `187,211` ticks (**`0.05%` spread** across `SPE0`–`SPE5`)

---

## Architecture Highlights (`v7`)

1. **Register-Blocked `B=4` Integer `Q4 × Q11` SPU GEMM (`matvec_4rows_b4`, `spu/cell_llm_spu.c`):**
   - Unpacks each `4×32` `CELL-Q4_32` weight tile **once** from XDR DRAM and multiplies it against **4 activation vectors simultaneously** across 16 single-register `int32` accumulators (`spu_mule` / `spu_mhhadd` / `spu_madd`) with zero register spills across Cell SPU's 128 registers.
   - Pre-splats `vec_int4` activation sums and `vec_float4` scales once during quantization, interleaves Pass 4 `mpya`s with token-by-token 4×4 transposes, fetches all `4 × 576` floats in a single 9 KiB MFC DMA transfer, and routes `B=2` to a dedicated hand-unrolled `matvec_4rows_b2` kernel.
2. **Batched `B=4` Prefill + Zero-RAM Lossless Speculative Decoding (`--spec`) + 4-Stream Serving (`--batch-bench`):**
   - **Batched Prefill (on by default):** Processes prompts 4 tokens per XDR weight sweep via `CELL_CMD_MATVEC_BATCH`, `CELL_CMD_GATE_UP_SWIGLU_BATCH`, and causal-masked `CELL_CMD_ATTN_BATCH`, jumping prefill from `185.8 tok/s` to **`289.5 tok/s`**.
   - **Lossless N-Gram Speculative Decoding (`--spec`):** Zero-RAM prompt/context suffix-matching drafter (`~5 µs` on PPE) drafts up to `K=3` tokens and verifies all `B=4` positions in one batched 6-SPE sweep with exact per-slot repetition-penalty tracking — verified **100% bit-identical** to `B=1` greedy output (zero overhead fallback to `B=1` when no suffix matches).
   - **Concurrent 4-Stream Serving (`--batch-bench <N>`):** Runs 4 independent prompts in lockstep with separate Q8 KV caches (`14.1 MiB` total for 4 streams at `MAX_SEQ=256`, fitting cleanly inside PS3's `149 MiB` free XDR RAM), sharing one `80.29 MiB` XDR weight sweep per step to hit **`224.32 tok/s`** aggregate (`56.1 tok/s/stream`).
3. **128-Byte Cell Cache-Line DMA Alignment + 4-Deep Power-of-2 Ring:**
   - Clamps each SPE's tile batch size to a multiple of 4 (`batch_tiles &= ~3u`, e.g. `8 × 1440 = 11,520 B = 90 × 128 B`), preventing unaligned 16-byte Element Interconnect Bus splits and sustaining `17.36 GB/s` on `B=1` LM head and `96.7 GFLOP/s` on `B=4` LM head.
4. **Fused `CELL_CMD_GATE_UP_SWIGLU(_BATCH)` + GQA-Paired 8-Bit KV FlashAttention-2:**
   - Computes `gate` into Local Store, streams `up`, applies 4-wide SIMD `SiLU(gate) * up` in-register, and issues 128B-aligned `mfc_put` writes.
   - Zero-copy strided Q reads (`q_stride = QKV`) and 80-byte Q8 KV cache steps (`64 × uint8` + `fp32` scale + 12 B pad, `MAX_SEQ=512`, `7.03 MiB`), with shared K/V DMA and unpacking across paired GQA heads and batched causal queries.
5. **Zero-Syscall MMIO Mailboxes + PowerPC AltiVec PPE (`ppe/cell_llm.c`, `ppe/cell_llm_web.h`):**
   - Persistent SPE contexts dispatched via direct `SPE_MAP_PS` memory-mapped `SPU_In_Mbox` / `SPU_Out_Mbox` registers with `lwsync` ordering.
   - PowerPC AltiVec (`<altivec.h>`) vectorized `rmsnorm`, fused residual `add_rmsnorm`, vectorized `apply_rope`, and vectorized Q8 `quantize_kv_step` (boosting `B=1` decode from `150.72` to **`155.17 tok/s`**).
   - Built-in `--bench <N>`, `--batch-bench <N>`, `--spec`, `--profile`, `--chat` (sticky `nvtop`-style ANSI terminal HUD), and `--serve 8080` (pure-C Web Chat + OpenAI-compatible `POST /v1/chat/completions` SSE server).

---

## Quick Start

### 1. Convert `SmolLM2-135M-Instruct` Weights & Tokenizer (on any x86-64 or PS3 host)

Download `model.safetensors` and `tokenizer.json` from `HuggingFaceTB/SmolLM2-135M-Instruct`, then run:

```bash
make convert_cellq4
./convert_cellq4 weights/model.safetensors weights/smollm2-135m-cellq4.cbin
python3 tools/export_tokenizer.py weights/tokenizer.json weights/smollm2.ctok
```

### 2. Build on PlayStation 3 (Linux `ppc64` + `spu-gcc` + `libspe2`)

```bash
make SPU_CC=/path/to/spu-gcc SPU_SIZE=/path/to/spu-size \
     LIBSPE2_INC=/path/to/libspe2/include LIBSPE2_LIB=/path/to/libspe2/lib
```

### 3. Run on PlayStation 3

```bash
# Single prompt or multi-run benchmark (B=4 batched prefill + B=1 decode)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf \
           --bench 7 --profile \
           --prompt "Explain in two short sentences how a GPU works."

# Lossless speculative decoding (--spec, 100% bit-identical greedy output)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf \
           --spec --bench 7 \
           --prompt "Rewrite this sentence with exact technical terms: The Sony PlayStation 3 Cell Broadband Engine combines one PowerPC Processing Element with six Synergistic Processing Elements connected by a high-speed Element Interconnect Bus and 215 MiB of XDR DRAM."

# Concurrent 4-stream batched serving benchmark (224 tok/s aggregate)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf \
           --batch-bench 7 --max-tokens 64

# Sticky nvtop-style terminal HUD chat
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf --chat

# Embedded Web Chat + OpenAI /v1/chat/completions SSE server
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf --serve 8080

# PPE -O3 CPU-only baseline comparison (same weights)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok --ppe-only \
           --prompt "Explain in two short sentences how a GPU works."
```

---

## License

MIT — Venia LLC (`@veniallc`)
