# cell-llm

C inference engine for `HuggingFaceTB/SmolLM2-135M-Instruct` (4-bit block-32 quantization) targeting the Sony PlayStation 3 Cell Broadband Engine (1 PowerPC PPE, 6 user-accessible SPEs, `215 MiB` visible XDR DRAM, Linux `ppc64`, `libspe2`).

The engine runs transformer matvec, SwiGLU, FlashAttention-2, and LM-head argmax across the 6 SPEs (`spu/cell_llm_spu.c`, `54.4 KiB` SPU `.text`), with RMSNorm, RoPE, KV quantization, tokenization, and dispatch on the PPE (`ppe/cell_llm.c`).

## Benchmarks

Measured on a 2006 Sony PlayStation 3 (`Linux 6.12.62 ppc64`, Cell BE `3.192 GHz`, 6 active SPUs, `79.8 MHz` decrementer, `215 MiB` visible XDR DRAM) running `SmolLM2-135M-Instruct` (30 layers, `dim=576`, `hidden=1536`, GQA `9/3`, `vocab=49,152`, `80.29 MiB` `CELL-Q4_32` weights, `MAX_SEQ=512` 8-bit KV cache).

| Mode | `llama.cpp` (`ee46715`, 2 threads) | `cell-llm` PPE-only (`-O3`) | `cell-llm` v6 (6x SPE, `B=1`) | `cell-llm` v7 (6x SPE, `B=4`) |
| --- | ---: | ---: | ---: | ---: |
| Prefill (41 tokens) | 1.39 tok/s (29.45 s) | 1.1 tok/s (37.2 s) | 185.8 tok/s (0.22 s) | 289.5 tok/s peak / 269.7 mean (0.14 s) |
| Single-token decode (`B=1`) | 1.10 tok/s (908.9 ms/tok) | 0.93 tok/s (1,074 ms/tok) | 150.72 tok/s (6.63 ms/tok) | 155.17 tok/s peak (6.44 ms/tok) |
| Speculative decode (`--spec`, 96% acc) | 1.10 tok/s | 0.93 tok/s | 150.72 tok/s | 192.83 tok/s peak / 182.32 mean (5.19 ms/tok) |
| 4-stream batch (`--batch-bench 7`) | 1.10 tok/s | — | — | 224.32 tok/s peak / 215.53 mean (4.46 ms/tok) |
| Model load | 33.36 s (BE GGUF) | ~6 s | 5.3–8.3 s (`mlock`) | 5.3–8.3 s (`mlock`) |
| Weight file | 85.93 MiB (`Q4_0` BE GGUF) | 80.29 MiB | 80.29 MiB | 80.29 MiB |
| KV cache | fp16 | fp32 | 7.03 MiB Q8 (512 ctx) | 7.03 MiB Q8 (512 ctx) |
| Binary / SPU code | 12 MB stripped | 67 KB | 24.7 KiB SPU `.text` (156.8 KiB LS) | 54.4 KiB SPU `.text` (234.1 / 256 KiB LS) |

Benchmark notes:
- Upstream `llama.cpp` (`ee46715`) was built natively on the PS3 with `libggml` / `libggml-cpu` compiled at `-O3 -mcpu=cell -mtune=cell` (PowerPC AltiVec quants enabled) using an endian-swapped `SmolLM2-135M-Instruct-Q4_0-BE.gguf`. Because `llama.cpp` runs on the PPE only, 2 threads (matching the PPE's 2 SMT threads) gave its fastest result (`1.10 tok/s`); 1 thread scored `1.03 tok/s` and default 4 threads scored `0.23 tok/s`.
- `cell-llm` runs were measured with `--bench 7` on the live PS3 desktop (status bar wakes once per second). Uninterrupted runs measure `154.5–155.2 tok/s` (`B=1`), `288–289.5 tok/s` (prefill), `192.8 tok/s` (`--spec`), and `218–224.3 tok/s` (`--batch-bench`).

### Per-Step Breakdown (`B=4`, 4 tokens/step, `18.55 ms` profiled / `17.83 ms` unprofiled)

- 30-layer batched `Q4xQ11` GEMM (`QKV`, `W_o`, fused `gate+up+SwiGLU`, `W_down`): `12.15 ms` (`3.04 ms/tok`)
- Tied LM head (`49,152 x 576`) + argmax + per-slot repetition penalty: `2.48 ms` (`0.62 ms/tok`, `96.7 GFLOP/s` effective on 4-bit weights; `187,114–187,211` ticks at `79.8 MHz`, `0.05%` spread across `SPE0`–`SPE5`)
- 6-SPE GQA-paired Q8 FlashAttention-2: `1.90 ms` (`0.48 ms/tok`)
- PPE AltiVec fused `add_rmsnorm`, RoPE, and Q8 KV quantization: `2.02 ms` (`1.14 ms` norm, `0.88 ms` RoPE+KV)

## Implementation Notes

- **Weight layout (`CELL-Q4_32`, `tools/convert_cellq4.c`):** Big-endian 4-row interleaved tiles, 16-byte aligned, block-32 quantization with fp32 group scales. Weights are pinned in physical RAM via `mlock()` to avoid paging against the PS3's disk.
- **128-byte cache-line DMA alignment (`ppe/cell_llm.c`, `spu/cell_llm_spu.c`):** Each SPE clamps its tile batch count to a multiple of 4 (`batch_tiles &= ~3u`, e.g., `8 x 1,440 B = 11,520 B = 90 x 128 B`) across a 4-deep power-of-2 DMA ring. Avoiding unaligned 16-byte EIB splits raised sustained `B=1` LM-head XDR throughput from `12.7 GB/s` to `17.36 GB/s`.
- **Integer `Q4 x Q11` SPU matvec/GEMM (`spu/cell_llm_spu.c`):** Input activations are quantized to signed 11-bit `int16` pairs and multiplied against unpacked 4-bit weights using `spu_mule` / `spu_mhhadd` / `spu_madd`, avoiding float conversion instructions in the inner loop. `matvec_4rows_b4` unpacks each `4x32` weight tile once for 4 tokens across 16 `int32` accumulators without register spills; `matvec_4rows_b2` handles `B=2`.
- **Fused `GATE_UP_SWIGLU` and Q8 KV FlashAttention-2:** Fusing `gate`, `up`, and `SiLU` eliminates 30 SPE dispatches per token. KV cache entries are stored as 80-byte Q8 blocks (`64 x uint8` + `fp32` scale + padding, `7.03 MiB` at `MAX_SEQ=512`), sharing K/V DMA across paired GQA heads.
- **Zero-syscall dispatch (`include/cell_llm_ipc.h`):** Persistent SPE worker contexts receive doorbells over `SPE_MAP_PS` memory-mapped `SPU_In_Mbox` / `SPU_Out_Mbox` registers with `lwsync` ordering.
- **Batching and speculative decoding (`ppe/cell_llm.c`):**
  - Batched `B=4` prefill is enabled by default.
  - `--spec` runs a prompt/context suffix-matching N-gram drafter (`~5 us` on PPE) drafting up to `K=3` tokens verified in one `B=4` SPE sweep, producing output bit-identical to `B=1` greedy decode and falling back to `B=1` when no suffix matches.
  - `--batch-bench <N>` runs 4 independent prompts in lockstep (`14.1 MiB` for 4 Q8 KV caches at `MAX_SEQ=256`) sharing one weight sweep per step.

## Build and Usage

### 1. Convert weights and tokenizer (x86-64 or PS3)

Download `model.safetensors` and `tokenizer.json` from `HuggingFaceTB/SmolLM2-135M-Instruct`:

```bash
make convert_cellq4
./convert_cellq4 weights/model.safetensors weights/smollm2-135m-cellq4.cbin
python3 tools/export_tokenizer.py weights/tokenizer.json weights/smollm2.ctok
```

### 2. Build on PlayStation 3 (`ppc64` Linux + `spu-gcc` + `libspe2`)

```bash
make SPU_CC=/path/to/spu-gcc SPU_SIZE=/path/to/spu-size \
     LIBSPE2_INC=/path/to/libspe2/include LIBSPE2_LIB=/path/to/libspe2/lib
```

### 3. Run

```bash
# Multi-run benchmark (B=4 prefill + B=1 decode)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf \
           --bench 7 --profile \
           --prompt "Explain in two short sentences how a GPU works."

# Lossless N-gram speculative decoding (bit-identical to B=1 greedy)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf \
           --spec --bench 7 \
           --prompt "Rewrite this sentence with exact technical terms: The Sony PlayStation 3 Cell Broadband Engine combines one PowerPC Processing Element with six Synergistic Processing Elements connected by a high-speed Element Interconnect Bus and 215 MiB of XDR DRAM."

# 4-stream concurrent benchmark
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf \
           --batch-bench 7 --max-tokens 64

# Interactive terminal chat with SPE telemetry HUD
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf --chat

# Embedded HTTP server (web UI + POST /v1/chat/completions SSE)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf --serve 8080

# PPE-only baseline comparison
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok --ppe-only \
           --prompt "Explain in two short sentences how a GPU works."
```

## Limitations

- The PS3 exposes `215 MiB` of usable XDR DRAM (`~149 MiB` free on a running Linux system), which restricts resident models to small parameter counts (`SmolLM2-135M` at `80.29 MiB` Q4). This is an architecture and memory-bandwidth exercise rather than a practical replacement for larger modern models.
- The `CELL-Q4_32` converter and model dimensions (`576` hidden, `30` layers, `9/3` GQA) are specific to `SmolLM2-135M-Instruct`.
- `--spec` relies on prompt/context suffix matching, so its speedup depends on repetition/copy overlap (e.g., RAG or rewriting prompts) and falls back to `B=1` on open-ended generation.

## License

MIT — Venia LLC
