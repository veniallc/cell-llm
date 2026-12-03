# cell-llm

Bare-metal-style LLM inference engine written from scratch in pure C + Cell SPU intrinsics for a **2006 Sony PlayStation 3** (Cell Broadband Engine: 1 PowerPC PPE + 6 Synergistic Processing Elements, 215 MiB usable XDR DRAM).

- **Zero `llama.cpp`, zero CUDA, zero Python runtime, zero ML frameworks**
- **`105.6 tok/s`** peak decode (`94.8–101.3 tok/s` sustained) running `SmolLM2-135M-Instruct` (Q4) 100% resident in PS3 XDR DRAM
- **`86.2× – 96.0×` faster** than tuned 2-thread upstream `llama.cpp` (`1.10 tok/s`) on the exact same PlayStation 3 — and **`459×` faster** than default `llama.cpp` (`0.23 tok/s`)
- **`82 KB` stripped engine total** (`67 KB` PPE host + **`15 KB` Cell SPE ELF**, only **`12,928 bytes` / `12.6 KiB`** of SPU `.text` machine code) vs `12 MB` stripped `llama.cpp` (`146×` smaller)
- Compiles natively on the PS3 in **~2 seconds** (vs ~60 min for upstream `llama.cpp`)

---

## Verified Real PlayStation 3 Benchmarks

Hardware: **2006 Sony PlayStation 3** (`Linux 6.12.62 ppc64`, Cell Broadband Engine `3.192 GHz`, 6 active SPUs, `79.8 MHz` decrementer, `215 MiB` visible XDR DRAM).
Model: `HuggingFaceTB/SmolLM2-135M-Instruct` (30 layers, `dim=576`, `hidden=1536`, GQA `9/3`, `vocab=49,152`, 4-bit block-32 quantization).

| Metric | Upstream `llama.cpp` (`ee46715`, 2-thr best) | `cell-llm` (PPE `-O3` baseline) | **`cell-llm` (6× Cell SPE)** | Speedup vs `llama.cpp` |
|---|---:|---:|---:|---:|
| **Decode Speed** | `1.10 tok/s` (`908.9 ms/tok`)* | `0.93 tok/s` (`1,074 ms/tok`) | **`94.8 – 105.6 tok/s`** (`9.5 – 10.6 ms/tok`) | **`86.2× – 96.0×`** |
| **Prefill (41 tokens)** | `29.45 s` (`1.39 tok/s`) | `37.2 s` (`1.1 tok/s`) | **`0.40 s` (`101.7 tok/s`)** | **`73.2×`** |
| **Model Load Time** | `33.36 s` (BE GGUF) | `~6 s` | **`5.3 – 8.3 s`** (`mlock()`) | **`4.0× – 6.3×`** |
| **Weight File Size** | `85.93 MiB` (`Q4_0` BE GGUF) | `80.29 MiB` (`CELL-Q4_32`) | **`80.29 MiB` (`CELL-Q4_32`)** | `1.07×` smaller |
| **Stripped Binary** | `12 MB` (`18 MB` unstripped) | `67 KB` | **`82 KB`** (`67 KB` PPE + `15 KB` SPE) | **`146×` smaller** |
| **Native PS3 Compile** | `~60 min` | `~1.4 s` | **`~2.0 s`** | **`~1,800×` faster** |

*\*Upstream `llama.cpp` compiled natively on the PS3 with `libggml`/`libggml-cpu` at `-O3 -mcpu=cell -mtune=cell` (PowerPC AltiVec quants enabled) and endian-swapped `SmolLM2-135M-Instruct-Q4_0-BE.gguf`. Default `n_threads=4` scored `0.23 tok/s` (`4,380 ms/tok`, `459×` slower); `n_threads=1` scored `1.03 tok/s`; `n_threads=2` (matching the PPE's 2 SMT threads) was `llama.cpp`'s best score at `1.10 tok/s`.*

### Per-Token Millisecond Breakdown (6× Cell SPE, `9.9 ms/tok` = `101.3 tok/s`)
- **30-Layer Q4 MatVec (`QKV`, `W_o`, `gate+up`, `W_down`):** `6.79 ms`
- **Tied LM Head (`49,152 × 576`) + In-SPE Argmax + Rep Penalty:** `1.45 ms`
- **6-SPE Online FlashAttention-2 (GQA `9/3`, `head_dim=64`):** `0.72 ms`
- **6-SPE 4-Wide SIMD SwiGLU (`spu_fast_expf`):** `0.17 ms`
- **Precomputed RoPE + RMSNorm (PPE):** `0.42 ms`
- **6-SPE Hardware Decrementer Balance (`79.8 MHz`):** `SPE0=110,864` · `SPE1=111,933` · `SPE2=112,204` · `SPE3=111,284` · `SPE4=111,781` · `SPE5=112,601` (`~1.5%` spread)

---

## Architecture Highlights

1. **Native Big-Endian `CELL-Q4_32` Weight Format (`tools/convert_cellq4.c`):**
   - Packs 4 output rows × 32 input columns into an **80-byte, 16-byte-DMA-aligned tile** (4 `fp32` scales + 64 bytes of packed 4-bit nibbles, `5.0` bits/weight).
   - Zero byte-swapping on big-endian `ppc64`; `mlock()` pins the entire `80.29 MiB` weight buffer in physical XDR DRAM so Linux never pages out a layer.
2. **Zero-Syscall MMIO Problem-State Mailboxes (`SPE_MAP_PS`):**
   - All 6 SPE contexts stay persistently spun up and are dispatched via direct memory-mapped `SPU_In_Mbox` / `SPU_Out_Mbox` register writes (`cbea_map.h`) — eliminating ~1,400 kernel futex/ioctl round-trips per token.
3. **Dual-Issue SPU Pipeline (`spu/cell_llm_spu.c` — `12.6 KiB` `.text`):**
   - **3-deep 16 KiB MFC DMA ring** (`TAG_W0..W2`) overlapping XDR DRAM fetches with compute.
   - **ODD-pipe `spu_shuffle` nibble unpack** paired with **EVEN-pipe `spu_convtf` + 8-accumulator software-pipelined `spu_madd`**.
   - **In-SPE `x_sum8`**, **in-SPE `lm_head` argmax**, and **1 KiB/SPE repetition-penalty bitmap (`1.18`)** so zero logits ever cross back to the PPE.
   - **Zero SPU software integer divisions** on the hot path (tile counts precomputed on PPE).
4. **Embedded Pure-C TUI HUD & HTTP/SSE Server (`ppe/cell_llm.c`, `ppe/cell_llm_web.h`):**
   - `--chat`: sticky `nvtop`-style ANSI terminal HUD showing live `SPE0`–`SPE5` ticks and `tok/s`.
   - `--serve 8080`: embedded pure-C Web Chat + OpenAI-compatible `POST /v1/chat/completions` SSE endpoint.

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
# Single prompt benchmark (6x Cell SPE)
./cell-llm --model weights/smollm2-135m-cellq4.cbin \
           --tok weights/smollm2.ctok \
           --spu spu/cell_llm_spu.elf \
           --prompt "Explain in two short sentences what a GPU is."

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
           --prompt "Explain in two short sentences what a GPU is."
```

---

## License

MIT — Venia LLC (`@veniallc`)
