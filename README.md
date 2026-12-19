<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/jaikooo-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/jaikooo-wordmark-light.svg">
    <img alt="jaikooo" src="assets/jaikooo-wordmark-light.svg" height="52">
  </picture>
</h1>

Run a 763B model on an AMD Strix Halo mini PC. Connect a second one with a single USB4 cable and DeepSeek-V4.1-Flash reaches **87.4 tokens per second** on our C23 refactoring benchmark.

`jaikooo` runs Qwen4-35B-A3B and Inkling 2 Mini. `jaikooo-braid` runs DeepSeek-V4.1-Flash across one or two machines. `jaikooo-nano` runs Mistral 5 Nano (NemoChonk-95B-A7B-Preview-MXFP4) in a standalone 111 KiB binary. Inference runs natively on Linux in C23 with hand-tuned `gfx1151` GPU kernels over AMD's HSA runtime. No Docker or PyTorch required.

Built by [Ninmu Labs](https://jaik.ooo) in London. MIT licensed.

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Embedding](#embedding-libjaikooo) · [Lab Notes](https://jaik.ooo/blog/) · [Website](https://jaik.ooo) · [Contact](mailto:sovereign.ai@jaik.ooo)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/braid-topology-dark.svg">
    <img src="assets/braid-topology-light.svg" width="960" alt="Two 128 GB AMD Strix Halo mini PCs connected by one 80 Gbps USB4 cable. Rank 0 serves the API and Rank 1 runs the worker.">
  </picture>
</p>

## Highlights

- **Compact Linux binaries:** `jaikooo` is 359 KiB (`libjaikooo.so` is 290.5 KiB), `jaikooo-braid` is 480 KiB, and `jaikooo-nano` is 111 KiB, linking dynamically against `libhsa-runtime64` and `libzstd`. Cold start takes 1.7 s.
- **Two-machine 763B MoE over one cable:** `jaikooo-braid` runs DeepSeek-V4.1-Flash-1214 directly from stock GGUFs at 37.0 tok/s on one Strix Halo, or 47.3–87.4 tok/s decode and 928.8–952.3 pp/s prefill across two machines over a single 80 Gbps USB4 cable on a stock Linux kernel, with 4-slot continuous batching.
- **Higher precision and efficiency on single-node models:** On Qwen4-35B-A3B, `jaikooo` preserves lossless Q8_0 dense weights, passes executable coding tests where lower-precision `UD-Q4_K_XL` fails, and returns the first warm token sooner at lower power than `gufo`. On Inkling 2 Mini, `jaikooo` uses 235 MiB of host RAM and completes our 10-turn agentic suite 1.38× faster.
- **4 GiB BIOS VRAM reservation:** A 4 GiB BIOS carve-out lets the GPU use up to 115.5 GiB of shared GTT memory on 128 GB machines, fitting up to 1M context (`--kv-q4`) in 23.66 GiB UMA with zero KV spill.
- **OpenAI API and native library:** Streaming `/v1/chat/completions`, native `tools` (including incremental streaming DeepSeek-V4.1 DSML tool calling in `jaikooo-braid`), strict `json_schema` decoding at 188.8 tok/s, GPU vision (`--mmproj`), multi-session continuous batching with CoW/rolling KV prefix caching, `/v1/sessions/reset`, `/metrics`, `--telemetry-log`, and C, Python (`ctypes`), and Rust bindings.

## Quick Start

### 1. Prerequisites and Build

Tested on AMD Strix Halo Linux machines (Ryzen AI Max+ 395 / Radeon 8060S, 64–128 GB unified RAM) with a 4 GiB or 32 GiB BIOS VRAM reservation. Your user should be in the `render` and `video` groups for `/dev/kfd` and `/dev/dri/renderD*` access.

On Arch Linux / Omarchy:

```bash
sudo pacman -S --needed gcc make python llvm-libs hsa-rocr zstd
```

Python and `llvm-libs` are used at build time to assemble `.hsaco` kernels, and Python is used by the optional `jaikooo-hub` model manager. Optional: `z3` for SMT proofs in `make verify`, and `libjpeg-turbo` for JPEG `--mmproj` vision.

```bash
git clone https://github.com/Ninmu-Labs/jaikooo.git
cd jaikooo

make all lib braid nano
make verify
make install PREFIX=$HOME/.local

jaikooo doctor
jaikooo probe
```

Pass `OMARCHY=0` to `make` on non-Omarchy Linux distributions.

### 2. Run Qwen4-35B-A3B or Inkling 2 Mini

```bash
# Search and pull models (HuggingFace + PirateFace)
jaikooo search qwen4
jaikooo pull ukisai/Swift-Qwen4-35B-A3B-GGUF --file Q4_K_XL --source auto
jaikooo use swift

# Start the OpenAI-compatible server on http://127.0.0.1:11434
jaikooo serve --draft ~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
              --ctx 131072 --sessions 4 --port 11434

# Or chat directly in your terminal
jaikooo chat
```

<details>
<summary>Offline lossless .jko optimization, 512K/1M context, vision, and Inkling 2 Mini commands</summary>

```bash
# Offline-compile Qwen4 GGUF into pre-swizzled lossless .jko (17.7 GiB)
jaikooo optimize ~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf \
                 ~/models/qwen4/Qwen4-35B-A3B-strix-halo-lossless.jko --lossless

# 512K Q8_0 KV or 1M Q4_0 KV context, and optional GPU vision:
#   --ctx 524288 --kv-q8
#   --ctx 1048576 --kv-q4
#   --mmproj /path/to/mmproj.gguf

# Inkling 2 Mini + native DSpark (auto-detected from the GGUF architecture)
jaikooo serve -m ~/models/inkling-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf \
              --draft ~/models/inkling-mini/dspark-Inkling-2-Mini-Q8_0.gguf \
              --ctx 65536 --sessions 4 --port 11434
```

</details>

### 3. Run DeepSeek-V4.1-Flash (763B MoE) with `jaikooo-braid`

`jaikooo-braid serve` exposes full OpenAI-compatible `/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, and `POST /v1/sessions/reset` with native DeepSeek-V4.1 DSML tool calling (incremental SSE `delta.tool_calls` streaming for multi-KB payloads), rolling lossless multi-turn KV prefix caching (`92.5–99.3%` hit rate, `0.6 ms` exact greedy retries), and optional JSONL `--telemetry-log`.

```bash
# Single Strix Halo (128 GB UMA, up to 37 tok/s; --ctx up to 65536)
jaikooo-braid serve ~/models/deepseek-v4.1-flash-1214 \
  --vram-gib 2 --uma-gib auto --ctx 65536 --port 11435 \
  --draft ~/models/deepseek-v4.1-flash-1214/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf \
  --telemetry-log /tmp/braid_telemetry.jsonl
```

<details>
<summary>Two-machine USB4 cluster commands (Rank 0 + Rank 1)</summary>

```bash
# Node 0 (Rank 0 — serves OpenAI API on :11434)
jaikooo-braid serve ~/models/deepseek-v4.1-flash-1214 \
  --vram-gib 2 --uma-gib max --ctx 16384 --sessions 4 --port 11434 \
  --draft ~/models/deepseek-v4.1-flash-1214/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf \
  --tp 2 --rank 0 --listen 0.0.0.0:19400 --tp-int8

# Node 1 (Rank 1 worker — connects over the USB4 link IP)
jaikooo-braid serve ~/models/deepseek-v4.1-flash-1214 \
  --vram-gib 2 --uma-gib max --ctx 16384 --sessions 4 \
  --tp 2 --rank 1 --peer <node0-usb4-ip>:19400 --tp-int8
```

</details>

### 4. Run Mistral 5 Nano (95B MoE) with `jaikooo-nano`

`jaikooo-nano` is a standalone **111 KiB** binary with 34 zero-spill `gfx1151` Wave32 kernels covering Mistral 5 Nano's 3-stream Wide Residual (mHC), 32 Gated Delta Product (`num_householder=3`) layers, 8 Sparse Lightning Indexer attention layers, 28 512-expert MXFP4 MoE layers, built-in 3-token MTP + PLU speculative decoding, and an OpenAI-compatible HTTP/SSE server.

```bash
# Run the full benchmark suite (--trunk i4-all for max speed, or --trunk q8 for lossless 8-bit trunk)
jaikooo-nano suite -m ~/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --mtp ~/models/mistral5-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --trunk i4-all --long

# Start the OpenAI-compatible HTTP/SSE server
jaikooo-nano serve -m ~/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --mtp ~/models/mistral5-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --trunk i4-all --port 11436 --ctx 32768
```

## Benchmarks

### Mistral 5 Nano (NemoChonk-95B-A7B-Preview-MXFP4)

Measured on a single AMD Strix Halo (`gfx1151`, 128 GB unified RAM, `temperature=0`, realistic diverged multi-user prompts for `S=4`/`S=8`):

| Mode | Binary Size | Raw S=1 (No Spec) | S=1 Prose / Code / Table / Edit (MTP+PLU) | Prefill `pp512` / `3.2k` / `30.6k` | Concurrent `S=4` / `S=8` | Efficiency (`tok/J`) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| **`jaikooo-nano` (`--trunk i4-all`)** | **110.7 KiB** | **44.72 tok/s** | **53.09** / **62.68** / **68.36** / **74.43 tok/s** | **888.6** / **907.1** / **708.6 pp/s** | **104.33** / **133.84 tok/s** | **0.57** (S=1) / **1.48** (S=8) |
| **`jaikooo-nano` (`--trunk q8`, lossless)** | **110.7 KiB** | 30.94 tok/s | 41.56 / 48.30 / 59.78 / 65.90 tok/s | 670.7 / 672.7 / 556.7 pp/s | 86.39 / 125.07 tok/s | 0.41 (S=1) / 1.13 (S=8) |

Lossless `--trunk q8` matches `llama.cpp` Top-5 oracle logits and passes exact 64-token greedy hash equivalence (`spec_off == spec_on`).

### DeepSeek-V4.1-Flash-1214 (763B MoE)

On two 128 GB AMD Strix Halo machines connected by one 80 Gbps USB4 cable, `jaikooo-braid` runs stock GGUFs with DSpark K=6 and INT8 wire transport across five practical engineering and financial tasks, passing **24/24 checks** in **123.2 s** with **928.8–952.3 pp/s** long-context prefill (14.3K prompt in 14.98 s, 100% needle recall) and **4-slot continuous batching** at 30.7–40.7 tok/s per slot.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/deepseek-workloads-dark.svg">
    <img src="assets/deepseek-workloads-light.svg" width="960" alt="DeepSeek-V4.1-Flash decode throughput across five workloads on two Strix Halo machines: 87.4, 60.4, 60.3, 53.6, and 47.3 tokens per second.">
  </picture>
</p>

On a single 128 GB Strix Halo (~$3,000), `jaikooo-braid` reaches **37.0 tok/s** decode and 326–442 pp/s prefill.

<details>
<summary>Current cross-hardware landscape (December 2026 published figures)</summary>

External setups vary in quantization format, draft models, prompt length, and harness methodology; figures below reflect publicly reported decode ranges as of December 2026 alongside our measured Strix Halo runs.

| System / Engine | Hardware & Setup | Est. Hardware | Decode | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **`jaikooo-braid` (2× Strix Halo)** | 2× 128 GB, 1× USB4, stock GGUF + `--tp-int8` | ~$6,000 | **47.3–87.4 tok/s** | 928.8–952.3 pp/s prefill, 24/24, 4-slot cbatch |
| Custom Strix Halo (EXL3 / 2× USB4) | 2× 128 GB, custom driver, 2× USB4, EXL3 | ~$6,000 | 78.0–82.5 tok/s | Custom weight format and dual cables |
| 2× NVIDIA DGX Spark | 2× GB10 connected cluster | ~$13,900 | ~64.5 tok/s | Dedicated appliance |
| **`jaikooo-braid` (1× Strix Halo)** | 1× 128 GB, stock GGUF + DSpark K=6 | ~$3,000 | **37.0 tok/s** | 326–442 pp/s prefill |
| Mac Studio M3 / M4 Ultra | 192–512 GB unified memory | ~$5,500–$9,500 | 29–37 tok/s | Single desktop machine |
| Other 1× Strix Halo engines (`libosmos` / `Gufo` / `Maya`) | 1× 128 GB | ~$3,000 | 23.3–33.6 tok/s | Single-node runners |
| RTX 5090 / 4090 + CPU RAM offload | 24–32 GB VRAM + system DDR5 | ~$3,500–$5,000 | 18–24 tok/s | Expert offload over PCIe |
| `llama.cpp` / `Strata` | 1× 128 GB | ~$3,000 | 4.5–14.0 tok/s | General-purpose / NVMe baseline |

</details>

### Qwen4-35B-A3B and Inkling 2 Mini (Same-Machine vs. `gufo`)

Both engines were measured on the same idle AMD Strix Halo machine (Ryzen AI Max+ 395 / Radeon 8060S, 4 GiB BIOS VRAM + 115.5 GiB GTT, `--ctx 32768 --sessions 4`, `--think off`, `temperature=0.0`). On Qwen4, `jaikooo` runs lossless Q8_0 dense weights (17.7 GiB `.jko`, ~40% smaller on disk than 31.5 GB) and passes `code_lru_cache` at 164.9 tok/s where `gufo`'s `UD-Q4_K_XL` fails at 147.0 tok/s, while `gufo` retains a small edge on 10-turn average decode (135.1 vs. 130.7 tok/s). On Inkling 2 Mini, `jaikooo` runs native DSpark + prompt-lookup against `gufo`'s non-speculative runner (`gufo` keeps lower 4-session p99 inter-token latency at 50.1 vs. 114.3 ms).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/same-host-dark.svg">
    <img src="assets/same-host-light.svg" width="960" alt="Same-machine comparison of jaikooo v2.11.0 versus gufo on Qwen4-35B-A3B and Inkling 2 Mini.">
  </picture>
</p>

<details>
<summary>Full Qwen4-35B-A3B and Inkling 2 Mini measurement tables &amp; methodology</summary>

Test host: Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), 4 GiB BIOS VRAM + 115.5 GiB unified GTT, `amdgpu.cwsr_enable=0 iommu=pt`, `ulimit -l unlimited`, `performance` mode.

#### Inkling 2 Mini

| Metric | `jaikooo v2.11.0` | `gufo` (same host) |
| :--- | ---: | ---: |
| Agentic quality score | 12/12 PASS | 12/12 PASS |
| 10-turn agent wall | **21.66 s** | 29.94 s |
| Avg agent decode | **53.5 tok/s** | 44.7 tok/s |
| Warm multi-turn TTFT | **127.6 ms** | 301.3 ms |
| Cold 27K recall TTFT | **10.18 s** | 12.99 s |
| Cold 27K recall decode | **50.5 tok/s** | 38.4 tok/s |
| 4-session shared agents | **66.1 tok/s** | 58.0 tok/s |
| Multi-agent DP=2 scaling (`S=8` → `S=16`) | **108.6 → 235.6 tok/s** | — |
| Host RAM / Power efficiency | **235 MiB / 0.50 tok/s/W** | 0.41 tok/s/W |

#### Qwen4-35B-A3B

| Metric | `jaikooo v2.11.0` | `gufo` (same host) |
| :--- | ---: | ---: |
| Executable / runtime stack | **359 KiB** (links `hsa-rocr`, `zstd`) | ~4.5 GiB Docker + Nix/ROCm |
| Cold server startup | **1.7 s** | 39.6 s |
| Model disk footprint | **17.7 GiB** (`.jko`) | 31.5 GB |
| `code_lru_cache` executable tests | **164.9 tok/s PASS** | 147.0 tok/s FAIL |
| Warm multi-turn TTFT | **102.5 ms** | 116.5 ms |
| Short-context decode (`<500t`) | **129.7 tok/s** | 128.6 tok/s |
| 10-turn avg / peak decode | 130.7 / **238 tok/s** (15.84 s) | **135.1 tok/s** (15.16 s) |
| Strict `json_schema` tool calling | **188.8 tok/s** | — |
| Cold 4K / 8K prefill | 3,165 / 3,079 pp/s | **3,188 / 3,198 pp/s** |
| 4-session shared agents (`maxTTFT` / `p99 ITL`) | 116.9 tok/s (**1.69 s / 67.8 ms**) | **117.2 tok/s** (1.91 s / 90.1 ms) |
| Multi-agent DP=2 scaling (`S=8` → `S=16`) | **243.0 → 488.7 tok/s** | — |
| Power efficiency | **1.20–1.22 tok/s/W** (105–108 W) | 1.04–1.09 tok/s/W (125–130 W) |
| Max context in UMA | **1M** (`--kv-q4`, 23.66 GiB) | 262K–1M |

</details>

More write-ups and methodology notes are published at [jaik.ooo/blog](https://jaik.ooo/blog/).

## Embedding (`libjaikooo`)

Use the OpenAI-compatible HTTP endpoint at `http://127.0.0.1:11434/v1`, or link the engine directly into your application:

- **C / C++:** [`include/jaikooo.h`](include/jaikooo.h) (`libjaikooo.so` 290.5 KiB, `libjaikooo.a`, and `jaikooo.pc`)
- **Python:** Zero-dependency `ctypes` bindings in [`bindings/python/`](bindings/python/)
- **Rust:** Safe crate in [`bindings/rust/`](bindings/rust/)

## Optional Omarchy Linux Integration

The optional Omarchy integration adds a native Qt Quick chat app (`jaikooo-chat`), a 4-check CLI sanity harness (`jaikooo-sanity`), a Quickshell top-bar widget, a `systemd --user` service supporting both `jaikooo` and `jaikooo-braid`, and a Hyprland Lua shortcut — adding 0 bytes to `jaikooo`.

```bash
# Build and verify the native Omarchy chat app, plugin, and sanity harness
make omarchy verify-omarchy

# Install systemd --user service, desktop launcher, chat app, and Quickshell bar widget
./packaging/omarchy/jaikooo-setup

# Run the 4-check CLI sanity harness (health/models, arithmetic, code, JSON)
jaikooo-sanity

# Preview or apply optional Strix Halo memlock / boot kernel tuning
./packaging/omarchy/jaikooo-tune-strix-halo
sudo ./packaging/omarchy/jaikooo-tune-strix-halo --memlock --boot
```

<p>
  <img src="packaging/omarchy/chat/sanity.png" width="600" alt="Native Omarchy Qt Quick chat window showing Jaikooo sanity check results with TTFT and tokens per second.">
</p>

Full integration details live in [`packaging/omarchy/README.md`](packaging/omarchy/README.md), and split Arch/Omarchy packages (`jaikooo` and `jaikooo-omarchy`) are provided in [`packaging/omarchy/PKGBUILD`](packaging/omarchy/PKGBUILD).

## Hardware and Verification

| Subsystem | Strix Halo Hardware | Role in `jaikooo` |
| :--- | :--- | :--- |
| **GPU (`gfx1151`)** | RDNA 3.5, 40 CUs, Wave32, `v_dot4`, `v_wmma` | 352 zero-spill AMDGCN kernels (INT8/FP16 WMMA, FlashAttention-2, Flash-MLA, GDN/GDP, MXFP4 MoE, GPU drafters) |
| **CPU (`znver5`)** | Zen 5, 16C/32T, 64 MB L3, AVX-512 | `< 5 µs` KFD AQL doorbell dispatch, async 16-thread AVX-512 PLE gather, BPE tokenizer, CoW Radix KV manager |
| **Memory (UMA)** | 128 GB 256-bit LPDDR5X-8000 (217.4 GB/s measured) | 4 GiB BIOS VRAM reservation + up to 115.5 GiB shared GTT; auto-`mlock` pinned weights and paged KV pools |
| **NPU (`amdxdna`)** | XDNA 2, 50 TOPS (`/dev/accel/accel0`) | Audited by `jaikooo doctor`; planned for low-power background drafting and embeddings |

Run `make verify` to execute the verification suite (CI runs the non-GPU subset automatically):

<details>
<summary>Verification suite breakdown</summary>

- **ISA & barrier audit:** Checks all 352 compiled `gfx1151` kernels for zero scratch spills (`private_segment_fixed_size == 0`) and audits HSA shared-scratch barriers.
- **Exhaustive state-machine model checkers:** 3 BFS checkers covering 41,122 states across the speculative 9-slot ring, paged KV manager, and continuous-batching CoW reference counts.
- **Z3 SMT proofs:** 25 universal theorem groups covering swizzle/dequant bijections, causal bounds, LDS tiling race-freedom, and KV conservation (runs when `z3` is installed).
- **Sanitizers & fuzzing:** 380+ hostile inputs (including JPEG, PNG, and JSON-Schema PDA) tested under ASan/UBSan/LSan.
- **Live GPU differential oracles & agentic regression tests:** 20 core + 91 braid FP64 silicon oracles, live OpenAI & DSML tool-calling regression suites (`tests/openai_chat.py`, `tests/braid_openai_tools.py`), a 3-hour `jaikooo` continuous soak (6,462/6,462 requests passed, 0 crashes, 0 B heap leak), and an 85+ minute `jaikooo-braid` long-horizon agent soak (276 requests up to 39.8K context, 92.5–99.3% KV cache hit, 314 tool calls with 0 malformed/empty args, 0 GPU errors, 0 B leak).

</details>

## Roadmap

- **DP=2 prefix-aware multi-node serving** for Qwen4-35B-A3B and Inkling 2 Mini across two Strix Halo machines while keeping `jaikooo` under 400 KiB.
- **3–4+ node `jaikooo-braid` scaling** beyond 2-node tensor parallelism over standard high-speed interconnects.
- **XDNA 2 NPU offload** for low-power background drafting, embeddings, and reranking on `/dev/accel/accel0`.

## License

MIT License — Copyright (c) 2026 [Ninmu Labs](https://jaik.ooo) (London, UK). See [LICENSE](LICENSE).
