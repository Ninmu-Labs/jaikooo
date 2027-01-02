<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/jaikooo-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/jaikooo-wordmark-light.svg">
    <img alt="jaikooo" src="assets/jaikooo-wordmark-light.svg" height="52">
  </picture>
</h1>

Run Meta Muse Glimmer 1.5 (30B dense) on a ~$3,000 AMD Strix Halo mini PC at **174.5 tok/s** across six workloads. Connect a second PC with one USB4 cable and the mean rises to **220.6 tok/s**, including **245.8 tok/s** on a code edit and **770.8 tok/s** peak speculative decode on a repository edit. The pair uses **8.63 GiB of shared GPU memory per PC** at 36,864 tokens, including the DFlash-2 drafter.

Four native Linux engines use C23 and hand-tuned `gfx1151` GPU kernels through AMD’s HSA runtime. No Docker or PyTorch required.

| Engine | Models | Strix Halo PCs | Binary |
| :--- | :--- | :---: | ---: |
| `jaikooo-glimmer` | Meta Muse Glimmer 1.5 + DFlash-2 | 1–2 | 163 KiB |
| `jaikooo-nano` | Mistral 5 Nano (95B-A7B) | 1–2 | 179 KiB |
| `jaikooo-braid` | DeepSeek-V4.1-Flash (763B MoE) | 1–2 | 495 KiB |
| `jaikooo` | Qwen4-35B-A3B and Inkling 2 Mini | 1 | 371 KiB |

Built by [Ninmu Labs](https://jaik.ooo) in London. MIT licensed.

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Embedding](#embedding-libjaikooo) · [Lab Notes](https://jaik.ooo/blog/) · [Website](https://jaik.ooo) · [Contact](mailto:sovereign.ai@jaik.ooo)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/braid-topology-dark.svg">
    <img src="assets/braid-topology-light.svg" width="960" alt="Two 128 GB AMD Strix Halo mini PCs connected by one 80 Gbps USB4 cable. Rank 0 serves the API and Rank 1 runs the worker.">
  </picture>
</p>

## Highlights

- **Muse Glimmer 1.5** runs a dense 30B target and a five-layer drafter in 163 KiB of engine code. The 27 core LLVM IR kernels and five DFlash-2 kernels compile with zero scratch spills. GQA-16 WMMA FlashAttention-2 cuts single-PC 32K prefill from 134.0 s to 53.8 s. The OpenAI-compatible server translates native ATEM tool calls, pools up to four concurrent KV sessions (`--sessions 1..4`), and uses rolling host-RAM SWA checkpoints for bit-exact multi-turn prefix reuse.
- **Compact Linux binaries** link against `libhsa-runtime64` and `libzstd`. Model files are separate. The core `jaikooo` server cold-starts in 1.7 s and its shared library `libjaikooo.so` is 298.5 KiB.
- **Two-machine 763B MoE over one cable:** `jaikooo-braid` runs DeepSeek-V4.1-Flash-1214 directly from stock GGUFs at 37.0 tok/s on one Strix Halo, or 47.3–87.4 tok/s decode and 928.8–952.3 pp/s prefill across two machines over a single 80 Gbps USB4 cable on a stock Linux kernel, with 4-slot continuous batching.
- **Two-machine 95B Mistral 5 Nano (`jaikooo-nano`, `v2.14.0`):** Runs unmodified stock `MXFP4` + lossless `Q8_0` weights in a 171 KiB binary across 1× (`124.5–149.7 tok/s`) or 2× Strix Halos over one 80 Gbps USB4 cable (`187.6 tok/s` repo edits, `182.6 tok/s` at 30.6K context, `225.5 tok/s` `S=8`, `955–1,076 pp/s` prefill, `~31 GiB` GTT/node) with **93.0% (40/42)** on 64K autonomous multi-file coding and bit-identical 1-node/2-node greedy parity (`451730eb569fd246`).
- **Higher precision and efficiency on single-node models:** On Qwen4-35B-A3B, `jaikooo` preserves lossless Q8_0 dense weights, passes executable coding tests where lower-precision `UD-Q4_K_XL` fails, and returns the first warm token sooner at lower power than `gufo`. On Inkling 2 Mini, `jaikooo` uses 235 MiB of host RAM and completes our 10-turn agentic suite 1.38× faster.
- **4 GiB BIOS VRAM reservation:** A 4 GiB BIOS carve-out lets the GPU use up to 115.5 GiB of shared GTT memory on 128 GB machines, fitting up to 1M context (`--kv-q4`) in 23.66 GiB UMA with zero KV spill.
- **OpenAI API and native library:** Streaming `/v1/chat/completions`, native `tools` (including incremental streaming DeepSeek-V4.1 DSML tool calling in `jaikooo-braid`), strict `json_schema` decoding at 188.8 tok/s, GPU vision (`--mmproj`), multi-session continuous batching with CoW/rolling KV prefix caching, `/v1/sessions/reset`, `/metrics`, `--telemetry-log`, and C, Python (`ctypes`), and Rust bindings.
- **Hardened local serving (`v2.17.0`):** Optional constant-time bearer authentication (`--auth-token-file`, `0600`/`0400` secret file, wildcard CORS omitted when auth is active), stateless mode (`--stateless` or per-request `"cache_prompt": false`) to disable cross-request KV prefix reuse, plain-text chat tokenization immune to control-token smuggling, per-request `json_schema` isolation, and immediate server-side cancellation when HTTP clients disconnect.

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

make all lib braid nano glimmer
make verify
make install PREFIX="$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"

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

`jaikooo-nano` is a standalone **171 KiB** binary with 38 zero-spill `gfx1151` Wave32 kernels covering Mistral 5 Nano's 3-stream Wide Residual (mHC), 32 Gated Delta Product (`num_householder=3`) layers with zero-snapshot ping-pong replay, 8 Sparse Lightning Indexer attention layers with zero-CPU-sync GPU radix Top-2048 selection, 28 512-expert MXFP4 MoE layers (128-bit fused `up -> softcap_relu_sqr -> Q8_32`), 32K active-session MTP + O(1) hash suffix/substitution speculative decoding, **2-node 80 Gbps USB4 `TP=2` with double-overlapped MoE AllReduce (`~31 GiB` GTT/node)**, and a production OpenAI-compatible HTTP/SSE server with rolling host-RAM prefix checkpoint caching and raw token-ID `[THINK]`/`[TOOL_CALLS]`/`[ARGS]` streaming.

Defaults to **100% lossless `--trunk q8`** (proven **90.0%–93.0% vs 69.5%** on 64K autonomous multi-file coding benchmarks); pass `--trunk i4-all` for opt-in turbo mode.

```bash
# Single Strix Halo: full benchmark suite (defaults to lossless --trunk q8)
jaikooo-nano suite -m ~/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --mtp ~/models/mistral5-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --long

# Single Strix Halo: OpenAI-compatible HTTP/SSE server (64K context + rolling prefix cache)
jaikooo-nano serve -m ~/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --mtp ~/models/mistral5-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --port 11436 --ctx 65536
```

<details>
<summary>Two-machine USB4 TP=2 cluster commands for jaikooo-nano (Rank 0 + Rank 1)</summary>

```bash
# Node 1 (Rank 1 worker — connects over the 80 Gbps USB4 link IP, ~30 GiB GTT)
# --tp-wire bf16 keeps bit-identical 64-tok parity with single-node q8 while boosting prefill +19%
# (also supports --tp-wire fp32 for full FP32 wire or --tp-wire q8 for 1,076 pp/s peak prefill)
jaikooo-nano worker -m ~/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --trunk q8 --ctx 65536 --tp 2 --rank 1 --peer <node0-usb4-ip>:19410 --tp-wire bf16

# Node 0 (Rank 0 — serves OpenAI API on :11436 with MTP draft head, ~32 GiB GTT)
jaikooo-nano serve -m ~/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --mtp ~/models/mistral5-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --trunk q8 --ctx 65536 --port 11436 --tp 2 --rank 0 --peer 0.0.0.0:19410 --tp-wire bf16
```

</details>

### 5. Run Meta Muse Glimmer 1.5 (30B dense) with `jaikooo-glimmer`

For Glimmer alone, run `make glimmer` and use `./build/jaikooo-glimmer` directly. The examples below use the installed binary. Set these paths to your Q4_K G256 model and matching DFlash-2 GGUF on each PC.

```bash
MODEL=~/models/glimmer/target.gguf
DRAFT=~/models/glimmer/dflash-2.gguf

# One PC · raw batches, greedy parity, six workloads and 16K/32K prompts
jaikooo-glimmer suite -m "$MODEL" --draft "$DRAFT" --long

# One PC · OpenAI-compatible HTTP/SSE with native ATEM tool calling
jaikooo-glimmer serve -m "$MODEL" --draft "$DRAFT" --ctx 65536 --port 11438
```

From another terminal, try the local API. Clients can pass standard OpenAI `tools` and receive `tool_calls` as JSON.

```bash
curl http://127.0.0.1:11438/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"Explain a ring buffer."}],"stream":true}'
```

For **two PCs over one USB4 cable**, stop the single-PC server and configure IP networking over USB4. Set `USB4_IP` on both PCs to the first PC’s USB4 IPv4 address. Start rank 0 first. Both ranks need the same model and drafter.

```bash
# First PC · listens for the worker and serves the local API
jaikooo-glimmer serve -m "$MODEL" --draft "$DRAFT" --ctx 36864 --port 11438 \
  --tp 2 --rank 0 --peer "${USB4_IP:?}:19420" --tp-wire q8

# Second PC · worker
jaikooo-glimmer worker -m "$MODEL" --draft "$DRAFT" --ctx 36864 \
  --tp 2 --rank 1 --peer "${USB4_IP:?}:19420" --tp-wire q8
```

To benchmark the pair, replace `serve` with `suite` and `--ctx 36864 --port 11438` with `--long` on rank 0. Start the same worker on rank 1. Use the same wire format on both PCs.

### 6. Security & Stateless Serving (`v2.17.0`)

All four HTTP servers (`jaikooo`, `jaikooo-braid`, `jaikooo-nano`, `jaikooo-glimmer`) support hardened local and multi-user deployments out of the box:

- **Bearer authentication (`--auth-token-file <path>`):** Reads a shared secret from a regular file with `0600` or `0400` permissions, compares tokens in constant time, rejects duplicate `Authorization` headers, exempts only exact `GET /health`, and automatically omits `Access-Control-Allow-Origin: *` when enabled.
- **Stateless / zero-prefix-reuse mode (`--stateless` or `"cache_prompt": false`):** Supported on `jaikooo`, `jaikooo-nano`, and `jaikooo-glimmer`. Ensures prompts and KV caches are never carried over between requests on shared deployments.
- **Control-token smuggling immunity & disconnect cancellation:** User, system, and tool payloads are tokenized strictly as plain text so injected special tokens (`<|eot|>`, `<|im_end|>`, `[TOOL_CALLS]`, etc.) cannot hijack chat roles; client socket EOF cancels in-flight generation immediately.

```bash
# Create a 0600 bearer secret and run stateless + authenticated
umask 077 && openssl rand -hex 32 > ~/.config/jaikooo/api.token
jaikooo-glimmer serve -m "$MODEL" --draft "$DRAFT" \
  --auth-token-file ~/.config/jaikooo/api.token --stateless --port 11438
```

## Benchmarks

### Meta Muse Glimmer 1.5 (30B dense + DFlash-2)

Each workload requests 128 tokens at temperature zero. The mean gives each workload equal weight. The repository edit copies much of the supplied C module, so prompt lookup can propose long runs of unchanged text.

| Decode (tok/s) | 1 PC | 2 PCs · USB4 Q8 |
| :--- | ---: | ---: |
| Prose | 33.2 | 43.9 |
| Code | 61.9 | 88.0 |
| JSON table | 72.7 | 98.4 |
| Code edit | 188.7 | 245.8 |
| Repository edit | 635.3 | 770.8 |
| Chat code | 55.5 | 76.8 |
| **Six-workload mean** | **174.5** | **220.6** |

| Setup | GTT per PC at `--ctx 36864` | 16K prefill / decode | 32K prefill / decode |
| :--- | ---: | ---: | ---: |
| 1 PC | 17.25 GiB | 671.6 pp/s / 298.9 tok/s | 608.8 pp/s / 271.3 tok/s |
| 2 PCs · Q8 | 8.63 GiB | 782.3 pp/s / 393.2 tok/s | 700.3 pp/s / 344.8 tok/s |

- **Memory** on one PC was 16.25 GiB at 8,192 tokens and 17.25 GiB at both 36,864 and 65,536. Two PCs split the target and drafter. `--tp-wire q8` sends GPU-packed Q8_32 for the target and BF16 for DFlash-2.
- **Greedy parity** compares speculation off and on for a separate 64-token prose sample. The hashes matched within each tested setup, `4c4b2d45970f630d` on one PC and `6dce5786fe998494` on two with `--tp-wire bf16`. BF16 averaged **184.1 tok/s**, with 345.3 tok/s at 16K and 310.5 tok/s at 32K.
- **Raw throughput** at `B=64` was 677.9 tok/s on one PC and 800.7 tok/s on two with Q8 (79.93 ms per step, including 15.85 ms of communication). This counts positions processed before speculative acceptance.
- **64K Pi coding soak** on one PC passed **42/42 (100%)** across all three long-horizon repos: `14/14` on `taskdag`, `18/18` on `ledgerkv`, and `10/10` on `authproxy` (up from `6/10` after adding rolling host-RAM SWA checkpoints to eliminate ring-2048 rollback corruption on stripped-reasoning multi-turn prompts). It returned the exact needle at 62,705 prompt tokens and again on the follow-up, with a 99.97% cache hit and 138.8 ms to first token. No malformed ATEM calls or GPU errors were observed.

[Read the engineering notes and full measurements](https://jaik.ooo/blog/muse-glimmer-15-two-mini-pcs/).

### Mistral 5 Nano (NemoChonk-95B-A7B-Preview-MXFP4)

Measured on one and two 128 GB AMD Strix Halo machines (`gfx1151`, 1× 80 Gbps USB4 cable for `TP=2`, `temperature=0`, realistic diverged multi-user prompts for `S=4`/`S=8`):

| Mode | Hardware / GTT | Raw S=1 (No Spec) | S=1 Prose / Code / Table / Edit / Repo-Edit (MTP+PLU) | 30.6K Context (`GPU Top-2K`) | Concurrent `S=4` / `S=8` | 64K Long-Horizon Coding (Pi 3-Repo Mean) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| **`jaikooo-nano` 2× USB4 (`--trunk q8`, `--tp-wire bf16`)** | **2× Strix Halo** (`32.1 / 30.2 GiB`) | **48.4 tok/s** (`B=1: 51.9`) | **66.5** / **81.5** / **104.2** / **152.1** / **187.6 tok/s** | **182.6 tok/s** (`816 pp/s`, `B=1024: 955`) | **142.2** / **225.5 tok/s** | Bit-exact `451730eb569fd246` with `fp32` |
| **`jaikooo-nano` 2× USB4 (`--trunk q8`, `--tp-wire q8`)** | **2× Strix Halo** (`32.1 / 30.2 GiB`) | **48.7 tok/s** (`B=1: 52.6`) | **67.9** / **80.4** / **104.4** / **166.5** / **190.1 tok/s** | **184.9 tok/s** (`865 pp/s`, `B=1024: 1,076`) | **136.0** / **218.3 tok/s** | `spec_off == spec_on` PASS |
| **`jaikooo-nano` 2× USB4 (`--trunk q8`, `--tp-wire fp32` default)** | **2× Strix Halo** (`32.1 / 30.2 GiB`) | **46.7 tok/s** (`B=1: 51.2`) | **64.6** / **76.6** / **99.6** / **154.3** / **176.3 tok/s** | **170.9 tok/s** (`692 pp/s`, `B=1024: 800`) | **135.5** / **207.1 tok/s** | **93.0%** (`40/42`, `100.1 tok/s` on `ledgerkv`) |
| **`jaikooo-nano` 2× USB4 (`--trunk i4-all`, opt-in turbo)** | **2× Strix Halo** (`30.7 / 28.8 GiB`) | **62.7 tok/s** (`B=1: 67.5`) | **76.6** / **108.9** / **113.9** / **153.2** / **189.8 tok/s** | **180.7 tok/s** (`791 pp/s`, `B=1024: 967`) | **170.8** / **233.7 tok/s** | *(opt-in turbo)* |
| **`jaikooo-nano` 1× (`--trunk q8`, default lossless)** | 1× Strix Halo (`56.5 GiB`) | 31.6 tok/s | 45.5 / 51.3 / 70.1 / **109.0** / **124.5 tok/s** | **131.8 tok/s** (`531 pp/s`) | 93.4 / **149.7 tok/s** | **90.0%** (`39/42`, `19` tool errs) |
| **`jaikooo-nano` 1× (`--trunk i4-all`, opt-in turbo)** | 1× Strix Halo (`52.6 GiB`) | 47.2 tok/s | 55.6 / 67.7 / 81.8 / 108.2 / 137.6 tok/s | 135.9 tok/s (`813 pp/s`) | 116.3 / 149.2 tok/s | 69.5% (`29/42`, `55` tool errs) |

- **Bit-identical 1-node / 2-node lossless parity**: 2-node lossless `--trunk q8 --tp 2` produces the **exact same 64-token greedy hash (`451730eb569fd246`)** as single-node lossless `--trunk q8` on both `--tp-wire fp32` and `--tp-wire bf16`, passes exact `spec_off == spec_on` parity across short context and the `pos=2048` sparse-indexer boundary, and reaches **`236.0 tok/s`** uninterrupted `B=8` (`33.90 ms`) on `bf16` wire (`241.5 tok/s` / `33.12 ms` on `q8` wire).
- **USB4 wire A/B on lossless `--trunk q8`**: Switching `--tp-wire` from `fp32` to **`bf16`** keeps the exact `451730eb569fd246` greedy hash while boosting held-out repo edits to **`187.6 tok/s`**, `30.6K` context to **`182.6 tok/s`** (`816 pp/s`), `B=1024` prefill to **`955 pp/s`** (`+19%`), and `S=8` to **`225.5 tok/s`** (`2.15 tok/J`); `--tp-wire q8` pushes `B=1024` prefill to **`1,076 pp/s`** (`+34%`) and repo edits to **`190.1 tok/s`**.
- **64K Long-Horizon Coding Verification (`--ctx 65536`)**:
  - **2-Node Lossless `q8` (`v2.14.0`)**: **100.0% (`18/18`)** on `ledgerkv` (**`100.11 tok/s`** avg real-world decode up to `49.2K` ctx, `99.4%` prefix-cache hit rate), **100.0% (`14/14`)** on `taskdag` (`189.1s`, `78.15 tok/s`), **78.9% (`8/10`)** on `authproxy` (`177.4s`, `78.21 tok/s`), **100.0% F1** on `review:strata` (`10.79s`), and **12/12 PASS** on `bench_agentic.py` (`30.70s` 10-turn wall, `79.9 tok/s` avg decode, `134.9 ms` warm TTFT, `43.2 ms` p99 ITL) — **93.0% (`40/42`) mean**, zero malformed tool calls, zero degradation.
  - **1-Node Lossless `q8` (`v2.13.0`)**: **100.0% (`18/18`)** on `ledgerkv` (`421s`, `76.7 tok/s`), **100.0% (`14/14`)** on `taskdag`, **70.0% (`7/10`)** on `authproxy`, **100.0% F1** on `review:strata`, and **12/12 PASS** on `bench_agentic.py` (`122.0 tok/s` on `T2_fix_alpha`). Because 4-bit trunk quantization (`i4-all`) dropped `ledgerkv` to 48.6% and nearly tripled tool-call errors (`55` vs `19`), `jaikooo-nano` defaults to lossless `--trunk q8` while keeping `--trunk i4-all` opt-in.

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

- **C / C++:** [`include/jaikooo.h`](include/jaikooo.h) (`libjaikooo.so` 298.5 KiB, `libjaikooo.a`, and `jaikooo.pc`)
- **Python:** Zero-dependency `ctypes` bindings in [`bindings/python/`](bindings/python/)
- **Rust:** Safe crate in [`bindings/rust/`](bindings/rust/)

## Optional Omarchy Linux Integration

The optional Omarchy integration adds a native Qt Quick chat app (`jaikooo-chat`), a 4-check CLI sanity harness (`jaikooo-sanity`), a Quickshell top-bar widget, a `systemd --user` service supporting `jaikooo`, `jaikooo-braid`, and `jaikooo-glimmer`, and a Hyprland Lua shortcut — adding 0 bytes to `jaikooo`.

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
| **GPU (`gfx1151`)** | RDNA 3.5, 40 CUs, Wave32, `v_dot4`, `v_wmma` | 391 zero-spill AMDGCN kernels (INT8/FP16 WMMA, FlashAttention-2, Flash-MLA, GDN/GDP, MXFP4 MoE, GPU drafters) |
| **CPU (`znver5`)** | Zen 5, 16C/32T, 64 MB L3, AVX-512 | `< 5 µs` KFD AQL doorbell dispatch, async 16-thread AVX-512 PLE gather, BPE tokenizer, CoW Radix KV manager |
| **Memory (UMA)** | 128 GB 256-bit LPDDR5X-8000 (217.4 GB/s measured) | 4 GiB BIOS VRAM reservation + up to 115.5 GiB shared GTT; auto-`mlock` pinned weights and paged KV pools |
| **NPU (`amdxdna`)** | XDNA 2, 50 TOPS (`/dev/accel/accel0`) | Audited by `jaikooo doctor`; planned for low-power background drafting and embeddings |

Run `make verify` to execute the verification suite (CI runs the non-GPU subset automatically):

<details>
<summary>Verification suite breakdown</summary>

- **ISA & barrier audit:** Checks all 391 compiled `gfx1151` kernels for zero scratch spills (`private_segment_fixed_size == 0`) and audits HSA shared-scratch barriers.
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
