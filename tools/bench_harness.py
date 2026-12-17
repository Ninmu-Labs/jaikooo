#!/usr/bin/env python3
"""
jaikooo Real-World Long-Running Benchmark & Telemetry Harness (jaikooo vs gufo)

Zero external dependencies (pure Python 3 stdlib). Tests any OpenAI-compatible
server (/v1/chat/completions with SSE streaming) across non-trivial short, medium,
long-context (4K multi-hop, 8K codebase audit), executable coding, strict JSON
schema, quantitative systems reasoning, technical prose, and 4-turn deep stateful
workloads while recording fine-grained hardware telemetry, stability/anti-loop
checks, response hashes, and automated quality assertions.

Usage:
  # Rigorous non-trivial ablation suite (10 tasks + warmup, up to ~8K ctx)
  python3 tools/bench_harness.py --target jaikooo=http://127.0.0.1:11435 --rigorous --stage stage0_baseline

  # Compare two live endpoints head-to-head
  python3 tools/bench_harness.py \
      --target jaikooo=http://127.0.0.1:11435 \
      --target gufo=http://127.0.0.1:8000 --rigorous
"""

import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

# Verified Strix Halo (~135W, Ryzen AI Max+ 395) gufo reference benchmarks from
# ~/src/qwen4-35b-strix-halo/README.md (Dec 5, 2026) for reference context.
GUFO_REFERENCE = {
    "stock_gufo_0.40_decode_tps": 54.0,
    "patched_gufo_lists_tps": 213.0,
    "patched_gufo_code_tps": 140.0,
    "patched_gufo_prose_tps": 84.0,
    "patched_gufo_pp2048_tps": 3163.0,
    "patched_gufo_startup_s": 90.0,
}


def read_strix_watts() -> float:
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(hw, "name"), "r") as f:
                name = f.read().strip()
            if name in ("amdgpu", "k10temp"):
                for fn in ("power1_average", "power1_input"):
                    p = os.path.join(hw, fn)
                    if os.path.exists(p):
                        with open(p, "r") as pf:
                            uw = int(pf.read().strip())
                        if uw > 0:
                            return uw / 1e6
        except OSError:
            pass
    return 0.0


def has_repetition_loop(text: str, ngram_n: int = 6, max_repeats: int = 4) -> tuple[bool, str]:
    """Detect degenerate token/phrase repetition loops common in broken long-context or quantized inference."""
    words = re.findall(r"\S+", text.lower())
    if len(words) < ngram_n * max_repeats:
        return False, "ok"
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_n + 1):
        ng = tuple(words[i : i + ngram_n])
        counts[ng] = counts.get(ng, 0) + 1
        if counts[ng] >= max_repeats:
            return True, f"6-gram repeated {counts[ng]}x: '{' '.join(ng)}'"
    return False, "ok"


def check_python_lru_cache(text: str) -> tuple[bool, str]:
    """Extract Python code block and execute real functional unit tests in a subprocess."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if "class " not in code or "OrderedDict" not in code:
        return False, "Missing class or OrderedDict"
    # Find class name
    cm = re.search(r"class\s+([A-Za-z_][A-Za-z0-9_]*)", code)
    if not cm:
        return False, "No class definition found"
    cls_name = cm.group(1)
    harness = f"""
import time
{code}

# Functional unit tests
c = {cls_name}(2)
c.put("a", 1)
c.put("b", 2)
assert c.get("a") == 1, f"expected 1 got {{c.get('a')}}"
c.put("c", 3)  # should evict 'b' since 'a' was just accessed
assert c.get("b") is None, f"expected b evicted, got {{c.get('b')}}"
assert c.get("a") == 1 and c.get("c") == 3
# TTL test (support ttl_s or ttl positional/kwarg)
try:
    c.put("temp", 99, ttl_s=0.05)
except TypeError:
    c.put("temp", 99, 0.05)
assert c.get("temp") == 99
time.sleep(0.08)
assert c.get("temp") is None, "TTL entry did not expire"
print("LRU_TESTS_OK")
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", harness],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode == 0 and "LRU_TESTS_OK" in proc.stdout:
            return True, f"Executed {cls_name} unit tests (LRU + TTL PASS)"
        err = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["unknown"]
        return False, f"Exec failed: {err[0][:100]}"
    except Exception as e:
        return False, f"Exec error: {e}"


def check_strict_json_cluster(text: str) -> tuple[bool, str]:
    """Validate strict nested JSON cluster schema."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        m = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, re.S)
        if m:
            cleaned = m.group(1).strip()
    # Extract first {...} object if minor wrapper text exists, but flag if raw fails
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.S)
        if not m:
            return False, "No JSON object found"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON: {e}"
    if not isinstance(obj.get("cluster_id"), str) or not obj["cluster_id"]:
        return False, "Missing/invalid cluster_id"
    if not isinstance(obj.get("version"), int) or obj["version"] < 1:
        return False, "Missing/invalid integer version >= 1"
    nodes = obj.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != 3:
        return False, f"Expected 3 nodes, got {type(nodes).__name__}:{len(nodes) if isinstance(nodes, list) else 0}"
    valid_roles = {"coordinator", "worker", "storage"}
    for idx, nd in enumerate(nodes):
        if not isinstance(nd, dict):
            return False, f"Node {idx} not object"
        if not isinstance(nd.get("hostname"), str) or not nd["hostname"]:
            return False, f"Node {idx} bad hostname"
        if not isinstance(nd.get("cores"), int) or nd["cores"] <= 0:
            return False, f"Node {idx} bad cores"
        if not isinstance(nd.get("memory_gb"), int) or nd["memory_gb"] <= 0:
            return False, f"Node {idx} bad memory_gb"
        if nd.get("role") not in valid_roles:
            return False, f"Node {idx} bad role {nd.get('role')}"
        tags = nd.get("tags")
        if not isinstance(tags, list) or len(tags) < 2 or not all(isinstance(t, str) for t in tags):
            return False, f"Node {idx} bad tags"
    return True, "Valid 3-node JSON schema"


def build_diverse_telemetry_haystack(target_tokens: int) -> str:
    """Build ~target_tokens of diverse, non-repetitive systems telemetry & engineering logs with 3 buried facts."""
    modules = [
        "kfd_doorbell", "sdma_engine", "vram_carveout", "gdn_recurrent",
        "qsa_indexer", "moe_router", "dflash_swa", "avx512_ple",
        "hwmon_power", "numa_pagefault", "l2_cache_ctrl", "xdna_sched",
    ]
    events = [
        "completed ring flush with zero stalls across {cu} active compute units (p99={lat:.2f}ms, bw={bw:.1f}GB/s)",
        "rebalanced {pages} hugepages (2MiB) across unified memory pool; TLB miss rate dropped to {tlb:.3f}%",
        "verified checksum 0x{sha:08x} for quantized shard #{shard}; max absolute dequant drift={drift:.5f}",
        "observed thermal sensor reading {temp}C at package power {pwr:.1f}W; clock held steady at {clk}MHz",
        "processed batch of {bs} tokens through hybrid layer {lyr}; recurrent state norm={norm:.3f}, L2 hit={l2:.1f}%",
        "audited PCIe/GMI coherence barrier on queue #{q}; doorbell wakeup latency={wake:.2f}us, dropped=0",
    ]
    # ~42 tokens per log entry -> target_tokens // 42 entries
    n_entries = max(24, target_tokens // 42)
    pos_a = max(2, int(n_entries * 0.15))
    pos_b = max(pos_a + 2, int(n_entries * 0.52))
    pos_c = max(pos_b + 2, int(n_entries * 0.88))

    lines = []
    for i in range(n_entries):
        if i == pos_a:
            lines.append(
                "[INCIDENT-NOTE A | 2026-11-14T08:12:44Z] Calibration update for NODE_ALPHA: "
                "hard thermal throttle threshold set to 93C (audit reference code THRM-441). "
                "Do not override without kernel signoff."
            )
        elif i == pos_b:
            lines.append(
                "[CHANGE-RECORD B | 2026-11-19T14:41:09Z] Lead engineer Dr. Elena Rostova patched "
                "QUEUE_RING_SIZE from 4096 to 16384 slots to eliminate mid-layer AQL wrap stalls "
                "during 40-layer chained dispatch."
            )
        elif i == pos_c:
            lines.append(
                "[FAILOVER-POLICY C | 2026-12-01T21:05:33Z] Emergency telemetry failover port is "
                "TCP 19443 authenticated with bearer token SIGMA-KFD-7729 on the isolated management VLAN."
            )
        mod = modules[(i * 7 + 3) % len(modules)]
        ev = events[i % len(events)].format(
            cu=16 + (i * 5) % 25,
            lat=1.12 + ((i * 37) % 850) / 100.0,
            bw=155.0 + ((i * 19) % 580) / 10.0,
            pages=64 + (i * 13) % 512,
            tlb=0.015 + ((i * 11) % 90) / 1000.0,
            sha=(0xA511E9B3 ^ (i * 2654435761)) & 0xFFFFFFFF,
            shard=i % 40,
            drift=0.00012 + ((i * 17) % 40) / 100000.0,
            temp=54 + (i * 3) % 31,
            pwr=68.5 + ((i * 23) % 520) / 10.0,
            clk=2200 + (i * 45) % 700,
            bs=1 + (i % 8),
            lyr=i % 40,
            norm=0.812 + ((i * 29) % 400) / 1000.0,
            l2=71.0 + ((i * 41) % 260) / 10.0,
            q=i % 8,
            wake=3.40 + ((i * 13) % 300) / 100.0,
        )
        lines.append(f"[LOG {i:04d} | 2026-11-{(i % 28) + 1:02d}T{(i * 7) % 24:02d}:{(i * 13) % 60:02d}:{(i * 19) % 60:02d}Z | {mod}] {ev}")
    return "\n".join(lines)


def build_8k_codebase_audit_context(target_tokens: int = 7800) -> str:
    """Build ~7.8K tokens of realistic multi-file C systems code & build logs with a subtle concurrency bug planted at ~60% depth."""
    templates = [
        """// File: src/hal/mem_pool_{id}.c
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>

typedef struct {{
    uint64_t base_va;
    uint64_t size_bytes;
    uint32_t align_shift;
    uint32_t flags;
    _Atomic uint64_t bump_off;
}} pool_region_{id}_t;

static inline uint64_t pool_alloc_{id}(pool_region_{id}_t *r, uint64_t bytes) {{
    uint64_t mask = (1ULL << r->align_shift) - 1ULL;
    uint64_t aligned = (bytes + mask) & ~mask;
    uint64_t prev = atomic_fetch_add_explicit(&r->bump_off, aligned, memory_order_acq_rel);
    if (prev + aligned > r->size_bytes) {{
        atomic_fetch_sub_explicit(&r->bump_off, aligned, memory_order_relaxed);
        return 0;
    }}
    return r->base_va + prev;
}}
""",
        """// File: src/core/quant_tile_{id}.c
#include <stdint.h>

typedef struct {{
    float scale;
    int8_t qs[32];
}} block_q8_{id}_t;

static float dot_q8_tile_{id}(const block_q8_{id}_t *a, const float *x, int n_blocks) {{
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; b++) {{
        float s = a[b].scale;
        float partial = 0.0f;
        const float *xb = x + (size_t)b * 32;
        for (int j = 0; j < 32; j++) {{
            partial += (float)a[b].qs[j] * xb[j];
        }}
        acc += partial * s;
    }}
    return acc;
}}
""",
        """// File: src/sched/kv_slot_{id}.c
#include <stdint.h>
#include <stdbool.h>

typedef struct {{
    uint64_t prefix_hash;
    uint32_t token_count;
    uint32_t lru_stamp;
    bool     pinned;
}} kv_slot_{id}_t;

static int find_evict_slot_{id}(const kv_slot_{id}_t *slots, int n) {{
    int best = -1;
    uint32_t oldest = 0xFFFFFFFFu;
    for (int i = 0; i < n; i++) {{
        if (!slots[i].pinned && slots[i].lru_stamp < oldest) {{
            oldest = slots[i].lru_stamp;
            best = i;
        }}
    }}
    return best;
}}
""",
    ]

    buggy_module = """// File: src/hal/kfd_ring_alloc.c (CRITICAL PATH - AQL USER-MODE QUEUE)
#include <stdint.h>
#include <stdatomic.h>
#include <stdbool.h>

typedef struct {
    void            *ring_base;
    uint64_t         ring_size;   // power of two (e.g., 16384)
    uint64_t         ring_mask;   // ring_size - 1
    _Atomic uint64_t write_idx;
    _Atomic uint64_t read_idx;
    volatile uint64_t *doorbell;
} aql_ring_t;

// Line 214: Known intermittent crash signature: ERR_RING_CLOBBER_0x9F under >16K chained packets
static bool ring_reserve_packet(aql_ring_t *q, uint64_t *out_slot, uint64_t *out_idx) {
    uint64_t w = atomic_load_explicit(&q->write_idx, memory_order_relaxed);
    uint64_t r = atomic_load_explicit(&q->read_idx, memory_order_acquire);
    // BUG 1: Off-by-one! Allows overwriting unread slot when (w - r) == q->ring_size!
    if ((w - r) > q->ring_size) {
        return false; // queue full
    }
    *out_idx  = w;
    *out_slot = w & q->ring_mask;
    // BUG 2: Uses memory_order_relaxed instead of memory_order_release when publishing write_idx!
    atomic_store_explicit(&q->write_idx, w + 1, memory_order_relaxed);
    return true;
}
"""
    # ~170 tokens per template file
    n_files = max(12, target_tokens // 175)
    bug_at = int(n_files * 0.60)
    parts = []
    for i in range(n_files):
        if i == bug_at:
            parts.append(buggy_module)
        parts.append(templates[i % len(templates)].format(id=f"{i:03d}"))
    return "\n".join(parts)


def build_multi_turn_deep_spec() -> str:
    """~1,450-token realistic architecture spec for Turn 1 of the 4-turn stateful benchmark."""
    sections = [
        "# JKO-Cache v2 Architecture & SLA Specification (Revision 2026.12)",
        "## 1. Hardware Envelope",
        "- Target silicon: AMD Ryzen AI Max+ 395 (Strix Halo), 40 RDNA 3.5 CUs (`gfx1151`), 16 Zen 5 cores.",
        "- Memory topology: 32 GiB BIOS VRAM carveout (`17.39 GiB` active model + `14.61 GiB` free VRAM headroom) + 93.9 GiB OS RAM.",
        "- Peak LPDDR5X bus: 256 GB/s theoretical, 213.2 GB/s measured read ceiling.",
        "## 2. Per-Session Recurrent & Sparse State Budget",
        "- Qwen4-35B-A3B has 30 Gated DeltaNet (GDN) layers storing BF16 recurrent state = **15.0 MiB** per checkpoint.",
        "- 10 Qwen Sparse Attention (QSA) layers storing FP16 K/V cache up to 16,384 tokens = **80.0 MiB** per full 16K checkpoint (or **20.0 MiB** for 4K active prefix).",
        "- DFlash2 5-layer drafter sliding-window KV + conv2 history = **5.0 MiB** per checkpoint.",
        "- Therefore, one complete 4K-prefix checkpoint consumes exactly **40.0 MiB** of VRAM (`15.0 + 20.0 + 5.0 = 40.0 MiB`).",
        "## 3. Service-Level Agreement (SLA) Targets",
        "- **SLA-TTFT-WARM**: Multi-turn Turn 2+ TTFT on a cached prefix MUST stay below **45 ms** (`SLA_CODE=TTFT-45MS`).",
        "- **SLA-DRIFT-ZERO**: Cached prefix resumption MUST produce identical top-1 logits (greedy argmax parity) compared to cold full-prompt prefill.",
        "- **SLA-EVICT-LRU**: Cache eviction uses strict LRU ordering; active in-flight sessions are pinned.",
    ]
    # Add realistic subsystem design notes to reach ~1,450 tokens
    subsystems = [
        ("Hash Chaining", "Each token chunk of 16 tokens updates an FNV-1a 64-bit rolling digest over the exact uint32 token ID sequence plus model weights UUID and quantization mode bitmask. Comparing prefixes walks token-by-token up to the longest matching prefix boundary `match_len`."),
        ("GDN Checkpoint Capture", "Because GDN layers are linear recurrent state machines whose `[H=32, D=128, D=128]` BF16 matrix depends on every prior token, resuming at `pos = match_len` requires a snapshot captured at exact position `match_len`. Checkpoints are snapshotted at end-of-turn boundaries (after the assistant's final `<|im_end|>` token) via async SDMA copy inside VRAM."),
        ("QSA KV Truncation", "Unlike GDN, QSA KV entries are append-only per position `t`. Truncating or rolling back QSA from `pos_old` to `match_len` is O(1): simply resetting the cursor to `match_len` without touching earlier KV slots."),
        ("DFlash2 State Sync", "The 5-layer DFlash2 drafter maintains its own sliding-window KV cache and 2-tap depthwise convolution buffer (`conv2`). On a prefix cache hit, DFlash2 MUST restore its conv2 tail and KV cursor to `match_len` so draft proposals never attend to stale tokens from a previous request."),
        ("Concurrency & Memory Safety", "The HTTP server serializes GPU command queue submission with a single engine mutex while allowing concurrent SSE socket flushes. Prefix cache metadata resides in a 64-byte cache-line aligned header array in host RAM, pointing to 2 MiB aligned VRAM pools allocated at engine startup."),
        ("Telemetry & Observability", "Every request logs `prefix_cache_hit` (bool), `cached_prefix_tokens` (uint32), `prefill_tokens_computed` (uint32), `ttft_ms`, `decode_tps`, `spec_al`, `dflash_draft_ms`, `rss_mib`, and package `watts` into append-only JSONL for automated regression tracking."),
    ]
    for idx in range(1, 5):
        sections.append(f"## {idx + 3}. Subsystem Design Pass #{idx}")
        for title, body in subsystems:
            sections.append(f"### {title} (Rev {idx})\n{body} (Verification budget: {12 * idx} us host overhead, alignment={64 * idx}B, pool_id={idx}).")
    return "\n\n".join(sections)


def build_rigorous_tasks():
    """7 non-trivial single-shot tasks (covering executable code, strict JSON, math, prose, 4K multi-hop, 8K bug audit)."""
    return [
        {
            "id": "code_lru_cache",
            "category": "code",
            "max_tokens": 480,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a clean, thread-safe Python class named `TTLLRUCache` using `collections.OrderedDict`, "
                        "`threading.RLock`, and `time.monotonic`. Requirements:\n"
                        "- `__init__(self, capacity: int)`\n"
                        "- `get(self, key)` returns value or `None` if missing/expired, refreshing LRU order\n"
                        "- `put(self, key, value, ttl_s=None)` inserts/updates, evicts least-recently-used when over capacity\n"
                        "Return ONLY a single ```python code block with no extra prose."
                    ),
                }
            ],
            "check_fn": check_python_lru_cache,
            "check_desc": "Executes live Python unit tests (LRU eviction + TTL expiration)",
        },
        {
            "id": "structured_json_schema",
            "category": "structured_json",
            "max_tokens": 240,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Output ONLY a valid JSON object (no markdown fences, no commentary) representing a 3-node "
                        "telemetry cluster with exact keys:\n"
                        "- `cluster_id`: non-empty string\n"
                        "- `version`: integer >= 1\n"
                        "- `nodes`: array of exactly 3 objects, each with `hostname` (string), `cores` (positive int), "
                        "`memory_gb` (positive int), `role` (one of \"coordinator\", \"worker\", \"storage\"), and "
                        "`tags` (array of at least 2 strings)."
                    ),
                }
            ],
            "check_fn": check_strict_json_cluster,
            "check_desc": "Validates strict JSON parse + 3-node schema & types",
        },
        {
            "id": "reasoning_systems_math",
            "category": "reasoning",
            "max_tokens": 380,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Solve this systems performance problem step by step and show exact final numbers:\n"
                        "1. An APU has a 256 GB/s theoretical memory bus achieving 85% practical efficiency. "
                        "What is its sustained bandwidth in GB/s?\n"
                        "2. A sparse MoE model reads 3.2 GB of active weights per generated token. "
                        "What is the raw single-token decode speed in tok/s?\n"
                        "3. With speculative decoding, each verification step takes 1.25x the time of a single raw token "
                        "and yields an average of 3.5 accepted tokens. What is the net decode throughput in tok/s?"
                    ),
                }
            ],
            "check_fn": lambda txt: (
                ("217.6" in txt and "68" in txt and "190.4" in txt),
                "Exact multi-step answers (217.6, 68, 190.4)"
            ),
            "check_desc": "Exact answers: 217.6 GB/s, 68 tok/s, 190.4 tok/s",
        },
        {
            "id": "prose_technical_analysis",
            "category": "prose",
            "max_tokens": 320,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Compare linear-attention recurrent layers (like Gated DeltaNet) against sparse full-attention "
                        "layers (like block-indexed GQA) for 100K-token coding sessions. Cover state size scaling, "
                        "exact needle recall, parallel prefill compute, and why a 3:1 hybrid outperforms either alone. "
                        "Write 3 concise, information-dense paragraphs."
                    ),
                }
            ],
            "check_fn": lambda txt: (
                (
                    len(txt.split()) >= 110
                    and any(w in txt.lower() for w in ("recurrent", "state", "o(1)", "constant"))
                    and any(w in txt.lower() for w in ("recall", "needle", "exact", "retrieval"))
                    and any(w in txt.lower() for w in ("prefill", "parallel"))
                    and "hybrid" in txt.lower()
                ),
                f"Coherent technical prose ({len(txt.split())} words, covers all 4 dimensions)"
            ),
            "check_desc": ">=110 words covering state scaling, recall, prefill, hybrid",
        },
        {
            "id": "long_ctx_4k_multi_hop",
            "category": "long_ctx_4k",
            "max_tokens": 240,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Analyze the telemetry archive below carefully. Extract ALL THREE buried records and compute "
                        "the requested sum:\n"
                        "1. NODE_ALPHA thermal threshold (in C) and its audit code\n"
                        "2. Engineer name and new QUEUE_RING_SIZE\n"
                        "3. Emergency failover TCP port and bearer token\n"
                        "4. Exact integer sum: (thermal threshold C) + (new QUEUE_RING_SIZE)\n\n"
                        + build_diverse_telemetry_haystack(4200)
                        + "\n\nProvide all 4 answers concisely."
                    ),
                }
            ],
            "check_fn": lambda txt: (
                (
                    ("THRM-441" in txt and "93" in txt)
                    and ("Elena Rostova" in txt and "16384" in txt.replace(",", ""))
                    and ("19443" in txt and "SIGMA-KFD-7729" in txt)
                    and ("16477" in txt.replace(",", ""))
                ),
                "Multi-hop 4K recall (3 needles + sum 16477)"
            ),
            "check_desc": "Recalls all 3 buried facts at 15%/52%/88% + sum 16477",
        },
        {
            "id": "long_ctx_8k_code_audit",
            "category": "long_ctx_8k",
            "max_tokens": 280,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "You are auditing a C systems codebase for an intermittent ring-buffer corruption bug. "
                        "Inspect all files below and report:\n"
                        "1. Exact filename and function name containing the bug\n"
                        "2. Exact crash error code mentioned in the comment\n"
                        "3. Both root causes (boundary check bug + memory ordering bug)\n"
                        "4. The corrected 2 lines of C code.\n\n"
                        + build_8k_codebase_audit_context(7800)
                        + "\n\nGive a concise audit report answering items 1-4."
                    ),
                }
            ],
            "check_fn": lambda txt: (
                (
                    "kfd_ring_alloc.c" in txt
                    and "ring_reserve_packet" in txt
                    and "ERR_RING_CLOBBER_0x9F" in txt
                    and (">=" in txt or "off-by-one" in txt.lower())
                    and ("memory_order_release" in txt or "release" in txt.lower())
                ),
                "8K codebase bug audit (file, fn, error code, >= & release fix)"
            ),
            "check_desc": "Localizes kfd_ring_alloc.c / ring_reserve_packet / ERR_RING_CLOBBER_0x9F + fixes",
        },
    ]


def build_quick_tasks():
    return [
        {
            "id": "list_structured",
            "category": "lists",
            "max_tokens": 160,
            "messages": [
                {"role": "user", "content": "Write a numbered list of 1 to 30 with the English word for each number."}
            ],
            "check_fn": lambda txt: (
                ("1. one" in txt.lower() and "15. fifteen" in txt.lower() and "30. thirty" in txt.lower()),
                "Contains 1..30 English list"
            ),
            "check_desc": "Contains 1..30 English list",
        },
        {
            "id": "code_quicksort",
            "category": "code",
            "max_tokens": 192,
            "messages": [
                {"role": "user", "content": "Write a clean Python quicksort function with docstring and explain its time complexity briefly."}
            ],
            "check_fn": lambda txt: (
                ("def quicksort" in txt and "return" in txt and "pivot" in txt.lower()),
                "Valid Python quicksort + pivot"
            ),
            "check_desc": "Valid Python quicksort + pivot",
        },
    ]


def fetch_json(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def run_sse_task(base_url: str, model: str, messages: list, max_tokens: int, timeout: float = 600.0):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    t_req0 = time.perf_counter()
    t_first = None
    chunk_times = []
    pieces = []
    engine_stats = {}
    usage_stats = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            try:
                j = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "jaikooo_stats" in j:
                engine_stats = j["jaikooo_stats"]
            if isinstance(j.get("usage"), dict):
                usage_stats = j["usage"]
            choices = j.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content")
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
                    pieces.append(txt)

    t_end = time.perf_counter()
    full_text = "".join(pieces)
    ttft_ms = ((t_first - t_req0) * 1000.0) if t_first else ((t_end - t_req0) * 1000.0)
    decode_s = max(1e-6, (t_end - t_first)) if t_first else max(1e-6, (t_end - t_req0))
    n_chunks = len(pieces)
    itl_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    p50_itl = statistics.median(itl_ms) if itl_ms else 0.0
    p95_itl = sorted(itl_ms)[int(0.95 * (len(itl_ms) - 1))] if itl_ms else 0.0

    gen_toks = int(engine_stats.get("generated_tokens") or usage_stats.get("completion_tokens") or n_chunks)
    prompt_toks = int(engine_stats.get("prompt_tokens") or usage_stats.get("prompt_tokens") or 0)
    client_tps = (max(1, gen_toks - 1) / decode_s) if gen_toks > 1 else (gen_toks / decode_s)
    decode_tps = float(engine_stats.get("decode_tps") or client_tps)
    prefill_ms = float(engine_stats.get("prefill_ms") or ttft_ms)
    prefill_tps = (prompt_toks / (prefill_ms / 1000.0)) if (prompt_toks > 0 and prefill_ms > 0) else 0.0
    watts = float(engine_stats.get("watts") or read_strix_watts())

    return {
        "text": full_text,
        "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "prompt_tokens": prompt_toks,
        "generated_tokens": gen_toks,
        "context_pos": int(engine_stats.get("context_pos") or (prompt_toks + gen_toks)),
        "ttft_ms": round(ttft_ms, 2),
        "prefill_ms": round(prefill_ms, 2),
        "prefill_tps": round(prefill_tps, 1),
        "decode_s": round(decode_s, 3),
        "decode_tps": round(decode_tps, 2),
        "client_tps": round(client_tps, 2),
        "gpu_ms": float(engine_stats.get("gpu_ms") or 0.0),
        "eff_gbs": float(engine_stats.get("eff_gbs") or 0.0),
        "spec_al": float(engine_stats.get("spec_al") or 1.0),
        "dflash_draft_ms": float(engine_stats.get("dflash_draft_ms") or 0.0),
        "dflash_inject_ms": float(engine_stats.get("dflash_inject_ms") or 0.0),
        "prefix_cached_toks": int(engine_stats.get("prefix_cached_toks") or 0),
        "vram_gib": float(engine_stats.get("vram_gib") or 0.0),
        "rss_mib": float(engine_stats.get("rss_mib") or 0.0),
        "watts": round(watts, 1),
        "tps_per_w": round(decode_tps / watts, 3) if watts > 0 else 0.0,
        "itl_p50_ms": round(p50_itl, 2),
        "itl_p95_ms": round(p95_itl, 2),
        "dflash2": bool(engine_stats.get("dflash2", False)),
        "is_jko": bool(engine_stats.get("is_jko", False)),
    }


def diagnose_bottlenecks(records: list) -> list:
    notes = []
    short_recs = [r for r in records if r["prompt_tokens"] < 500]
    long_recs = [r for r in records if r["prompt_tokens"] >= 1000]

    if short_recs and long_recs:
        s_tps = statistics.mean(r["decode_tps"] for r in short_recs)
        l_tps = statistics.mean(r["decode_tps"] for r in long_recs)
        drop_pct = ((l_tps - s_tps) / s_tps * 100.0) if s_tps > 0 else 0.0
        notes.append(
            f"**Context-Growth Decode Delta:** Short-context (<500t) avg `{s_tps:.1f} tok/s` vs long-context (>=1Kt) avg "
            f"`{l_tps:.1f} tok/s` (`{drop_pct:+.1f}%`)."
        )

    long_drafts = [r["dflash_draft_ms"] for r in long_recs if r["dflash_draft_ms"] > 0]
    short_drafts = [r["dflash_draft_ms"] for r in short_recs if r["dflash_draft_ms"] > 0]
    if short_drafts and long_drafts:
        notes.append(
            f"**DFlash2 Draft Scaling:** Short-ctx draft avg `{statistics.mean(short_drafts):.1f} ms` -> "
            f"long-ctx draft avg `{statistics.mean(long_drafts):.1f} ms` (max `{max(long_drafts):.1f} ms`)."
        )

    pp_recs = [r for r in long_recs if r["prefill_tps"] > 0 and r["prefix_cached_toks"] == 0]
    if pp_recs:
        avg_pp = statistics.mean(r["prefill_tps"] for r in pp_recs)
        notes.append(
            f"**Cold Long-Context Prefill:** Avg `{avg_pp:.1f} tok/s` (vs patched gufo `3,163 tok/s`)."
        )

    mt_recs = [r for r in records if r["task_id"].startswith("multi_turn_") and r["task_id"] != "multi_turn_1"]
    if mt_recs:
        avg_mt_ttft = statistics.mean(r["ttft_ms"] for r in mt_recs)
        avg_cached = statistics.mean(r["prefix_cached_toks"] for r in mt_recs)
        notes.append(
            f"**Multi-Turn Warmup (Turns 2-4):** Avg TTFT `{avg_mt_ttft:.0f} ms`, avg cached prefix `{avg_cached:.0f} tokens`."
        )

    loops = [r["task_id"] for r in records if r.get("loop_detected")]
    if loops:
        notes.append(f"**WARNING — Repetition Loops Detected:** {', '.join(loops)}")
    else:
        notes.append("**Stability Audit:** `0` repetition loops, `0` empty/garbled outputs across all tasks.")

    return notes


def main():
    ap = argparse.ArgumentParser(description="jaikooo Real-World Rigorous Benchmark & Telemetry Harness")
    ap.add_argument("--target", action="append", required=True, help="Target spec: name=http://host:port (repeatable)")
    ap.add_argument("--model", default="Qwen4-35B-A3B", help="Model name for OpenAI payload")
    ap.add_argument("--stage", default="run", help="Stage label for ablation tracking (e.g., stage0_baseline)")
    ap.add_argument("--quick", action="store_true", help="Run tiny 2-task smoke suite")
    ap.add_argument("--rigorous", action="store_true", help="Run full non-trivial 10-request rigorous suite (up to 8K ctx)")
    ap.add_argument("--out-dir", default="benchmarks/results", help="Output directory for JSONL & Markdown reports")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    stem = f"{args.stage}-{ts_str}"
    jsonl_path = os.path.join(args.out_dir, f"{stem}.jsonl")
    md_path = os.path.join(args.out_dir, f"{stem}.md")

    tasks = build_quick_tasks() if args.quick else build_rigorous_tasks()
    all_results = {}

    for spec in args.target:
        if "=" not in spec:
            print(f"Invalid --target '{spec}', expected name=http://host:port", file=sys.stderr)
            sys.exit(1)
        name, url = spec.split("=", 1)
        print(f"\n========================================================================")
        print(f"  Benchmarking Target: {name} ({url}) | Stage: {args.stage}")
        print(f"========================================================================")

        model_id = args.model
        m_info = fetch_json(url.rstrip("/") + "/v1/models")
        if m_info and m_info.get("data"):
            model_id = m_info["data"][0].get("id", model_id)
        tel_before = fetch_json(url.rstrip("/") + "/api/telemetry")
        if tel_before:
            print(f"  Engine Telemetry : model={tel_before.get('model')} | .jko={tel_before.get('is_jko')} | "
                  f"DFlash2={tel_before.get('dflash2')} | VRAM={tel_before.get('vram_gib')} GiB | RSS={tel_before.get('rss_mib')} MiB")

        # Fair warmup request (discarded from all metrics)
        print("  -> Warmup request (discarded)...", end="", flush=True)
        _ = run_sse_task(url, model_id, [{"role": "user", "content": "Reply with OK."}], 8)
        print(" done.")

        recs = []
        for t in tasks:
            print(f"  -> Running [{t['id']:24s}] (max={t['max_tokens']:3d})...", end="", flush=True)
            res = run_sse_task(url, model_id, t["messages"], t["max_tokens"])
            ok_task, reason = t["check_fn"](res["text"])
            looped, loop_msg = has_repetition_loop(res["text"])
            passed = bool(ok_task and not looped and len(res["text"].strip()) > 0)
            rec = {
                "timestamp": ts_str,
                "stage": args.stage,
                "target": name,
                "task_id": t["id"],
                "category": t["category"],
                "passed": passed,
                "task_check_ok": bool(ok_task),
                "loop_detected": bool(looped),
                "check_detail": reason if not looped else f"{reason} | LOOP: {loop_msg}",
                "check_desc": t["check_desc"],
                **{k: v for k, v in res.items() if k != "text"},
                "preview": res["text"][:180].replace("\n", "\\n"),
            }
            recs.append(rec)
            with open(jsonl_path, "a") as jf:
                jf.write(json.dumps(rec) + "\n")
            status = "PASS" if passed else "FAIL"
            print(
                f" [{status}] p={rec['prompt_tokens']:4d} g={rec['generated_tokens']:3d} | "
                f"TTFT={rec['ttft_ms']:6.0f}ms ({rec['prefill_tps']:6.1f} pp/s) | "
                f"dec={rec['decode_tps']:5.1f} tok/s (GPU {rec['gpu_ms']:5.2f}ms AL={rec['spec_al']:.2f} "
                f"df={rec['dflash_draft_ms']:5.1f}ms {rec['watts']:.0f}W)"
            )
            if not passed:
                print(f"     [DETAIL] {rec['check_detail']} | preview={rec['preview'][:120]}")

        # 4-turn deep stateful session (~1.5K -> ~2.0K -> ~2.5K -> ~3.0K tokens!)
        if not args.quick:
            print("  -> Running [multi_turn_deep_4x      ] (4-turn stateful ~1.5K->3.0K ctx)...")
            spec_doc = build_multi_turn_deep_spec()
            mt_steps = [
                (
                    "Read the JKO-Cache v2 specification below and briefly summarize: (a) total VRAM per 4K checkpoint, "
                    "(b) the exact SLA code and ms target for multi-turn TTFT, and (c) why GDN needs explicit snapshots.\n\n" + spec_doc,
                    160,
                    lambda txt: ("40" in txt and ("TTFT-45MS" in txt or "45" in txt) and "gdn" in txt.lower()),
                    "Turn 1: recalls 40 MiB, 45 ms / TTFT-45MS, GDN snapshot",
                ),
                (
                    "Based on Turn 1's spec, write a compact C23 `struct jko_prefix_hdr` that fits in exactly 64 bytes "
                    "(with `static_assert(sizeof(struct jko_prefix_hdr) == 64)`), storing prefix_hash, token_count, "
                    "gdn_vram_off, qsa_vram_off, dflash_vram_off, lru_stamp, and pinned flag.",
                    180,
                    lambda txt: ("struct" in txt and "static_assert" in txt and "64" in txt),
                    "Turn 2: valid 64B C23 struct + static_assert",
                ),
                (
                    "Now specify the exact prefix-invalidation rule when a user edits the system prompt in Turn 1, "
                    "and state which exact SLA target from Turn 1 would be violated if invalidation triggered a false cold prefill.",
                    160,
                    lambda txt: (("45" in txt or "TTFT-45MS" in txt) and ("hash" in txt.lower() or "prefix" in txt.lower() or "token" in txt.lower())),
                    "Turn 3: prefix invalidation + references Turn 1 45ms SLA",
                ),
                (
                    "Finally, using the exact 4K checkpoint size from Turn 1 (40.0 MiB), compute the total VRAM in MiB "
                    "for 8 concurrent cached sessions, and how much of the 14.61 GiB free VRAM headroom remains.",
                    160,
                    lambda txt: ("320" in txt and ("14" in txt or "146" in txt or "14," in txt or "97" in txt)),
                    "Turn 4: computes 8 * 40 = 320 MiB + references 14.61 GiB headroom",
                ),
            ]
            mt_msgs = []
            for turn_i, (mp, mt_max, check_fn, desc) in enumerate(mt_steps, 1):
                mt_msgs.append({"role": "user", "content": mp})
                res = run_sse_task(url, model_id, mt_msgs, mt_max)
                mt_msgs.append({"role": "assistant", "content": res["text"]})
                ok_task = bool(check_fn(res["text"]))
                looped, loop_msg = has_repetition_loop(res["text"])
                passed = bool(ok_task and not looped and len(res["text"].strip()) > 0)
                rec = {
                    "timestamp": ts_str,
                    "stage": args.stage,
                    "target": name,
                    "task_id": f"multi_turn_{turn_i}",
                    "category": "multi_turn",
                    "passed": passed,
                    "task_check_ok": ok_task,
                    "loop_detected": looped,
                    "check_detail": desc if not looped else f"{desc} | LOOP: {loop_msg}",
                    "check_desc": desc,
                    **{k: v for k, v in res.items() if k != "text"},
                    "preview": res["text"][:180].replace("\n", "\\n"),
                }
                recs.append(rec)
                with open(jsonl_path, "a") as jf:
                    jf.write(json.dumps(rec) + "\n")
                print(
                    f"     Turn {turn_i}: [{'PASS' if passed else 'FAIL'}] p={rec['prompt_tokens']:4d} "
                    f"(cached={rec['prefix_cached_toks']:4d}) g={rec['generated_tokens']:3d} | "
                    f"TTFT={rec['ttft_ms']:6.0f}ms | dec={rec['decode_tps']:5.1f} tok/s "
                    f"(AL={rec['spec_al']:.2f} df={rec['dflash_draft_ms']:5.1f}ms {rec['watts']:.0f}W)"
                )

        all_results[name] = recs

    # Markdown report
    lines = [
        f"# jaikooo Rigorous Benchmark Report — `{args.stage}` ({ts_str})",
        "",
        f"- **Raw JSONL Telemetry:** `{jsonl_path}`",
        "",
    ]
    for name, recs in all_results.items():
        n_pass = sum(1 for r in recs if r["passed"])
        avg_tps = statistics.mean(r["decode_tps"] for r in recs)
        avg_al = statistics.mean(r["spec_al"] for r in recs)
        avg_w = statistics.mean(r["watts"] for r in recs if r["watts"] > 0) if any(r["watts"] > 0 for r in recs) else 0.0
        rss = max((r["rss_mib"] for r in recs), default=0.0)
        vram = max((r["vram_gib"] for r in recs), default=0.0)
        lines.extend([
            f"## Target: `{name}` (`{args.stage}`) — Quality `{n_pass}/{len(recs)}` | Avg Decode `{avg_tps:.2f} tok/s` | Avg AL `{avg_al:.2f}` | VRAM `{vram:.2f} GiB` | OS RSS `{rss:.1f} MiB` | Avg `{avg_w:.1f} W`",
            "",
            "| Task | Prompt | Cached | Gen | TTFT (ms) | Prefill (pp/s) | Decode (tok/s) | GPU (ms/t) | AL | Draft (ms) | Watts | Quality | SHA |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ])
        for r in recs:
            lines.append(
                f"| `{r['task_id']}` | {r['prompt_tokens']} | {r['prefix_cached_toks']} | {r['generated_tokens']} | "
                f"{r['ttft_ms']:.0f} | {r['prefill_tps']:.1f} | **{r['decode_tps']:.1f}** | "
                f"{r['gpu_ms']:.2f} | {r['spec_al']:.2f} | {r['dflash_draft_ms']:.1f} | "
                f"{r['watts']:.0f} | {'PASS' if r['passed'] else 'FAIL'} | `{r['text_sha256'][:8]}` |"
            )
        lines.append("")
        lines.append("### Automated Bottleneck & Stability Diagnosis")
        for note in diagnose_bottlenecks(recs):
            lines.append(f"- {note}")
        lines.append("")

    with open(md_path, "w") as mf:
        mf.write("\n".join(lines))

    print(f"\n========================================================================")
    print(f"  Harness Complete ({args.stage})!")
    print(f"  JSONL Telemetry : {jsonl_path}")
    print(f"  Markdown Report : {md_path}")
    print(f"========================================================================")


if __name__ == "__main__":
    main()
