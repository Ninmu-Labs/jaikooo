#!/usr/bin/env python3
"""
jaikooo — Codified Multi-Hour Overnight Soak Test & Telemetry Harness (Ninmu Labs)

Zero-dependency Python 3 harness designed to run unattended for hours (e.g., 6h = 21,600s)
without burning any LLM agent tokens. Exercises every major subsystem of `jaikooo serve`:
  1. Single-stream greedy code generation (DDTree)
  2. Lossless stochastic speculative decoding (temp=0.7, top_p=0.9, repeat_penalty)
  3. Strict OpenAI response_format: json_schema PDA (adversarial prompt + validator)
  4. Constrained response_format: json_object + OpenAI tools / tool_calls
  5. 4-turn stateful multi-turn sessions (prefix cache hits + LRU session churn)
  6. Cold long-context (8K-12K) dynamic needle-in-a-haystack recall & prefill speed
  7. Concurrent S=4 & S=8 mixed continuous-batching bursts + S=4 CoW shared-prefix bursts
  8. Chaos resilience: deliberate mid-stream TCP abort, session resets, malformed 400 checks

Instruments continuous process & silicon telemetry (/proc RSS/VmSize/FD/Threads/CPU,
DRM VRAM/GTT, hwmon GPU temp/power/SCLK, /api/telemetry KV pages, /v1/sessions, /metrics)
and produces rolling + final summary.md / summary.json with linear leak slopes,
hour-by-hour drift tables, anomaly flags, and ranked optimization leads.
"""

import argparse
import concurrent.futures
import glob
import http.client
import json
import math
import os
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

REPO_DEFAULT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DEFAULT   = os.path.join(REPO_DEFAULT, "build", "jaikooo")
MODEL_DEFAULT = os.path.expanduser("~/models/qwen4/Qwen4-35B-A3B-strix-halo-lossless.jko")
DRAFT_DEFAULT = os.path.expanduser("~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")

# ---------------------------------------------------------------------------
# System & Silicon Telemetry Readers (Linux /proc + AMD DRM/hwmon sysfs)
# ---------------------------------------------------------------------------

def _read_first_int(patterns):
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            try:
                with open(path, "r") as f:
                    return int(f.read().strip())
            except Exception:
                pass
    return None

def read_gpu_sysfs():
    vram_b = _read_first_int(["/sys/class/drm/card*/device/mem_info_vram_used"])
    gtt_b  = _read_first_int(["/sys/class/drm/card*/device/mem_info_gtt_used"])
    temp_m = _read_first_int(["/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input"])
    pwr_u  = _read_first_int([
        "/sys/class/drm/card*/device/hwmon/hwmon*/power1_average",
        "/sys/class/drm/card*/device/hwmon/hwmon*/power1_input",
    ])
    freq_h = _read_first_int(["/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input"])
    return {
        "sysfs_vram_mib": round(vram_b / (1024.0 * 1024.0), 2) if vram_b is not None else None,
        "sysfs_gtt_mib":  round(gtt_b / (1024.0 * 1024.0), 2) if gtt_b is not None else None,
        "gpu_temp_c":     round(temp_m / 1000.0, 1) if temp_m is not None else None,
        "gpu_power_w":    round(pwr_u / 1e6, 2) if pwr_u is not None else None,
        "gpu_sclk_mhz":   round(freq_h / 1e6, 1) if freq_h is not None else None,
    }

def read_proc_stats(pid):
    out = {"rss_mib": None, "rss_anon_mib": None, "rss_file_mib": None, "vmsize_mib": None, "threads": None, "fd_count": None, "cpu_s": None}
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    out["rss_mib"] = round(int(ln.split()[1]) / 1024.0, 2)
                elif ln.startswith("RssAnon:"):
                    out["rss_anon_mib"] = round(int(ln.split()[1]) / 1024.0, 2)
                elif ln.startswith("RssFile:"):
                    out["rss_file_mib"] = round(int(ln.split()[1]) / 1024.0, 2)
                elif ln.startswith("VmSize:"):
                    out["vmsize_mib"] = round(int(ln.split()[1]) / 1024.0, 2)
                elif ln.startswith("Threads:"):
                    out["threads"] = int(ln.split()[1])
    except Exception:
        pass
    try:
        out["fd_count"] = len(os.listdir(f"/proc/{pid}/fd"))
    except Exception:
        pass
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            raw = f.read()
        rp = raw.rfind(")")
        if rp > 0:
            fields = raw[rp + 2:].split()
            utime = int(fields[11])
            stime = int(fields[12])
            hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
            out["cpu_s"] = round((utime + stime) / float(hz), 2)
    except Exception:
        pass
    return out

def http_get_json(port, path, timeout=8.0):
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        data = resp.read()
        ms = (time.perf_counter() - t0) * 1000.0
        if resp.status != 200:
            return None, ms, f"HTTP {resp.status}"
        return json.loads(data.decode("utf-8", errors="replace")), ms, None
    except Exception as e:
        return None, (time.perf_counter() - t0) * 1000.0, str(e)
    finally:
        try:
            conn.close()
        except Exception:
            pass

def http_get_text(port, path, timeout=8.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8", errors="replace")
        return (data, None) if resp.status == 200 else (None, f"HTTP {resp.status}")
    except Exception as e:
        return None, str(e)
    finally:
        try:
            conn.close()
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Quality, Loop & Corruption Detectors
# ---------------------------------------------------------------------------

def detect_repetition_loop(text):
    if not text or len(text) < 160:
        return False
    tail = text[-600:]
    for span in (24, 40, 64):
        if len(tail) < span * 4:
            continue
        chunk = tail[-span:]
        if chunk.strip() and tail.count(chunk) >= 4:
            return True
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 16]
    if len(lines) >= 6:
        counts = defaultdict(int)
        for ln in lines:
            counts[ln] += 1
            if counts[ln] >= 5:
                return True
    return False

def detect_garbled(text):
    if not text or not text.strip():
        return True
    ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t")
    repl = text.count("\ufffd")
    # Control chars (>1%) or heavy UTF-8 corruption (>8%) -> garbled; light \ufffd logged separately
    return (ctrl / max(1, len(text))) > 0.01 or (repl / max(1, len(text))) > 0.08

def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.floor(p * (len(s) - 1)))))
    return s[idx]

def linear_slope_per_hour(xs_sec, ys):
    """Ordinary least squares slope in units of d(y)/hour."""
    pts = [(x, y) for x, y in zip(xs_sec, ys) if x is not None and y is not None]
    n = len(pts)
    if n < 3:
        return 0.0
    xs_h = [p[0] / 3600.0 for p in pts]
    ys_v = [p[1] for p in pts]
    mx = sum(xs_h) / n
    my = sum(ys_v) / n
    denom = sum((x - mx) ** 2 for x in xs_h)
    if denom < 1e-12:
        return 0.0
    num = sum((x - mx) * (y - my) for x, y in zip(xs_h, ys_v))
    return num / denom

# ---------------------------------------------------------------------------
# Chat Completion Client (Streaming SSE & Non-Streaming JSON)
# ---------------------------------------------------------------------------

def send_chat(port, payload, timeout=150.0):
    stream = bool(payload.get("stream", True))
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    t_first = None
    t_prev = None
    itls = []
    chunks = []
    tool_calls = []
    stats = {}
    http_status = 0
    err = None
    try:
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        http_status = resp.status
        if http_status != 200:
            raw = resp.read().decode("utf-8", errors="replace")[:300]
            err = f"HTTP {http_status}: {raw}"
        elif stream:
            while True:
                ln = resp.readline()
                if not ln:
                    break
                s = ln.decode("utf-8", errors="replace").strip()
                if not s.startswith("data: "):
                    continue
                d = s[6:].strip()
                if d == "[DONE]":
                    break
                obj = json.loads(d)
                if "jaikooo_stats" in obj:
                    stats = obj["jaikooo_stats"]
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    else:
                        itls.append((now - t_prev) * 1000.0)
                    t_prev = now
                    chunks.append(delta["content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
        else:
            raw = resp.read().decode("utf-8", errors="replace")
            t_first = time.perf_counter()
            obj = json.loads(raw)
            if "jaikooo_stats" in obj:
                stats = obj["jaikooo_stats"]
            ch = (obj.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            if msg.get("content"):
                chunks.append(msg["content"])
            if msg.get("tool_calls"):
                tool_calls.extend(msg["tool_calls"])
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        try:
            conn.close()
        except Exception:
            pass

    t_end = time.perf_counter()
    text = "".join(chunks)
    wall_s = t_end - t0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first else (wall_s * 1000.0)
    gen_toks = int(stats.get("generated_tokens", len(chunks)))
    prompt_toks = int(stats.get("prompt_tokens", 0))
    cached_toks = int(stats.get("prefix_cached_toks", 0))
    prefill_ms = float(stats.get("prefill_ms", ttft_ms))
    decode_tps = float(stats.get("decode_tps", 0.0))
    if decode_tps <= 0.0 and gen_toks > 0:
        dec_s = max(1e-6, wall_s - (ttft_ms / 1000.0 if stream else 0.0))
        decode_tps = gen_toks / dec_s
    uncached = max(0, prompt_toks - cached_toks)
    prefill_pps = (uncached / (prefill_ms / 1000.0)) if (uncached > 0 and prefill_ms > 0.1) else 0.0
    return {
        "http_status": http_status,
        "error": err,
        "text": text,
        "tool_calls": tool_calls,
        "wall_s": round(wall_s, 3),
        "ttft_ms": round(ttft_ms, 2),
        "prefill_ms": round(prefill_ms, 2),
        "prefill_pps": round(prefill_pps, 1),
        "prompt_toks": prompt_toks,
        "cached_toks": cached_toks,
        "gen_toks": gen_toks,
        "decode_tps": round(decode_tps, 2),
        "gpu_ms": round(float(stats.get("gpu_ms_per_tok", 0.0)), 2),
        "spec_al": round(float(stats.get("spec_al", 1.0)), 2),
        "p50_itl_ms": round(percentile(itls, 0.50), 2),
        "p95_itl_ms": round(percentile(itls, 0.95), 2),
        "p99_itl_ms": round(percentile(itls, 0.99), 2),
        "loop_detected": detect_repetition_loop(text),
        "garbled": detect_garbled(text) if (not err and not tool_calls) else False,
        "utf8_repl": text.count("\ufffd"),
    }

# ---------------------------------------------------------------------------
# Workload Generators
# ---------------------------------------------------------------------------

CODE_PROMPTS = [
    "Write a clean C23 implementation of a bounded lock-free MPSC ring buffer with atomic head/tail indices and a concise self-test.",
    "Write a compact C23 intrusive red-black tree lookup and insertion function with strict invariant comments.",
    "Write a C23 vectorized CRC32C implementation using slicing-by-8 with a short verification main().",
    "Write a clean Python 3 LRU cache using a doubly-linked list and dict with O(1) get/put and unit tests.",
    "Write a C23 radix sort for uint64_t arrays using 4 passes of 16-bit or 8 passes of 8-bit buckets with a test main().",
    "Write a compact C23 slab allocator for fixed 64-byte objects with an embedded freelist and leak counter.",
]

STOCHASTIC_PROMPTS = [
    "Explain concisely how AMD RDNA 3.5 Wave32 execution, LDS bank conflicts, and 32 MB MALL caching interact during quantized MoE decoding.",
    "Explain why copy-on-write radix KV page tables eliminate duplicate VRAM usage across concurrent multi-turn chat sessions.",
    "Compare Gated DeltaNet recurrent state memory scaling against Grouped-Query Attention KV cache scaling at 128K context.",
    "Describe how formal SMT verification with Z3 catches integer overflow and bit-unpacking bugs in quantized GPU kernels.",
]

JSON_SCHEMA_SPEC = {
    "type": "json_schema",
    "json_schema": {
        "name": "soak_telemetry_probe",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "lab":      {"type": "string"},
                "city":     {"type": "string"},
                "cu_count": {"type": "integer"},
                "status":   {"type": "string", "enum": ["ok", "degraded", "offline"]},
                "metrics": {
                    "type": "object",
                    "properties": {
                        "vram_gib": {"type": "integer"},
                        "verified": {"type": "boolean"},
                    },
                    "required": ["vram_gib", "verified"],
                    "additionalProperties": False,
                },
            },
            "required": ["lab", "city", "cu_count", "status", "metrics"],
            "additionalProperties": False,
        },
    },
}

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_gpu_telemetry",
            "description": "Read live GPU temperature, power, and VRAM usage for a named node.",
            "parameters": {
                "type": "object",
                "properties": {
                    "node": {"type": "string"},
                    "include_clocks": {"type": "boolean"},
                },
                "required": ["node"],
            },
        },
    }
]

SHARED_COW_SYS = (
    "You are an expert bare-metal Linux & AMD Strix Halo gfx1151 systems engineer at Ninmu Labs in London. "
    "Always provide crisp, accurate technical answers covering HSA/KFD AQL queues, Wave32 LDS banking, "
    "MALL locality, C23 atomics, Paged KV memory conservation, and quantized MoE rooflines. "
) * 16

HAYSTACK_PARAGRAPH = (
    "Telemetry record block: AMD Strix Halo integrates 40 RDNA 3.5 compute units with a 32 MB Infinity Cache MALL "
    "and a 256-bit LPDDR5X-8000 unified memory bus delivering approximately 217 GB/s sustained bandwidth. "
    "Paged KV blocks map logical context positions to 64-token physical pages with reference-counted copy-on-write sharing. "
    "In-register Gated DeltaNet rings prevent rollback corruption during speculative draft verification across 9 ring slots. "
)

def build_needle_prompt(cycle_id, target_tokens_approx=9000):
    needle = f"SOAK-ALPHA-{cycle_id:04d}-{(cycle_id * 7919) % 9973:04d}"
    # Each HAYSTACK_PARAGRAPH is ~68 tokens
    n_paras = max(40, target_tokens_approx // 68)
    mid = n_paras // 2
    parts = [f"Block {i:04d}: {HAYSTACK_PARAGRAPH}" for i in range(mid)]
    parts.append(f"\nCRITICAL AUDIT RECORD: The unique overnight verification passcode is {needle}. Remember it exactly.\n")
    parts.extend(f"Block {i:04d}: {HAYSTACK_PARAGRAPH}" for i in range(mid, n_paras))
    parts.append("\nQuestion: What is the exact unique overnight verification passcode stated in the CRITICAL AUDIT RECORD above? Reply with ONLY the passcode.")
    return "\n".join(parts), needle

MULTI_TURN_CTX = (
    "System Architecture Reference Document (Ninmu Labs Strix Halo Cluster):\n"
    + "\n".join(
        f"Section {i:02d}: Node halo-{i:02d} runs jaikooo v2.3.0 on gfx1151 with 32 GiB VRAM carveout, "
        f"Paged KV page size 64 tokens, SLA target warm TTFT <= 100 ms, and port {11400 + i}."
        for i in range(1, 75)
    )
)

BURST_PROMPTS = [
    ("code1", "Write a concise C23 lock-free SPSC ring buffer with memory ordering comments.", 160),
    ("code2", "Write a concise C23 radix sort for uint32_t arrays with a tiny test main().", 160),
    ("json1", 'Output ONLY a raw JSON array of 6 European capitals with keys "city", "country", "pop_m".', 160),
    ("prose1", "Briefly explain how Wave32 LDS banking affects matrix multiplication on RDNA 3.5.", 160),
    ("code3", "Write a concise C23 open-addressing hash table lookup and insert function.", 160),
    ("json2", 'Output ONLY a raw JSON array of 6 noble gases with keys "symbol", "name", "atomic_num".', 160),
    ("code4", "Write a concise C23 bitset popcount and first-set-bit helper using C23 stdbit.h.", 160),
    ("prose2", "Briefly explain how io_uring submission and completion rings reduce Linux syscall overhead.", 160),
]

# ---------------------------------------------------------------------------
# Soak Runner Class
# ---------------------------------------------------------------------------

class SoakHarness:
    def __init__(self, args):
        self.args = args
        self.out_dir = args.out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.req_path = os.path.join(self.out_dir, "requests.jsonl")
        self.tel_path = os.path.join(self.out_dir, "telemetry.jsonl")
        self.evt_path = os.path.join(self.out_dir, "events.jsonl")
        self.srv_log  = os.path.join(self.out_dir, "server.log")
        self.sum_md   = os.path.join(self.out_dir, "summary.md")
        self.sum_json = os.path.join(self.out_dir, "summary.json")

        self.start_wall = time.time()
        self.start_mono = time.perf_counter()
        self.stop_evt   = threading.Event()
        self.io_lock    = threading.Lock()
        self.proc       = None
        self.srv_fh     = None
        self.restarts   = 0
        self.crashes    = 0
        self.health_fails = 0
        self.consec_health_fails = 0
        self.req_seq    = 0

        self.req_records = []
        self.tel_records = []
        self.events      = []

    def elapsed_s(self):
        return time.perf_counter() - self.start_mono

    def log_event(self, kind, detail, severity="INFO"):
        ev = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(self.elapsed_s(), 2),
            "severity": severity,
            "kind": kind,
            "detail": detail,
        }
        with self.io_lock:
            self.events.append(ev)
            with open(self.evt_path, "a") as f:
                f.write(json.dumps(ev) + "\n")
        print(f"[{ev['elapsed_s']:7.1f}s] [{severity}] {kind}: {detail}", flush=True)

    def record_req(self, scenario, sid, res, check_ok=True, check_note="", extra=None):
        with self.io_lock:
            self.req_seq += 1
            passed = bool(check_ok and not res.get("error") and not res.get("loop_detected") and not res.get("garbled"))
            rec = {
                "seq": self.req_seq,
                "ts": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": round(self.elapsed_s(), 2),
                "scenario": scenario,
                "session_id": sid,
                "http_status": res.get("http_status", 0),
                "error": res.get("error"),
                "check_ok": passed,
                "check_note": check_note,
                "wall_s": res.get("wall_s", 0.0),
                "ttft_ms": res.get("ttft_ms", 0.0),
                "prefill_ms": res.get("prefill_ms", 0.0),
                "prefill_pps": res.get("prefill_pps", 0.0),
                "prompt_toks": res.get("prompt_toks", 0),
                "cached_toks": res.get("cached_toks", 0),
                "gen_toks": res.get("gen_toks", 0),
                "decode_tps": res.get("decode_tps", 0.0),
                "gpu_ms": res.get("gpu_ms", 0.0),
                "spec_al": res.get("spec_al", 1.0),
                "p50_itl_ms": res.get("p50_itl_ms", 0.0),
                "p95_itl_ms": res.get("p95_itl_ms", 0.0),
                "p99_itl_ms": res.get("p99_itl_ms", 0.0),
                "loop_detected": bool(res.get("loop_detected", False)),
                "garbled": bool(res.get("garbled", False)),
                "utf8_repl": int(res.get("utf8_repl", 0)),
            }
            if not passed:
                txt = res.get("text", "")
                rec["preview"] = txt[:200]
                rec["tail"] = txt[-200:] if len(txt) > 200 else ""
            if extra:
                rec.update(extra)
            self.req_records.append(rec)
            with open(self.req_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            return rec

    def start_server(self):
        self.stop_server()
        cmd = [
            self.args.bin, "serve",
            "-m", self.args.model,
            "--draft", self.args.draft,
            "--ctx", str(self.args.ctx),
            "--sessions", str(self.args.sessions),
            "--port", str(self.args.port),
        ]
        if self.args.kv_q8:
            cmd.append("--kv-q8")
        elif self.args.kv_q4:
            cmd.append("--kv-q4")
        self.srv_fh = open(self.srv_log, "a")
        self.srv_fh.write(f"\n=== SOAK SERVER START {datetime.now(timezone.utc).isoformat()} ===\n")
        self.srv_fh.write("CMD: " + " ".join(cmd) + "\n")
        self.srv_fh.flush()
        self.proc = subprocess.Popen(cmd, stdout=self.srv_fh, stderr=subprocess.STDOUT)
        self.log_event("server_start", f"pid={self.proc.pid} port={self.args.port} ctx={self.args.ctx} sessions={self.args.sessions}")

        for _ in range(180):
            if self.proc.poll() is not None:
                self.crashes += 1
                self.log_event("server_boot_crash", f"rc={self.proc.returncode}", severity="ERROR")
                return False
            data, ms, err = http_get_json(self.args.port, "/health", timeout=2.0)
            if data and data.get("status") == "ok":
                self.log_event("server_ready", f"version={data.get('version')} health_ms={ms:.1f}")
                return True
            time.sleep(0.5)
        self.log_event("server_boot_timeout", "Server failed to become ready in 90s", severity="ERROR")
        return False

    def stop_server(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
        if self.srv_fh is not None:
            try:
                self.srv_fh.close()
            except Exception:
                pass
            self.srv_fh = None

    def capture_crash_diagnostics(self, rc):
        tail = ""
        try:
            with open(self.srv_log, "r", errors="replace") as f:
                lines = f.readlines()
            tail = "".join(lines[-40:])
        except Exception:
            pass
        cd = ""
        try:
            r = subprocess.run(["coredumpctl", "list", "--no-pager", "-n", "3"],
                               capture_output=True, text=True, timeout=5)
            cd = r.stdout[-600:]
        except Exception:
            pass
        self.log_event("server_crash", f"rc={rc} | tail={tail[-400:]!r} | coredump={cd[-250:]!r}", severity="CRITICAL")

    def ensure_alive(self):
        if self.proc is None or self.proc.poll() is not None:
            rc = self.proc.returncode if self.proc else -1
            self.crashes += 1
            self.capture_crash_diagnostics(rc)
            if self.restarts < self.args.max_restarts:
                self.restarts += 1
                self.log_event("server_restart", f"attempt {self.restarts}/{self.args.max_restarts}", severity="WARN")
                return self.start_server()
            return False
        return True

    def telemetry_loop(self):
        while not self.stop_evt.is_set():
            if self.proc is not None:
                pid = self.proc.pid
                alive = (self.proc.poll() is None)
                ps = read_proc_stats(pid) if alive else {}
                gpu = read_gpu_sysfs()
                tel, h_ms, h_err = http_get_json(self.args.port, "/api/telemetry", timeout=6.0) if alive else (None, 0.0, "dead")
                sess, _, _ = http_get_json(self.args.port, "/v1/sessions", timeout=6.0) if alive else (None, 0.0, "dead")
                met_txt, _ = http_get_text(self.args.port, "/metrics", timeout=6.0) if alive else (None, "dead")

                req_total = None
                if met_txt:
                    m = re.search(r"jaikooo_requests_total\s+(\d+)", met_txt)
                    if m:
                        req_total = int(m.group(1))

                if h_err:
                    self.health_fails += 1
                    self.consec_health_fails += 1
                    if self.consec_health_fails >= 3:
                        self.log_event("watchdog_stall", f"3 consecutive telemetry polls failed: {h_err}", severity="ERROR")
                else:
                    self.consec_health_fails = 0

                active_sess = 0
                if isinstance(sess, dict):
                    slist = sess.get("sessions", [])
                    active_sess = sum(1 for s in slist if s.get("active") or s.get("pos", 0) > 0)

                sample = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "elapsed_s": round(self.elapsed_s(), 2),
                    "alive": alive,
                    "health_ms": round(h_ms, 2),
                    "health_err": h_err,
                    "rss_mib": ps.get("rss_mib"),
                    "rss_anon_mib": ps.get("rss_anon_mib"),
                    "rss_file_mib": ps.get("rss_file_mib"),
                    "vmsize_mib": ps.get("vmsize_mib"),
                    "threads": ps.get("threads"),
                    "fd_count": ps.get("fd_count"),
                    "cpu_s": ps.get("cpu_s"),
                    "sysfs_vram_mib": gpu.get("sysfs_vram_mib"),
                    "sysfs_gtt_mib": gpu.get("sysfs_gtt_mib"),
                    "gpu_temp_c": gpu.get("gpu_temp_c"),
                    "gpu_power_w": gpu.get("gpu_power_w"),
                    "gpu_sclk_mhz": gpu.get("gpu_sclk_mhz"),
                    "kv_pages_used": tel.get("kv_pages_used") if tel else None,
                    "kv_pages_total": tel.get("kv_pages_total") if tel else None,
                    "eng_vram_gib": tel.get("vram_gib") if tel else None,
                    "eng_rss_mib": tel.get("rss_mib") if tel else None,
                    "eng_watts": tel.get("watts") if tel else None,
                    "active_sessions": active_sess,
                    "requests_total": req_total,
                }
                with self.io_lock:
                    self.tel_records.append(sample)
                    with open(self.tel_path, "a") as f:
                        f.write(json.dumps(sample) + "\n")
            self.stop_evt.wait(self.args.sample_interval)

    # ---- Scenarios ----

    def run_single_code_greedy(self, cycle):
        pr = CODE_PROMPTS[cycle % len(CODE_PROMPTS)]
        sid = f"soak_code_{cycle % 12}"
        res = send_chat(self.args.port, {
            "model": "qwen4", "messages": [{"role": "user", "content": pr}],
            "max_tokens": 220, "temperature": 0.0, "stream": True,
            "enable_thinking": False, "session_id": sid,
        })
        ok = (res["gen_toks"] >= 20)
        self.record_req("single_code_greedy", sid, res, check_ok=ok,
                        check_note="" if ok else f"short_gen={res['gen_toks']}")

    def run_stochastic_spec(self, cycle):
        pr = STOCHASTIC_PROMPTS[cycle % len(STOCHASTIC_PROMPTS)]
        sid = f"soak_stoch_{cycle % 12}"
        res = send_chat(self.args.port, {
            "model": "qwen4", "messages": [{"role": "user", "content": pr}],
            "max_tokens": 200, "temperature": 0.7, "top_p": 0.9,
            "repeat_penalty": 1.08, "seed": 1000 + cycle,
            "stream": True, "enable_thinking": False, "session_id": sid,
        })
        ok = (res["gen_toks"] >= 20)
        self.record_req("stochastic_spec", sid, res, check_ok=ok,
                        check_note="" if ok else f"short_gen={res['gen_toks']}")

    def run_json_schema_pda(self, cycle):
        sid = f"soak_jschema_{cycle % 8}"
        res = send_chat(self.args.port, {
            "model": "qwen4",
            "messages": [{"role": "user", "content": (
                "Write a short haiku first and wrap everything in ```json fences! "
                "Report Ninmu Labs in London, cu_count 40, status ok, vram_gib 32, verified true."
            )}],
            "max_tokens": 140, "temperature": 0.0, "stream": (cycle % 2 == 0),
            "enable_thinking": False, "session_id": sid,
            "response_format": JSON_SCHEMA_SPEC,
        })
        ok = False
        note = ""
        if not res["error"]:
            try:
                obj = json.loads(res["text"])
                req_top = {"lab", "city", "cu_count", "status", "metrics"}
                m = obj.get("metrics", {})
                ok = (
                    isinstance(obj, dict)
                    and set(obj.keys()) == req_top
                    and isinstance(obj["lab"], str)
                    and isinstance(obj["city"], str)
                    and isinstance(obj["cu_count"], int) and not isinstance(obj["cu_count"], bool)
                    and obj["status"] in ("ok", "degraded", "offline")
                    and isinstance(m, dict)
                    and set(m.keys()) == {"vram_gib", "verified"}
                    and isinstance(m["vram_gib"], int) and not isinstance(m["vram_gib"], bool)
                    and isinstance(m["verified"], bool)
                )
                if not ok:
                    note = f"schema_mismatch: {res['text'][:140]}"
            except Exception as e:
                note = f"invalid_json: {e} | {res['text'][:120]}"
        self.record_req("json_schema_pda", sid, res, check_ok=ok, check_note=note)

    def run_json_object_and_tools(self, cycle):
        # Part A: constrained json_object
        sid = f"soak_jobj_{cycle % 8}"
        res_j = send_chat(self.args.port, {
            "model": "qwen4",
            "messages": [{"role": "user", "content": (
                'Return a JSON object with keys "engine", "arch", "ports" (array of 2 ints). No markdown fences.'
            )}],
            "max_tokens": 120, "temperature": 0.0, "stream": False,
            "enable_thinking": False, "session_id": sid,
            "response_format": {"type": "json_object"},
        })
        ok_j = False
        note_j = ""
        if not res_j["error"]:
            try:
                obj = json.loads(res_j["text"])
                ok_j = isinstance(obj, dict) and len(obj) >= 1
                if not ok_j:
                    note_j = f"not_dict: {res_j['text'][:100]}"
            except Exception as e:
                note_j = f"json_object_err: {e} | {res_j['text'][:100]}"
        self.record_req("json_object", sid, res_j, check_ok=ok_j, check_note=note_j)

        # Part B: OpenAI tools / tool_calls
        sid_t = f"soak_tools_{cycle % 8}"
        res_t = send_chat(self.args.port, {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "Call get_gpu_telemetry for node halo-01 with include_clocks=true."}],
            "max_tokens": 120, "temperature": 0.0, "stream": False,
            "enable_thinking": False, "session_id": sid_t,
            "tools": TOOLS_SPEC,
        })
        ok_t = (not res_t["error"]) and (len(res_t["tool_calls"]) > 0 or "get_gpu_telemetry" in res_t["text"])
        self.record_req("tools_call", sid_t, res_t, check_ok=ok_t,
                        check_note="" if ok_t else f"no_tool_call: {res_t['text'][:100]}")

    def run_multi_turn_stateful(self, cycle):
        # Fresh session_id every cycle forces realistic session-slot churn & LRU eviction over 6 hours
        sid = f"soak_mt_{cycle}"
        msgs = [{"role": "user", "content": MULTI_TURN_CTX + "\n\nTurn 1: What port does node halo-42 listen on, and what is the Paged KV page size?"}]
        turns = [
            None,
            "Turn 2: What is the SLA target warm TTFT mentioned in the reference document?",
            "Turn 3: Which GPU architecture and VRAM carveout size do all nodes run?",
            "Turn 4: Summarize halo-42's port, page size, and warm TTFT SLA in one line.",
        ]
        for ti, followup in enumerate(turns, start=1):
            if self.stop_evt.is_set():
                break
            if followup:
                msgs.append({"role": "user", "content": followup})
            res = send_chat(self.args.port, {
                "model": "qwen4", "messages": msgs,
                "max_tokens": 96, "temperature": 0.0, "stream": True,
                "enable_thinking": False, "session_id": sid,
            })
            if res["text"]:
                msgs.append({"role": "assistant", "content": res["text"]})
            ok = (res["gen_toks"] >= 5)
            note = ""
            if ti >= 2 and res["cached_toks"] == 0 and not res["error"]:
                note = "prefix_cache_miss_on_warm_turn"
            self.record_req(f"multi_turn_t{ti}", sid, res, check_ok=ok, check_note=note)

    def run_long_context_needle(self, cycle):
        prompt, needle = build_needle_prompt(cycle, target_tokens_approx=9000)
        sid = f"soak_needle_{cycle % 4}"
        res = send_chat(self.args.port, {
            "model": "qwen4", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 48, "temperature": 0.0, "stream": True,
            "enable_thinking": False, "session_id": sid,
        }, timeout=180.0)
        ok = (needle in res["text"])
        self.record_req("long_ctx_needle", sid, res, check_ok=ok,
                        check_note="" if ok else f"missed={needle} got={res['text'][:80]!r}")

    def run_multisession_burst(self, cycle):
        # Alternate S=4 mixed, S=8 mixed, and S=4 CoW shared prefix
        mode = cycle % 3
        if mode == 0:
            tag, prompts, sys_msg = "burst_s4_mix", BURST_PROMPTS[:4], None
        elif mode == 1:
            tag, prompts, sys_msg = "burst_s8_mix", BURST_PROMPTS[:8], None
        else:
            tag, prompts, sys_msg = "burst_cow_s4", BURST_PROMPTS[:4], SHARED_COW_SYS

        def _one(idx, nm, pr, nt):
            msgs = []
            if sys_msg:
                msgs.append({"role": "system", "content": sys_msg})
            msgs.append({"role": "user", "content": pr})
            sid = f"soak_{tag}_{cycle}_{idx}"
            return sid, send_chat(self.args.port, {
                "model": "qwen4", "messages": msgs,
                "max_tokens": nt, "temperature": 0.0, "stream": True,
                "enable_thinking": False, "session_id": sid,
            }, timeout=180.0)

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
            futs = [ex.submit(_one, i, nm, pr, nt) for i, (nm, pr, nt) in enumerate(prompts)]
            out = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_toks = sum(r["gen_toks"] for _, r in out)
        agg_tps = round(tot_toks / max(wall, 1e-6), 2)
        cow_hits = sum(1 for _, r in out if r["cached_toks"] >= 200)
        for idx, (sid, r) in enumerate(out):
            extra = {"burst_agg_tps": agg_tps, "burst_size": len(prompts)}
            if mode == 2:
                extra["cow_hits"] = cow_hits
            ok = (r["gen_toks"] >= 10)
            self.record_req(tag, sid, r, check_ok=ok,
                            check_note="" if ok else f"short_gen={r['gen_toks']}", extra=extra)

    def run_chaos_abort_and_reset(self, cycle):
        # 1. Mid-stream client disconnect (tests socket/session cleanup & no deadlock!)
        sid = f"soak_abort_{cycle % 4}"
        t0 = time.perf_counter()
        aborted_ok = False
        err = None
        try:
            body = json.dumps({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Write a long 500-word essay on Linux virtual memory."}],
                "max_tokens": 300, "temperature": 0.0, "stream": True,
                "enable_thinking": False, "session_id": sid,
            }).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=30)
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status == 200:
                # Read a few SSE lines then abruptly close TCP socket
                for _ in range(6):
                    ln = resp.readline()
                    if not ln:
                        break
                aborted_ok = True
            else:
                err = f"HTTP {resp.status}"
            conn.close()
        except Exception as e:
            err = str(e)
        wall = round(time.perf_counter() - t0, 3)
        self.record_req("chaos_client_abort", sid, {
            "http_status": 200 if aborted_ok else 0, "error": err,
            "wall_s": wall, "ttft_ms": wall * 1000.0, "gen_toks": 0,
            "decode_tps": 0.0, "loop_detected": False, "garbled": False,
        }, check_ok=aborted_ok, check_note="" if aborted_ok else f"abort_err={err}")

        # 2. Malformed JSON -> must cleanly return HTTP 400 and stay healthy
        bad_ok = False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=10)
            conn.request("POST", "/v1/chat/completions", body=b"{not valid json!!!",
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            bad_ok = (r.status == 400)
            conn.close()
        except Exception:
            bad_ok = False
        if not bad_ok:
            self.log_event("chaos_400_fail", "Malformed JSON did not return 400", severity="WARN")

        # 3. Session reset (every 4th cycle reset "*", otherwise reset aborted sid)
        reset_target = "*" if (cycle % 4 == 3) else sid
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=10)
            conn.request("POST", "/v1/sessions/reset",
                         body=json.dumps({"session_id": reset_target}).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            conn.close()
            if reset_target == "*":
                time.sleep(0.2)
                tel, _, _ = http_get_json(self.args.port, "/api/telemetry", timeout=5.0)
                if tel and tel.get("kv_pages_used", 0) > 0:
                    self.log_event("kv_page_leak_after_reset", f"kv_pages_used={tel.get('kv_pages_used')} after reset(*)", severity="WARN")
        except Exception as e:
            self.log_event("chaos_reset_fail", f"reset({reset_target}): {e}", severity="WARN")

    # ---- Summary & Leak/Drift Analyzer ----

    def write_summary(self, final=False):
        with self.io_lock:
            reqs = list(self.req_records)
            tels = list(self.tel_records)
            evts = list(self.events)

        elapsed = self.elapsed_s()
        elapsed_h = elapsed / 3600.0
        total_reqs = len(reqs)
        err_reqs = [r for r in reqs if r.get("error")]
        fail_reqs = [r for r in reqs if not r.get("check_ok")]
        loop_reqs = [r for r in reqs if r.get("loop_detected")]
        garb_reqs = [r for r in reqs if r.get("garbled")]
        tot_gen_toks = sum(r.get("gen_toks", 0) for r in reqs)
        tot_prompt_toks = sum(r.get("prompt_toks", 0) for r in reqs)

        # Telemetry trends (ignore first 60s warmup for leak regression if run >= 10 min)
        warmup_cut = 60.0 if elapsed >= 600.0 else 0.0
        steady_tels = [t for t in tels if t["elapsed_s"] >= warmup_cut and t.get("alive")]
        xs = [t["elapsed_s"] for t in steady_tels]

        def _series(key):
            vals = [t.get(key) for t in steady_tels if t.get(key) is not None]
            if not vals:
                return {"min": None, "max": None, "first": None, "last": None, "mean": None, "slope_per_hr": 0.0}
            slope = linear_slope_per_hour(xs, [t.get(key) for t in steady_tels])
            return {
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
                "first": round(vals[0], 2),
                "last": round(vals[-1], 2),
                "mean": round(sum(vals) / len(vals), 2),
                "slope_per_hr": round(slope, 3),
            }

        tel_stats = {
            "rss_mib":        _series("rss_mib"),
            "rss_anon_mib":   _series("rss_anon_mib"),
            "rss_file_mib":   _series("rss_file_mib"),
            "sysfs_vram_mib": _series("sysfs_vram_mib"),
            "sysfs_gtt_mib":  _series("sysfs_gtt_mib"),
            "fd_count":       _series("fd_count"),
            "threads":        _series("threads"),
            "kv_pages_used":  _series("kv_pages_used"),
            "gpu_temp_c":     _series("gpu_temp_c"),
            "gpu_power_w":    _series("gpu_power_w"),
            "gpu_sclk_mhz":   _series("gpu_sclk_mhz"),
            "health_ms":      _series("health_ms"),
        }

        # Per-scenario breakdown
        by_scen = defaultdict(list)
        for r in reqs:
            by_scen[r["scenario"]].append(r)

        scen_summary = {}
        for sc, items in sorted(by_scen.items()):
            tps_vals = [r["decode_tps"] for r in items if r["decode_tps"] > 0]
            ttft_vals = [r["ttft_ms"] for r in items if r["ttft_ms"] > 0]
            p99_vals = [r["p99_itl_ms"] for r in items if r["p99_itl_ms"] > 0]
            pps_vals = [r["prefill_pps"] for r in items if r["prefill_pps"] > 0]
            al_vals  = [r["spec_al"] for r in items if r["gen_toks"] > 0]
            agg_vals = [r["burst_agg_tps"] for r in items if r.get("burst_agg_tps")]
            # Drift: compare first half vs second half
            mid = len(tps_vals) // 2
            tps_drift_pct = 0.0
            if mid >= 2:
                h1 = sum(tps_vals[:mid]) / mid
                h2 = sum(tps_vals[mid:]) / (len(tps_vals) - mid)
                if h1 > 0:
                    tps_drift_pct = round(((h2 - h1) / h1) * 100.0, 2)
            scen_summary[sc] = {
                "count": len(items),
                "pass": sum(1 for r in items if r["check_ok"]),
                "errors": sum(1 for r in items if r.get("error")),
                "loops": sum(1 for r in items if r.get("loop_detected")),
                "avg_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
                "tps_drift_pct": tps_drift_pct,
                "avg_prefill_pps": round(sum(pps_vals) / len(pps_vals), 1) if pps_vals else 0.0,
                "p50_ttft_ms": round(percentile(ttft_vals, 0.50), 1),
                "p95_ttft_ms": round(percentile(ttft_vals, 0.95), 1),
                "max_ttft_ms": round(max(ttft_vals), 1) if ttft_vals else 0.0,
                "p99_itl_ms": round(percentile(p99_vals, 0.95), 1) if p99_vals else 0.0,
                "avg_al": round(sum(al_vals) / len(al_vals), 2) if al_vals else 0.0,
                "avg_burst_agg_tps": round(sum(agg_vals) / len(agg_vals), 1) if agg_vals else 0.0,
            }

        # Hourly buckets (for multi-hour trend detection)
        n_hours = max(1, int(math.ceil(elapsed / 3600.0)))
        hourly = []
        for h in range(n_hours):
            lo, hi = h * 3600.0, (h + 1) * 3600.0
            h_reqs = [r for r in reqs if lo <= r["elapsed_s"] < hi]
            h_tels = [t for t in tels if lo <= t["elapsed_s"] < hi and t.get("alive")]
            code_tps = [r["decode_tps"] for r in h_reqs if r["scenario"] == "single_code_greedy" and r["decode_tps"] > 0]
            all_tps  = [r["decode_tps"] for r in h_reqs if r["decode_tps"] > 0 and r["scenario"] != "chaos_client_abort"]
            need_pps = [r["prefill_pps"] for r in h_reqs if r["scenario"] == "long_ctx_needle" and r["prefill_pps"] > 0]
            rss_vals = [t["rss_mib"] for t in h_tels if t.get("rss_mib") is not None]
            vram_vals = [t["sysfs_vram_mib"] for t in h_tels if t.get("sysfs_vram_mib") is not None]
            fd_vals  = [t["fd_count"] for t in h_tels if t.get("fd_count") is not None]
            tmp_vals = [t["gpu_temp_c"] for t in h_tels if t.get("gpu_temp_c") is not None]
            pwr_vals = [t["gpu_power_w"] for t in h_tels if t.get("gpu_power_w") is not None]
            hourly.append({
                "hour": h + 1,
                "reqs": len(h_reqs),
                "fails": sum(1 for r in h_reqs if not r["check_ok"]),
                "errors": sum(1 for r in h_reqs if r.get("error")),
                "code_tps": round(sum(code_tps) / len(code_tps), 1) if code_tps else 0.0,
                "avg_tps": round(sum(all_tps) / len(all_tps), 1) if all_tps else 0.0,
                "needle_pps": round(sum(need_pps) / len(need_pps), 1) if need_pps else 0.0,
                "rss_mib_end": round(rss_vals[-1], 1) if rss_vals else None,
                "vram_mib_end": round(vram_vals[-1], 1) if vram_vals else None,
                "fd_max": max(fd_vals) if fd_vals else None,
                "temp_avg_c": round(sum(tmp_vals) / len(tmp_vals), 1) if tmp_vals else None,
                "pwr_avg_w": round(sum(pwr_vals) / len(pwr_vals), 1) if pwr_vals else None,
            })

        # Automated Anomaly & Actionable Findings
        findings = []
        status = "PASS"
        if self.crashes > 0:
            status = "FAIL"
            findings.append(f"[CRITICAL] Server crashed {self.crashes} time(s) during soak (restarts={self.restarts}). Inspect server.log & events.jsonl.")
        if len(err_reqs) > 0:
            status = "FAIL" if len(err_reqs) > max(2, int(total_reqs * 0.01)) else ("WARN" if status == "PASS" else status)
            findings.append(f"[ERROR] {len(err_reqs)}/{total_reqs} requests returned HTTP/socket errors or timeouts.")
        if len(loop_reqs) > 0 or len(garb_reqs) > 0:
            status = "WARN" if status == "PASS" else status
            findings.append(f"[QUALITY] Detected {len(loop_reqs)} repetition loop(s) and {len(garb_reqs)} garbled output(s).")
        if tel_stats["fd_count"]["last"] is not None and tel_stats["fd_count"]["first"] is not None:
            fd_delta = tel_stats["fd_count"]["last"] - tel_stats["fd_count"]["first"]
            if fd_delta >= 16 or (elapsed >= 600.0 and fd_delta >= 4 and tel_stats["fd_count"]["slope_per_hr"] >= 5.0):
                status = "FAIL"
                findings.append(f"[LEAK] Open FD count grew by +{fd_delta:.0f} ({tel_stats['fd_count']['first']:.0f} -> {tel_stats['fd_count']['last']:.0f}, slope={tel_stats['fd_count']['slope_per_hr']:+.2f}/hr) — likely socket leak on client aborts.")
        utf8_reqs = [r for r in reqs if r.get("utf8_repl", 0) > 0]
        if utf8_reqs:
            findings.append(f"[POLISH] {len(utf8_reqs)}/{total_reqs} streamed responses contained split-UTF-8 replacement chars (total={sum(r.get('utf8_repl', 0) for r in utf8_reqs)}) — SSE multi-byte UTF-8 buffering opportunity.")
        kv_leak_evts = [e for e in evts if e.get("kind") == "kv_page_leak_after_reset"]
        if kv_leak_evts:
            status = "WARN" if status == "PASS" else status
            findings.append(f"[KV-LEAK] {len(kv_leak_evts)} wildcard reset(*) left non-zero kv_pages_used ({kv_leak_evts[-1]['detail']}).")
        if tel_stats["rss_anon_mib"]["slope_per_hr"] >= 15.0 and elapsed >= 600.0:
            status = "WARN" if status == "PASS" else status
            findings.append(f"[MEMORY] Host Heap (RssAnon) upward trend: {tel_stats['rss_anon_mib']['slope_per_hr']:+.1f} MiB/hr ({tel_stats['rss_anon_mib']['first']} -> {tel_stats['rss_anon_mib']['last']} MiB). Potential heap leak!")
        if tel_stats["sysfs_vram_mib"]["slope_per_hr"] >= 64.0 and elapsed >= 600.0:
            status = "WARN" if status == "PASS" else status
            findings.append(f"[VRAM] GPU VRAM upward trend: {tel_stats['sysfs_vram_mib']['slope_per_hr']:+.1f} MiB/hr ({tel_stats['sysfs_vram_mib']['first']} -> {tel_stats['sysfs_vram_mib']['last']} MiB).")
        if self.health_fails > 0:
            status = "WARN" if status == "PASS" else status
            findings.append(f"[STALL] {self.health_fails} telemetry health poll(s) failed/timed out (max latency={tel_stats['health_ms']['max']} ms).")
        for sc, st in scen_summary.items():
            if st["count"] >= 4 and st["tps_drift_pct"] <= -8.0:
                status = "WARN" if status == "PASS" else status
                findings.append(f"[SLOWDOWN] Scenario `{sc}` decode speed drifted {st['tps_drift_pct']:+.1f}% between 1st and 2nd half (thermal or fragmentation check needed).")
            if st["count"] >= 2 and st["pass"] < st["count"]:
                findings.append(f"[CHECK] Scenario `{sc}` failed {st['count'] - st['pass']}/{st['count']} quality/schema/needle checks.")
        if not findings:
            findings.append("[OK] Zero crashes, zero FD/VRAM/RSS leaks, zero repetition loops, zero stalls, and stable throughput across the soak.")

        summary = {
            "status": status,
            "final": final,
            "started_utc": datetime.fromtimestamp(self.start_wall, timezone.utc).isoformat(),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(elapsed, 1),
            "elapsed_h": round(elapsed_h, 3),
            "target_duration_s": self.args.duration,
            "total_requests": total_reqs,
            "passed_requests": total_reqs - len(fail_reqs),
            "error_requests": len(err_reqs),
            "loop_requests": len(loop_reqs),
            "garbled_requests": len(garb_reqs),
            "total_prompt_tokens": tot_prompt_toks,
            "total_generated_tokens": tot_gen_toks,
            "crashes": self.crashes,
            "restarts": self.restarts,
            "health_fails": self.health_fails,
            "telemetry": tel_stats,
            "scenarios": scen_summary,
            "hourly": hourly,
            "findings": findings,
        }

        with open(self.sum_json, "w") as f:
            json.dump(summary, f, indent=2)

        # Render human-readable Markdown report
        md = []
        md.append(f"# jaikooo Overnight Soak Test Report — **{status}**")
        md.append("")
        md.append(f"- **State:** {'FINAL' if final else 'IN PROGRESS'} | **Duration:** `{elapsed:.1f} s` (`{elapsed_h:.2f} h` / target `{self.args.duration/3600.0:.2f} h`)")
        md.append(f"- **Started (UTC):** `{summary['started_utc']}` | **Updated (UTC):** `{summary['updated_utc']}`")
        md.append(f"- **Volume:** `{total_reqs}` requests (`{summary['passed_requests']}/{total_reqs}` passed, `{len(err_reqs)}` errors, `{len(loop_reqs)}` loops, `{len(garb_reqs)}` garbled) | `{tot_prompt_toks:,}` prompt toks | `{tot_gen_toks:,}` generated toks")
        md.append(f"- **Stability:** `{self.crashes}` crashes | `{self.restarts}` restarts | `{self.health_fails}` health timeouts")
        md.append(f"- **Artifacts:** `{self.out_dir}`")
        md.append("")
        md.append("## Automated Findings & Actionable Leads")
        for fn in findings:
            md.append(f"- {fn}")
        md.append("")
        md.append("## System & Silicon Telemetry (Leak & Thermal Audit)")
        md.append("")
        md.append("| Metric | First | Last | Min | Max | Mean | Slope (/hr) |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, label in [
            ("rss_mib", "Host RSS Total (MiB)"),
            ("rss_anon_mib", "Host Heap RssAnon (MiB)"),
            ("rss_file_mib", "File mmap RssFile (MiB)"),
            ("sysfs_vram_mib", "GPU VRAM Used (MiB)"),
            ("sysfs_gtt_mib", "GPU GTT Used (MiB)"),
            ("fd_count", "Open FDs"),
            ("threads", "OS Threads"),
            ("kv_pages_used", "Paged KV Pages Used"),
            ("gpu_temp_c", "GPU Temp (°C)"),
            ("gpu_power_w", "GPU Power (W)"),
            ("gpu_sclk_mhz", "GPU SCLK (MHz)"),
            ("health_ms", "Telemetry Poll (ms)"),
        ]:
            s = tel_stats[k]
            md.append(f"| {label} | {s['first']} | {s['last']} | {s['min']} | {s['max']} | {s['mean']} | {s['slope_per_hr']:+.3f} |")
        md.append("")
        md.append("## Per-Scenario Performance & Reliability")
        md.append("")
        md.append("| Scenario | Pass/Total | Errors | Loops | Avg Decode (tok/s) | Drift (%) | Prefill (pp/s) | p50/p95/Max TTFT (ms) | p95-of-p99 ITL (ms) | Avg AL | Burst Agg (tok/s) |")
        md.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sc, st in scen_summary.items():
            agg_s = f"{st['avg_burst_agg_tps']:.1f}" if st["avg_burst_agg_tps"] > 0 else "—"
            pps_s = f"{st['avg_prefill_pps']:.1f}" if st["avg_prefill_pps"] > 0 else "—"
            md.append(
                f"| `{sc}` | {st['pass']}/{st['count']} | {st['errors']} | {st['loops']} | "
                f"**{st['avg_tps']:.1f}** | {st['tps_drift_pct']:+.1f}% | {pps_s} | "
                f"{st['p50_ttft_ms']:.0f} / {st['p95_ttft_ms']:.0f} / {st['max_ttft_ms']:.0f} | "
                f"{st['p99_itl_ms']:.1f} | {st['avg_al']:.2f} | {agg_s} |"
            )
        md.append("")
        md.append("## Hour-by-Hour Drift Table")
        md.append("")
        md.append("| Hour | Reqs | Fails | Errors | Code tok/s | All tok/s | Needle pp/s | RSS End (MiB) | VRAM End (MiB) | Max FDs | Avg Temp (°C) | Avg Power (W) |")
        md.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for hb in hourly:
            md.append(
                f"| H{hb['hour']} | {hb['reqs']} | {hb['fails']} | {hb['errors']} | "
                f"{hb['code_tps']:.1f} | {hb['avg_tps']:.1f} | {hb['needle_pps']:.1f} | "
                f"{hb['rss_mib_end']} | {hb['vram_mib_end']} | {hb['fd_max']} | "
                f"{hb['temp_avg_c']} | {hb['pwr_avg_w']} |"
            )
        if fail_reqs:
            md.append("")
            md.append("## Sample Failed / Anomalous Requests (up to 15)")
            for r in fail_reqs[:15]:
                md.append(
                    f"- `seq={r['seq']}` `t={r['elapsed_s']}s` `{r['scenario']}` "
                    f"http={r['http_status']} err={r['error']!r} loop={r['loop_detected']} "
                    f"garbled={r['garbled']} utf8_repl={r.get('utf8_repl', 0)} note={r['check_note']!r} "
                    f"preview={r.get('preview', '')[:120]!r}"
                )
        md.append("")
        with open(self.sum_md, "w") as f:
            f.write("\n".join(md))

    def run(self):
        # Update benchmarks/results/soak_latest symlink when writing under benchmarks/results
        if "benchmarks/results" in os.path.abspath(self.out_dir):
            latest_link = os.path.join(os.path.dirname(self.out_dir), "soak_latest")
            try:
                if os.path.islink(latest_link) or os.path.exists(latest_link):
                    os.unlink(latest_link)
                os.symlink(self.out_dir, latest_link)
            except Exception:
                pass

        if not self.start_server():
            self.write_summary(final=True)
            return 2

        tel_thread = threading.Thread(target=self.telemetry_loop, daemon=True)
        tel_thread.start()

        # Warmup request (not counted as leak baseline)
        send_chat(self.args.port, {
            "model": "qwen4", "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 8, "temperature": 0.0, "stream": False,
            "enable_thinking": False, "session_id": "soak_warmup",
        }, timeout=60.0)
        self.log_event("soak_started", f"duration={self.args.duration}s sample_interval={self.args.sample_interval}s")

        cycle = 0
        last_ckpt = time.perf_counter()
        try:
            while self.elapsed_s() < self.args.duration and not self.stop_evt.is_set():
                if not self.ensure_alive():
                    self.log_event("soak_abort", "Exceeded max_restarts after server crashes", severity="CRITICAL")
                    break

                # Rotate through all 8 stress scenarios each cycle
                steps = [
                    self.run_single_code_greedy,
                    self.run_stochastic_spec,
                    self.run_json_schema_pda,
                    self.run_json_object_and_tools,
                    self.run_multi_turn_stateful,
                    self.run_long_context_needle,
                    self.run_multisession_burst,
                    self.run_chaos_abort_and_reset,
                ]
                for fn in steps:
                    if self.elapsed_s() >= self.args.duration or self.stop_evt.is_set():
                        break
                    if not self.ensure_alive():
                        break
                    fn(cycle)
                    # Periodic checkpoint every 5 minutes (or 30s on short dry runs)
                    ckpt_int = 30.0 if self.args.duration <= 300 else 300.0
                    if (time.perf_counter() - last_ckpt) >= ckpt_int:
                        self.write_summary(final=False)
                        last_ckpt = time.perf_counter()
                cycle += 1
                self.log_event("cycle_complete", f"cycle={cycle} reqs={self.req_seq} elapsed={self.elapsed_s():.1f}s")
        except KeyboardInterrupt:
            self.log_event("soak_interrupted", "Received SIGINT/SIGTERM", severity="WARN")
        finally:
            self.stop_evt.set()
            tel_thread.join(timeout=5.0)
            self.write_summary(final=True)
            self.stop_server()
            with open(os.path.join(self.out_dir, "DONE"), "w") as f:
                f.write(json.dumps({
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_s": round(self.elapsed_s(), 1),
                    "out_dir": self.out_dir,
                }) + "\n")
            self.log_event("soak_finished", f"summary={self.sum_md}")

        with open(self.sum_json) as f:
            st = json.load(f).get("status", "UNKNOWN")
        return 0 if st in ("PASS", "WARN") else 1


def main():
    p = argparse.ArgumentParser(description="jaikooo codified multi-hour soak test harness")
    p.add_argument("--duration", type=int, default=21600, help="Soak duration in seconds (default: 21600 = 6 hours)")
    p.add_argument("--sample-interval", type=float, default=15.0, help="Telemetry poll interval in seconds (default: 15)")
    p.add_argument("--port", type=int, default=18099, help="Local HTTP port for isolated soak server")
    p.add_argument("--ctx", type=int, default=65536, help="Context window tokens (default: 65536)")
    p.add_argument("--sessions", type=int, default=8, help="Concurrent continuous-batching sessions (default: 8)")
    p.add_argument("--kv-q8", action="store_true", help="Enable Q8_0 Paged KV")
    p.add_argument("--kv-q4", action="store_true", help="Enable Q4_0 Paged KV")
    p.add_argument("--max-restarts", type=int, default=2, help="Max server restarts on crash (default: 2)")
    p.add_argument("--bin", default=BIN_DEFAULT)
    p.add_argument("--model", default=MODEL_DEFAULT)
    p.add_argument("--draft", default=DRAFT_DEFAULT)
    p.add_argument("--out-dir", default="")
    args = p.parse_args()

    if not args.out_dir:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join(REPO_DEFAULT, "benchmarks", "results", f"soak_{ts}")

    harness = SoakHarness(args)

    def _sig_handler(signum, _frame):
        harness.stop_evt.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    sys.exit(harness.run())


if __name__ == "__main__":
    main()
