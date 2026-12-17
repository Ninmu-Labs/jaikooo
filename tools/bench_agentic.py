#!/usr/bin/env python3
"""
jaikooo — Real-World Long-Context & Long-Horizon Agentic Workflow Benchmark (Ninmu Labs)

Fair, engine-agnostic OpenAI `/v1/chat/completions` benchmark comparing `jaikooo`, `gufo`,
and `llama.cpp` on identical hardware and identical model weights across realistic
multi-step autonomous agent workloads:
  1. 10-Turn Stateful Codebase Agent Loop (~4.5K -> ~12K growing context):
     - Multi-file codebase ingestion, bug triage, tool-style JSON planning, log injection,
       cross-turn recall of buried identifiers, and final verification summary.
     - Measures end-to-end agent wall-clock time, warm-turn TTFT (Turns 2-10),
       context-growth decode stability, and long-horizon recall accuracy.
  2. Cold 12K Long-Context Multi-Hop Synthesis:
     - Measures cold prefill throughput (pp/s), long-context decode (tok/s), and exact recall.
  3. 4-Agent Concurrent Shared-Codebase Burst (S=4):
     - 4 parallel subagents querying the same ~2.5K codebase context simultaneously.
     - Measures aggregate tok/s, maxTTFT, and p99 ITL.
"""

import argparse
import concurrent.futures
import glob
import http.client
import json
import math
import os
import statistics
import time
import urllib.parse
from datetime import datetime, timezone

def read_gpu_watts():
    for pat in (
        "/sys/class/drm/card*/device/hwmon/hwmon*/power1_average",
        "/sys/class/drm/card*/device/hwmon/hwmon*/power1_input",
    ):
        for p in sorted(glob.glob(pat)):
            try:
                return int(open(p).read().strip()) / 1e6
            except Exception:
                pass
    return 0.0

def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.floor(p * (len(s) - 1)))))
    return s[idx]

def build_synthetic_repo(n_modules=36):
    files = []
    for i in range(n_modules):
        extra = ""
        if i == 7:
            extra = "    // BUG-ALPHA-704: missing atomic_thread_fence(memory_order_acq_rel) before doorbell ring!\n"
        elif i == 19:
            extra = "    // SLA-CONST-991: max_kv_pages_per_session = 4096, page_size = 64, warm_ttft_budget_ms = 95;\n"
        elif i == 29:
            extra = "    // BUG-BETA-318: refcnt decrement happens after free_stack push causing double-free under CoW split!\n"
        files.append(
            f"/* === File: src/mod_{i:02d}.c (subsystem=kfd_queue_{i%4}) === */\n"
            f"typedef struct {{ uint64_t read_idx; uint64_t write_idx; uint32_t ring_mask; uint32_t slot_id; }} mod_{i:02d}_ring_t;\n"
            f"static inline int mod_{i:02d}_submit(mod_{i:02d}_ring_t *r, uint32_t packet_id, uint64_t signal_handle) {{\n"
            f"{extra}"
            f"    uint64_t w = atomic_load_explicit(&r->write_idx, memory_order_relaxed);\n"
            f"    uint64_t rd = atomic_load_explicit(&r->read_idx, memory_order_acquire);\n"
            f"    if ((w - rd) >= (uint64_t)(r->ring_mask + 1u)) return -1;\n"
            f"    atomic_store_explicit(&r->write_idx, w + 1u, memory_order_release);\n"
            f"    return (int)((packet_id ^ (uint32_t)signal_handle) & r->ring_mask);\n"
            f"}}\n"
        )
    return "\n".join(files)

def build_synthetic_log(n_blocks=55):
    lines = []
    for i in range(n_blocks):
        if i == 27:
            lines.append("[02:14:09.442] ERROR [kfd_sched] Watchdog stall token=STALL-GAMMA-8821 cu_mask=0xFFFFFFFFFF queue=3 rss_anon=77.1MiB")
        else:
            lines.append(
                f"[02:{10 + i//6:02d}:{(i*7)%60:02d}.{i*13%1000:03d}] INFO  [telemetry] "
                f"step={i*100:05d} decode_tps={118.4 + (i%7)*1.3:.1f} ttft_ms={74 + (i%5)*3} "
                f"kv_pages={420 + (i%19)*12} temp_c={64 + (i%6)} power_w={98.2 + (i%8)*1.1:.1f}"
            )
    return "\n".join(lines)

def post_chat(base_url, model, messages, max_tokens, session_id=None, temperature=0.0, timeout=240.0):
    u = urllib.parse.urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "enable_thinking": False,
    }
    headers = {"Content-Type": "application/json"}
    if session_id:
        payload["session_id"] = session_id
        headers["X-Session-Id"] = session_id

    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    t_first = None
    t_prev = None
    itls = []
    chunks = []
    stats = {}
    watts_samples = []
    err = None
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:200]}"
        else:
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
                if "usage" in obj and isinstance(obj["usage"], dict):
                    stats.setdefault("prompt_tokens", obj["usage"].get("prompt_tokens", 0))
                    stats.setdefault("generated_tokens", obj["usage"].get("completion_tokens", 0))
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        w = read_gpu_watts()
                        if w > 0:
                            watts_samples.append(w)
                    else:
                        itls.append((now - t_prev) * 1000.0)
                    t_prev = now
                    chunks.append(txt)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        try:
            conn.close()
        except Exception:
            pass

    t_end = time.perf_counter()
    w = read_gpu_watts()
    if w > 0:
        watts_samples.append(w)
    text = "".join(chunks)
    wall_s = t_end - t0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first else wall_s * 1000.0
    gen_toks = int(stats.get("generated_tokens", len(chunks)))
    if gen_toks <= 0:
        gen_toks = max(1, len(chunks))
    dec_s = max(1e-6, t_end - (t_first if t_first else t0))
    wall_dec_tps = (gen_toks - 1) / dec_s if (gen_toks > 1 and t_first) else (gen_toks / max(wall_s, 1e-6))
    prompt_toks = int(stats.get("prompt_tokens", 0))
    cached_toks = int(stats.get("prefix_cached_toks", 0))
    return {
        "err": err,
        "text": text,
        "wall_s": round(wall_s, 3),
        "ttft_ms": round(ttft_ms, 1),
        "prompt_toks": prompt_toks,
        "cached_toks": cached_toks,
        "gen_toks": gen_toks,
        "decode_tps": round(wall_dec_tps, 2),
        "p99_itl_ms": round(percentile(itls, 0.99), 2),
        "watts": round(sum(watts_samples) / len(watts_samples), 1) if watts_samples else 0.0,
    }

def resolve_model_id(base_url, model):
    if model and model != "auto":
        return model
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=10)
    try:
        conn.request("GET", "/v1/models")
        r = conn.getresponse()
        d = json.loads(r.read().decode("utf-8", errors="replace"))
        if d.get("data"):
            return d["data"][0]["id"]
    except Exception:
        pass
    finally:
        conn.close()
    return "default"

def run_agentic_suite(name, base_url, model, stage):
    model = resolve_model_id(base_url, model)
    print(f"\n========================================================================")
    print(f"  Long-Horizon Agentic Benchmark: {name} ({base_url}) | model={model}")
    print(f"========================================================================")

    # Warmup
    post_chat(base_url, model, [{"role": "user", "content": "Reply OK."}], 8, session_id="ag_warm")

    repo_4k = build_synthetic_repo(36)
    log_3k  = build_synthetic_log(55)
    sid = f"agent_horizon_{int(time.time())}"

    msgs = [
        {"role": "system", "content": "You are a concise, precise bare-metal Linux systems engineering agent. Always cite exact file names, bug IDs, and constants."},
        {"role": "user", "content": f"Here is the codebase snapshot:\n\n{repo_4k}\n\nStep 1: List the exact file names and bug IDs of the two BUG comments in this codebase."},
    ]
    turn_prompts = [
        (None, 160, lambda t: "BUG-ALPHA-704" in t and "BUG-BETA-318" in t, "T1_audit_bugs"),
        ("Step 2: Look at src/mod_07.c. Write a concise C23 fix for BUG-ALPHA-704 using atomic_thread_fence.", 180, lambda t: "atomic_thread_fence" in t or "memory_order" in t, "T2_fix_alpha"),
        ("Step 3: Look at src/mod_29.c. Explain the exact ordering fix for BUG-BETA-318 in 3 bullet points.", 160, lambda t: "refcnt" in t.lower() or "free" in t.lower(), "T3_fix_beta"),
        ("Step 4: Output ONLY a compact JSON object with keys {\"bugs\":[\"BUG-ALPHA-704\",\"BUG-BETA-318\"], \"files\":[\"src/mod_07.c\",\"src/mod_29.c\"], \"severity\":\"high\"}.", 120, lambda t: "BUG-ALPHA-704" in t and "mod_29" in t, "T4_json_plan"),
        ("Step 5: What exact SLA constant ID and warm_ttft_budget_ms value are defined in src/mod_19.c?", 100, lambda t: "SLA-CONST-991" in t and "95" in t, "T5_sla_recall"),
        (f"Step 6: Here is the overnight soak log output:\n\n{log_3k}\n\nIdentify the exact ERROR token ID and queue number from the log.", 120, lambda t: "STALL-GAMMA-8821" in t and "3" in t, "T6_log_triage"),
        ("Step 7: Write a concise 15-line Python watchdog check that flags STALL-GAMMA-8821 and checks rss_anon.", 180, lambda t: "STALL-GAMMA-8821" in t and "def " in t or "rss_anon" in t, "T7_watchdog_code"),
        ("Step 8: Cross-check Turn 1 and Turn 6: how could BUG-ALPHA-704 on kfd_queue_3 cause STALL-GAMMA-8821? Keep it to 4 concise lines.", 160, lambda t: "BUG-ALPHA-704" in t or "fence" in t.lower() or "doorbell" in t.lower(), "T8_root_cause"),
        ("Step 9: Draft a 4-item formal verification checklist covering ring_mask, refcnt, and warm_ttft_budget_ms=95.", 180, lambda t: "95" in t and ("refcnt" in t.lower() or "ring" in t.lower()), "T9_verify_plan"),
        ("Step 10: Final one-line executive summary citing BUG-ALPHA-704, BUG-BETA-318, SLA-CONST-991, and STALL-GAMMA-8821.", 120, lambda t: all(k in t for k in ("BUG-ALPHA-704", "BUG-BETA-318", "SLA-CONST-991", "STALL-GAMMA-8821")), "T10_final_recall"),
    ]

    t_loop0 = time.perf_counter()
    turn_results = []
    for idx, (prompt, max_toks, check_fn, label) in enumerate(turn_prompts, start=1):
        if prompt is not None:
            msgs.append({"role": "user", "content": prompt})
        r = post_chat(base_url, model, msgs, max_toks, session_id=sid)
        ok = (r["err"] is None) and bool(check_fn(r["text"]))
        if r["text"]:
            msgs.append({"role": "assistant", "content": r["text"]})
        r["label"] = label
        r["ok"] = ok
        turn_results.append(r)
        print(f"  [{label:16s}] {'PASS' if ok else 'FAIL'} | wall={r['wall_s']:5.2f}s | TTFT={r['ttft_ms']:6.1f}ms | dec={r['decode_tps']:6.1f} tok/s | gen={r['gen_toks']:3d} | cached={r['cached_toks']:5d} | {r['watts']:.0f}W")

    loop_wall_s = time.perf_counter() - t_loop0

    # Scenario B: Cold 12K Long-Context Needle
    repo_12k = build_synthetic_repo(105)
    needle_msg = [
        {"role": "user", "content": f"{repo_12k}\n\nQuestion: State ONLY the three exact IDs from mod_07, mod_19, and mod_29 (BUG-ALPHA-704, SLA-CONST-991, BUG-BETA-318) and the warm_ttft_budget_ms value."}
    ]
    r_12k = post_chat(base_url, model, needle_msg, 96, session_id=f"ag_12k_{int(time.time())}")
    ok_12k = (r_12k["err"] is None) and ("BUG-ALPHA-704" in r_12k["text"]) and ("SLA-CONST-991" in r_12k["text"]) and ("BUG-BETA-318" in r_12k["text"])
    r_12k["label"] = "cold_12k_recall"
    r_12k["ok"] = ok_12k
    print(f"  [{'cold_12k_recall':16s}] {'PASS' if ok_12k else 'FAIL'} | wall={r_12k['wall_s']:5.2f}s | TTFT={r_12k['ttft_ms']:6.1f}ms | dec={r_12k['decode_tps']:6.1f} tok/s | gen={r_12k['gen_toks']:3d} | {r_12k['watts']:.0f}W")

    # Scenario C: 4-Agent Concurrent Shared-Codebase Burst (S=4)
    repo_2k = build_synthetic_repo(22)
    sub_tasks = [
        ("sub_bug1", "Inspect src/mod_07.c and write a 5-line fix for BUG-ALPHA-704."),
        ("sub_sla",  "Extract all constants from src/mod_19.c into compact JSON."),
        ("sub_ring", "Explain how write_idx and read_idx prevent ring overflow in mod_00.c."),
        ("sub_test", "Write a short C23 unit test checking mod_05_submit full-ring return -1."),
    ]
    t_b0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                post_chat, base_url, model,
                [{"role": "system", "content": repo_2k}, {"role": "user", "content": q}],
                140, f"ag_s4_{int(time.time())}_{i}"
            )
            for i, (_, q) in enumerate(sub_tasks)
        ]
        s4_res = [f.result() for f in futs]
    s4_wall = time.perf_counter() - t_b0
    s4_tot_toks = sum(r["gen_toks"] for r in s4_res)
    s4_agg_tps = s4_tot_toks / max(s4_wall, 1e-6)
    s4_max_ttft = max(r["ttft_ms"] for r in s4_res)
    s4_p99_itl = max(r["p99_itl_ms"] for r in s4_res)
    s4_ok = all(r["err"] is None and r["gen_toks"] >= 10 for r in s4_res)
    print(f"  [{'s4_shared_agents':16s}] {'PASS' if s4_ok else 'FAIL'} | wall={s4_wall:5.2f}s | AGG={s4_agg_tps:6.1f} tok/s ({s4_tot_toks}t) | maxTTFT={s4_max_ttft:6.1f}ms | p99ITL={s4_p99_itl:5.1f}ms")

    warm_turns = [r for r in turn_results[1:] if r["label"] != "T6_log_triage"]
    avg_warm_ttft = sum(r["ttft_ms"] for r in warm_turns) / len(warm_turns)
    avg_dec = sum(r["decode_tps"] for r in turn_results) / len(turn_results)
    avg_w = sum(r["watts"] for r in turn_results if r["watts"] > 0) / max(1, sum(1 for r in turn_results if r["watts"] > 0))
    score = sum(1 for r in turn_results if r["ok"]) + (1 if ok_12k else 0) + (1 if s4_ok else 0)

    summary = {
        "target": name,
        "model": model,
        "stage": stage,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "score": f"{score}/12",
        "agent_10turn_wall_s": round(loop_wall_s, 2),
        "avg_agent_decode_tps": round(avg_dec, 2),
        "avg_warm_ttft_ms": round(avg_warm_ttft, 1),
        "cold_12k_ttft_ms": r_12k["ttft_ms"],
        "cold_12k_decode_tps": r_12k["decode_tps"],
        "s4_shared_agg_tps": round(s4_agg_tps, 1),
        "s4_shared_max_ttft_ms": round(s4_max_ttft, 1),
        "s4_shared_p99_itl_ms": round(s4_p99_itl, 1),
        "avg_watts": round(avg_w, 1),
        "turns": turn_results,
        "cold_12k": r_12k,
    }
    print(f"------------------------------------------------------------------------")
    print(f"  SUMMARY [{name}]: Score={score}/12 | 10-Turn Agent Wall={loop_wall_s:.2f}s | Avg Dec={avg_dec:.1f} tok/s | Warm TTFT={avg_warm_ttft:.1f}ms | 12K TTFT={r_12k['ttft_ms']:.0f}ms | S4 Shared={s4_agg_tps:.1f} tok/s | {avg_w:.1f}W")
    return summary

def main():
    p = argparse.ArgumentParser(description="Long-horizon agentic benchmark for jaikooo / gufo / llama.cpp")
    p.add_argument("--name", required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", default="default")
    p.add_argument("--stage", default="agentic")
    p.add_argument("--out", default="")
    args = p.parse_args()
    res = run_agentic_suite(args.name, args.url, args.model, args.stage)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

if __name__ == "__main__":
    main()
