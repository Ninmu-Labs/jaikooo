import concurrent.futures, http.client, json, os, subprocess, sys, time

REPO  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.expanduser("~/models/qwen4/Qwen4-35B-A3B-strix-halo-lossless.jko")
DRAFT = os.path.expanduser("~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")
PORT  = 18088

PROMPTS_4 = [
    ("code1", "Write a complete, clean C23 implementation of a lock-free SPSC ring buffer with memory ordering comments and a small test main().", 192),
    ("code2", "Write a fast C23 radix sort for uint64_t arrays using 256-bucket passes and a benchmark harness in main().", 192),
    ("json1", 'Generate a valid JSON array of 10 European capital cities with keys "city", "country", "population_millions", "river", and "founded_year". Output ONLY raw JSON.', 192),
    ("prose1", "Explain in detail how AMD RDNA 3.5 wave32 execution, LDS banking, and MALL caching interact for quantized MoE LLM inference.", 192),
]

PROMPTS_8 = PROMPTS_4 + [
    ("code3", "Implement a compact C23 Robin Hood hash table for 64-bit keys and values with linear probing and deletion.", 192),
    ("json2", 'Generate a valid JSON array of 10 chemical elements with keys "symbol", "name", "atomic_number", "group", and "phase". Output ONLY raw JSON.', 192),
    ("code4", "Write a C23 SIMD-friendly CRC32C implementation with slicing-by-8 and a self-test in main().", 192),
    ("prose2", "Explain how Linux io_uring submission and completion rings avoid syscall overhead in high-throughput network servers.", 192),
]

SHARED_SYS = (
    "You are an expert Linux systems engineer at Ninmu Labs specializing in AMD Strix Halo gfx1151, "
    "bare-metal HSA/KFD AQL queues, lock-free concurrency, C23 memory models, and quantized MoE inference. "
) * 18

def run_client(name, prompt, max_tokens, sid, sys_msg=None):
    msgs = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": prompt})
    body = json.dumps({
        "model": "qwen4",
        "messages": msgs,
        "max_tokens": max_tokens,
        "stream": True,
        "enable_thinking": False,
        "session_id": sid,
    }).encode("utf-8")

    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status}"

    t_first = None
    t_prev = None
    itls = []
    n_tok = 0
    stats = {}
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
        ch = obj.get("choices", [{}])[0]
        delta = ch.get("delta", {}).get("content", "")
        if delta:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            else:
                itls.append((now - t_prev) * 1000.0)
            t_prev = now
            n_tok += 1
    conn.close()
    t_end = time.perf_counter()
    gen_toks = stats.get("generated_tokens", n_tok)
    ttft_ms = ((t_first - t0) * 1000.0) if t_first else ((t_end - t0) * 1000.0)
    wall_s = t_end - t0
    itls.sort()
    p99_itl = itls[int(len(itls) * 0.99)] if itls else 0.0
    return {
        "name": name, "toks": gen_toks, "wall_s": wall_s,
        "tps": gen_toks / wall_s if wall_s > 0 else 0.0,
        "ttft_ms": ttft_ms, "p99_itl_ms": p99_itl,
        "cached": stats.get("prefix_cached_toks", 0),
        "al": stats.get("spec_al", 1.0),
    }

def bench_wave(prompts, tag, sys_msg=None):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = [
            ex.submit(run_client, nm, pr, nt, f"{tag}_{i}", sys_msg)
            for i, (nm, pr, nt) in enumerate(prompts)
        ]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_toks = sum(r["toks"] for r in results)
    agg_tps = tot_toks / wall if wall > 0 else 0.0
    max_ttft = max(r["ttft_ms"] for r in results)
    p99_itl = max(r["p99_itl_ms"] for r in results)
    avg_al = sum(r["al"] for r in results) / len(results)
    print(f"  [{tag:10s}] S={len(prompts)} | AGG={agg_tps:6.1f} tok/s ({tot_toks} toks in {wall:.2f}s) | maxTTFT={max_ttft:6.1f}ms | p99ITL={p99_itl:5.1f}ms | avgAL={avg_al:.2f}")
    for r in results:
        print(f"    - {r['name']:7s}: {r['tps']:5.1f} tok/s ({r['toks']:3d} toks) | TTFT={r['ttft_ms']:6.1f}ms | p99ITL={r['p99_itl_ms']:5.1f}ms | cached={r['cached']:4d} | AL={r['al']:.2f}")
    return agg_tps, max_ttft, p99_itl

def wait_ready():
    for _ in range(120):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            conn.request("GET", "/health")
            r = conn.getresponse()
            conn.close()
            if r.status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False

def main():
    lbl = sys.argv[1] if len(sys.argv) > 1 else "C0_serial"
    max_s = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    extra_env = os.environ.copy()
    for a in sys.argv[3:]:
        if "=" in a:
            k, v = a.split("=", 1)
            extra_env[k] = v

    cmd = [
        os.path.join(REPO, "build/jaikooo"), "serve",
        "-m", MODEL, "--draft", DRAFT,
        "--port", str(PORT), "--sessions", str(max_s), "--ctx", "32768",
    ]
    srv = subprocess.Popen(cmd, env=extra_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        if not wait_ready():
            print("Server failed to start!")
            out, err = srv.communicate(timeout=2)
            print(out[-500:], err[-500:])
            return
        print(f"=== [{lbl}] max_sessions={max_s} ===")
        bench_wave([PROMPTS_4[0]], "S1_code")
        bench_wave(PROMPTS_4, "S4_mix")
        if max_s >= 8:
            bench_wave(PROMPTS_8, "S8_mix")
        if extra_env.get("BENCH_SHARED_PREFIX") == "1":
            bench_wave([("prime", "Reply OK.", 8)], "C10_prime", sys_msg=SHARED_SYS)
            bench_wave(PROMPTS_4, "C10_cow4", sys_msg=SHARED_SYS)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()

if __name__ == "__main__":
    main()
