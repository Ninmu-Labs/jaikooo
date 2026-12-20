"""Live regression test for jaikooo-nano OpenAI API, UTF-8 SSE streaming, tool calling, and KV/GDP prefix cache."""
import json
import sys
import time
from urllib.request import Request, urlopen

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11437"


def http_json(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(BASE + path, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def http_text(path):
    with urlopen(Request(BASE + path, method="GET"), timeout=30) as r:
        return r.read().decode("utf-8")


def chat_sse(body):
    req = Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=180) as r:
        events = []
        for raw in r:
            # Strict UTF-8 decode: fails immediately if multi-byte codepoints are split across SSE chunks!
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                p = line[6:]
                events.append("[DONE]" if p == "[DONE]" else json.loads(p))
        assert events[-1] == "[DONE]", f"missing [DONE]: {events[-2:]}"
        return events[:-1]


def main():
    health = http_json("/health")
    assert health["status"] == "ok" and health["engine"] == "jaikooo-nano", health
    models = http_json("/v1/models")
    model = models["data"][0]["id"]
    metrics = http_text("/metrics")
    assert "jaikooo_nano_requests_total" in metrics, metrics[:200]
    print(f"[1/5] /health, /v1/models & /metrics OK: {model} (ctx={health.get('max_ctx')}, mtp={health.get('mtp')})")

    # Reset KV and verify 0ms exact greedy retry KV/GDP hit + created + prompt_tokens_details
    rst = http_json("/v1/sessions/reset", {"session_id": "*"})
    assert rst.get("status") == "reset" and rst.get("reset") is True, rst
    retry_req = {
        "model": model,
        "messages": [
            {"role": "developer", "content": "Be concise. " + ("context " * 80)},
            {"role": "user", "content": [{"type": "text", "text": "Reply with "}, {"type": "text", "text": "exact word PONG."}]},
        ],
        "max_completion_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }
    r1 = http_json("/v1/chat/completions", retry_req)
    r2 = http_json("/v1/chat/completions", retry_req)
    assert isinstance(r1.get("created"), int) and isinstance(r2.get("created"), int)
    assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"], (r1, r2)
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] == r1["usage"]["prompt_tokens"], r2["usage"]
    assert r2["timings"]["prefill_ms"] < 25.0, r2["timings"]
    print(f"[2/5] 0ms exact greedy retry KV hit OK: {r2['usage']['prompt_tokens_details']['cached_tokens']}/{r2['usage']['prompt_tokens']} toks in {r2['timings']['prefill_ms']:.2f}ms")

    # Multi-byte UTF-8 SSE carry-buffer check (2-, 3-, and 4-byte codepoints)
    http_json("/v1/sessions/reset", {})
    evs_u8 = chat_sse({
        "model": model,
        "messages": [{"role": "user", "content": "Output this exact line with no extra words: alpha — beta → gamma ✓ 日本語 🚀"}],
        "max_completion_tokens": 64,
        "temperature": 0.0,
        "stream": True,
    })
    assert all("usage" not in e for e in evs_u8), "usage emitted despite stream_options omitted"
    u8_text = "".join(e["choices"][0]["delta"].get("content", "") for e in evs_u8 if e["choices"])
    assert "\ufffd" not in u8_text and "🚀" in u8_text and "日本語" in u8_text and "—" in u8_text, repr(u8_text)
    print(f"[3/5] UTF-8 SSE carry-buffer OK (0 replacement chars): {u8_text!r}")

    # Incremental SSE multi-KB tool call + Turn-2 compact JSON raw-args KV replay
    http_json("/v1/sessions/reset", {})
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]
    msgs = [
        {"role": "system", "content": "You are a coding assistant. Call the provided tools directly."},
        {"role": "user", "content": [{"type": "text", "text": "Use the write tool to create math_utils.py with add, sub, mul, div, factorial, gcd, lcm, and docstrings (~60 lines)."}]},
    ]
    t0 = time.monotonic()
    evs = chat_sse({
        "model": model,
        "messages": msgs,
        "tools": tools,
        "max_completion_tokens": 1536,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    dt1 = time.monotonic() - t0
    assert evs[-1]["choices"] == [] and "usage" in evs[-1] and isinstance(evs[-1]["created"], int), evs[-1]
    assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls", evs[-2]
    tc_id, tc_name, arg_parts, content_parts, tc_chunks = "", "", [], [], 0
    for e in evs[:-2]:
        delta = e["choices"][0]["delta"]
        txt = delta.get("content") or ""
        assert "[TOOL_CALLS]" not in txt and "[ARGS]" not in txt, f"control token leaked: {delta}"
        if txt:
            content_parts.append(txt)
        for tc in delta.get("tool_calls", []):
            tc_chunks += 1
            if "id" in tc:
                tc_id = tc["id"]
            fn = tc.get("function", {})
            if "name" in fn:
                tc_name = fn["name"]
            if "arguments" in fn:
                arg_parts.append(fn["arguments"])
    args_raw = "".join(arg_parts)
    args_obj = json.loads(args_raw)
    assert tc_id.startswith("call_nano_") and tc_name == "write", (tc_id, tc_name)
    assert args_obj["path"] == "math_utils.py" and len(args_obj["content"]) >= 500, args_obj
    assert tc_chunks >= 5, f"Expected incremental SSE tool_calls chunks, got {tc_chunks}"
    t1_prompt = evs[-1]["usage"]["prompt_tokens"]
    t1_comp = evs[-1]["usage"]["completion_tokens"]
    print(f"[4/5] Incremental SSE multi-KB write OK: {len(args_raw)}B across {tc_chunks} chunks in {dt1:.2f}s (prompt={t1_prompt}, comp={t1_comp})")

    # Turn 2: re-serialize with compact JS JSON.stringify (no spaces after ':' or ',') like Pi does!
    args_compact = json.dumps(args_obj, separators=(",", ":"))
    msgs.append({
        "role": "assistant",
        "content": "".join(content_parts) or None,
        "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": tc_name, "arguments": args_compact}}],
    })
    msgs.append({"role": "tool", "tool_call_id": tc_id, "content": "Successfully wrote math_utils.py"})
    r_t2 = http_json("/v1/chat/completions", {
        "model": model,
        "messages": msgs,
        "tools": tools,
        "max_completion_tokens": 128,
        "temperature": 0.0,
        "stream": False,
    })
    u2 = r_t2["usage"]
    cached2 = u2["prompt_tokens_details"]["cached_tokens"]
    # With raw-args replay cache, ALL generated tool-call tokens from Turn 1 MUST be cached too!
    expected_min = t1_prompt + t1_comp
    assert cached2 >= expected_min, f"Expected full Turn-1 generated tool-call KV reuse >= {expected_min}, got {u2}"
    print(f"[5/5] Multi-turn compact-JSON tool_calls KV reuse OK: cached={cached2}/{u2['prompt_tokens']} ({100.0*cached2/u2['prompt_tokens']:.1f}%), prefill={r_t2['timings']['prefill_ms']:.1f}ms, finish={r_t2['choices'][0]['finish_reason']}")
    print("ALL NANO OPENAI TOOL-CALL REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
