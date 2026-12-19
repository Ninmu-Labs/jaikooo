"""Live regression test for jaikooo-braid OpenAI tool calling (DSML), SSE streaming, and rolling KV prefix cache."""
import json
import sys
import time
from urllib.request import Request, urlopen

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11435"


def http_json(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(BASE + path, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def chat_sse(body):
    req = Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=180) as r:
        events = []
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("data: "):
                p = line[6:]
                events.append("[DONE]" if p == "[DONE]" else json.loads(p))
        assert events[-1] == "[DONE]", f"missing [DONE]: {events[-2:]}"
        return events[:-1]


def main():
    health = http_json("/health")
    assert health["status"] == "ok" and health["engine"] == "jaikooo-braid", health
    models = http_json("/v1/models")
    model = models["data"][0]["id"]
    print(f"[1/4] /health & /v1/models OK: {model} (ctx={health.get('max_ctx')}, dspark={health.get('dspark')})")

    # Reset KV and verify exact 0ms retry KV cache hit
    assert http_json("/v1/sessions/reset", {"session_id": "*"})["status"] == "reset"
    retry_req = {
        "model": model,
        "messages": [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": [{"type": "text", "text": "Reply with "}, {"type": "text", "text": "exact word PONG."}]},
        ],
        "max_completion_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }
    r1 = http_json("/v1/chat/completions", retry_req)
    r2 = http_json("/v1/chat/completions", retry_req)
    assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"], (r1, r2)
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] == r1["usage"]["prompt_tokens"], r2["usage"]
    assert r2["timings"]["prefill_ms"] < 100.0, r2["timings"]
    print(f"[2/4] Exact retry KV hit OK: {r2['usage']['prompt_tokens_details']['cached_tokens']}/{r2['usage']['prompt_tokens']} toks in {r2['timings']['prefill_ms']}ms")

    # Reset KV and test incremental SSE multi-KB DSML tool call + Turn-2 KV prefix reuse
    assert http_json("/v1/sessions/reset", {"session_id": "*"})["status"] == "reset"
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
    assert evs[-1]["choices"] == [] and "usage" in evs[-1], evs[-1]
    assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls", evs[-2]
    tc_id, tc_name, arg_parts, tc_chunks = "", "", [], 0
    for e in evs[:-2]:
        delta = e["choices"][0]["delta"]
        assert "｜DSML｜" not in (delta.get("content") or ""), f"DSML leaked into content: {delta}"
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
    assert tc_id.startswith("call_braid_") and tc_name == "write", (tc_id, tc_name)
    assert args_obj["path"] == "math_utils.py" and len(args_obj["content"]) >= 800, args_obj
    assert tc_chunks >= 5, f"Expected incremental streaming tool_calls chunks, got {tc_chunks}"
    print(f"[3/4] Incremental SSE multi-KB write OK: {len(args_raw)}B across {tc_chunks} chunks in {dt1:.1f}s")

    # Turn 2: re-serialize assistant.tool_calls + role="tool" and verify KV prefix hit
    msgs.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": tc_name, "arguments": args_raw}}],
    })
    msgs.append({"role": "tool", "tool_call_id": tc_id, "content": "Successfully wrote math_utils.py"})
    r_t2 = http_json("/v1/chat/completions", {
        "model": model,
        "messages": msgs,
        "tools": tools,
        "max_completion_tokens": 256,
        "temperature": 0.0,
        "stream": False,
    })
    u2 = r_t2["usage"]
    cached2 = u2["prompt_tokens_details"]["cached_tokens"]
    assert cached2 >= evs[-1]["usage"]["prompt_tokens"], f"Expected KV reuse >= Turn 1 prompt, got {u2}"
    print(f"[4/4] Multi-turn tool_calls KV reuse OK: cached={cached2}/{u2['prompt_tokens']} ({100.0*cached2/u2['prompt_tokens']:.1f}%), finish={r_t2['choices'][0]['finish_reason']}")
    print("ALL BRAID OPENAI TOOL-CALL REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
