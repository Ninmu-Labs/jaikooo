#!/usr/bin/env python3
"""OpenAI API + Native ATEM Tool-Calling, Streaming SSE, UTF-8, & KV Prefix Reuse Test Suite for jaikooo-glimmer."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def http_req(base: str, method: str, path: str, body: dict | None = None, timeout: int = 120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="strict")


def sse_req(base: str, path: str, body: dict, timeout: int = 120):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    content_parts, reason_parts = [], []
    tcs: dict[int, dict] = {}
    finish_reason = None
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw in resp:
            line = raw.decode("utf-8", errors="strict").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content"):
                    content_parts.append(d["content"])
                if d.get("reasoning_content"):
                    reason_parts.append(d["reasoning_content"])
                for tc in d.get("tool_calls", []):
                    idx = tc.get("index", 0)
                    cur = tcs.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function", {})
                    if fn.get("name"):
                        cur["name"] += fn["name"]
                    if fn.get("arguments"):
                        cur["arguments"] += fn["arguments"]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
        "tool_calls": [tcs[k] for k in sorted(tcs)],
        "finish_reason": finish_reason,
        "usage": usage,
    }


def assert_no_leaks(text: str, label: str):
    bad = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<atem:", "</atem:", "\ufffd"]
    for b in bad:
        assert b not in text, f"{label}: leaked '{b}' in: {text!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:11438")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    # 1. Health, models, metrics, reset
    st, raw = http_req(base, "GET", "/health")
    assert st == 200 and json.loads(raw)["status"] == "ok", raw
    print("[PASS] GET /health:", raw)

    st, raw = http_req(base, "GET", "/v1/models")
    assert st == 200 and len(json.loads(raw)["data"]) >= 1
    model_id = json.loads(raw)["data"][0]["id"]
    print("[PASS] GET /v1/models:", model_id)

    st, raw = http_req(base, "POST", "/v1/sessions/reset")
    assert st == 200 and json.loads(raw)["reset"] is True
    print("[PASS] POST /v1/sessions/reset")

    # 2. Non-streaming chat + UTF-8 + reasoning/content routing
    st, raw = http_req(base, "POST", "/v1/chat/completions", {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Reply with exactly: Paris 🗼 café 日本語"},
        ],
        "max_tokens": 128,
        "temperature": 0.0,
    })
    assert st == 200
    r = json.loads(raw)
    msg = r["choices"][0]["message"]
    assert msg.get("content") and "Paris" in msg["content"], msg
    assert_no_leaks(msg["content"], "non-stream content")
    print(f"[PASS] Non-streaming chat + UTF-8: {msg['content']!r} ({r['timings']['decode_tps']} tok/s)")

    # 3. Streaming SSE + include_usage + UTF-8 carry
    res = sse_req(base, "/v1/chat/completions", {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "List 3 colors with emojis (🔴, 🟢, 🔵) in one short line."},
        ],
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    assert res["finish_reason"] in ("stop", "length"), res
    assert res["usage"] and res["usage"]["completion_tokens"] > 0, res
    assert_no_leaks(res["content"], "stream content")
    assert_no_leaks(res["reasoning"], "stream reasoning")
    print(f"[PASS] Streaming SSE + UTF-8 + usage: {res['content']!r} (tokens={res['usage']['completion_tokens']})")

    # 4. Native ATEM Tool Calling (schema-typed integer + string args) + Multi-turn KV Prefix Reuse
    http_req(base, "POST", "/v1/sessions/reset")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read lines from a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to file"},
                        "offset": {"type": "integer", "description": "1-based start line"},
                        "limit": {"type": "integer", "description": "Max lines to read"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]
    msgs = [
        {"role": "system", "content": "You are a coding assistant. Always use the provided tools when asked to read files."},
        {"role": "user", "content": "Read lines 1 to 20 of src/main.c using the read tool with offset=1 and limit=20."},
    ]
    t1 = sse_req(base, "/v1/chat/completions", {
        "model": model_id,
        "messages": msgs,
        "tools": tools,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    assert t1["finish_reason"] == "tool_calls", f"Expected tool_calls, got: {t1}"
    assert len(t1["tool_calls"]) >= 1, t1
    tc0 = t1["tool_calls"][0]
    assert tc0["name"] == "read", tc0
    parsed_args = json.loads(tc0["arguments"])
    assert parsed_args.get("path") == "src/main.c", parsed_args
    assert isinstance(parsed_args.get("offset"), int) and parsed_args["offset"] == 1, parsed_args
    assert isinstance(parsed_args.get("limit"), int) and parsed_args["limit"] == 20, parsed_args
    assert_no_leaks(t1["content"], "t1 content")
    print(f"[PASS] Turn 1 ATEM tool call (schema-typed int/str): {tc0['name']}({parsed_args})")

    # Turn 2: feed tool result back and verify KV prefix cache hit + final answer
    msgs.append({
        "role": "assistant",
        "content": t1["content"] or None,
        "reasoning_content": t1["reasoning"] or None,
        "tool_calls": [{
            "id": tc0["id"],
            "type": "function",
            "function": {"name": tc0["name"], "arguments": tc0["arguments"]},
        }],
    })
    msgs.append({
        "role": "tool",
        "tool_call_id": tc0["id"],
        "name": tc0["name"],
        "content": "int main(void) { return 42; }\n",
    })
    t2 = sse_req(base, "/v1/chat/completions", {
        "model": model_id,
        "messages": msgs,
        "tools": tools,
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    assert t2["finish_reason"] == "stop", t2
    assert "42" in t2["content"], t2
    cached = (t2["usage"] or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    prompt_t = (t2["usage"] or {}).get("prompt_tokens", 1)
    hit_pct = 100.0 * cached / max(1, prompt_t)
    assert cached > 100, f"Expected KV prefix cache hit > 100 tokens, got {cached}/{prompt_t}"
    assert_no_leaks(t2["content"], "t2 content")
    print(f"[PASS] Turn 2 tool result + KV prefix cache hit ({cached}/{prompt_t} = {hit_pct:.1f}%): {t2['content']!r}")

    # 5. Rolling SWA > 2048 Checkpoint Rollback + Exact Parity (client strips reasoning_content!)
    http_req(base, "POST", "/v1/sessions/reset")
    pad = " ".join(f"item_{i:04d}=val_{i*7 % 997}" for i in range(420))
    long_msgs = [
        {"role": "system", "content": "You are a precise assistant. Keep answers to one short sentence."},
        {"role": "user", "content": f"Reference table (memorize the code ZETA-8841 at the end): {pad} SECRET_CODE=ZETA-8841. Confirm you read it."},
    ]
    lt1 = sse_req(base, "/v1/chat/completions", {
        "model": model_id,
        "messages": long_msgs,
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    lt1_pt = (lt1["usage"] or {}).get("prompt_tokens", 0)
    assert lt1_pt > 2048, f"Expected > 2048 prompt tokens to cross SWA ring, got {lt1_pt}"
    # Deliberately OMIT reasoning_content on Turn 2 so prompt diverges at lt1_pt (< swa_hwm!)
    long_msgs.append({"role": "assistant", "content": lt1["content"]})
    long_msgs.append({"role": "user", "content": "What was the exact SECRET_CODE?"})
    lt2 = sse_req(base, "/v1/chat/completions", {
        "model": model_id,
        "messages": long_msgs,
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    lt2_cached = (lt2["usage"] or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    lt2_pt = (lt2["usage"] or {}).get("prompt_tokens", 1)
    lt2_hit = 100.0 * lt2_cached / max(1, lt2_pt)
    assert "ZETA-8841" in lt2["content"], f"Expected ZETA-8841 after SWA ckpt restore, got: {lt2}"
    assert lt2_cached >= lt1_pt - 8, f"Expected Turn-start SWA ckpt hit >= {lt1_pt - 8}, got {lt2_cached}/{lt2_pt}"
    # Compare against cold prefill of the exact same Turn 2 conversation (must be 100% identical!)
    http_req(base, "POST", "/v1/sessions/reset")
    lt2_cold = sse_req(base, "/v1/chat/completions", {
        "model": model_id,
        "messages": long_msgs,
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    assert lt2["content"] == lt2_cold["content"], (
        f"SWA checkpoint restore diverged from cold prefill!\n  ckpt: {lt2['content']!r}\n  cold: {lt2_cold['content']!r}"
    )
    print(f"[PASS] SWA > 2048 stripped-reasoning checkpoint rollback ({lt2_cached}/{lt2_pt} = {lt2_hit:.1f}% hit) + EXACT cold parity!")

    # 6. Multi-Session KV Pool check (when server launched with --sessions >= 2)
    st, raw = http_req(base, "GET", "/health")
    sessions = json.loads(raw).get("sessions", 1)
    if sessions >= 2:
        http_req(base, "POST", "/v1/sessions/reset")
        pad_a = " ".join(f"alpha_{i:03d}" for i in range(180))
        pad_b = " ".join(f"bravo_{i:03d}" for i in range(180))
        ma = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": f"Session A data: {pad_a} KEY_A=4109. Say OK."}]
        mb = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": f"Session B data: {pad_b} KEY_B=7723. Say OK."}]
        ra1 = sse_req(base, "/v1/chat/completions", {"model": model_id, "messages": ma, "max_tokens": 256, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}})
        rb1 = sse_req(base, "/v1/chat/completions", {"model": model_id, "messages": mb, "max_tokens": 256, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}})
        ma += [{"role": "assistant", "content": ra1["content"]}, {"role": "user", "content": "What is KEY_A?"}]
        mb += [{"role": "assistant", "content": rb1["content"]}, {"role": "user", "content": "What is KEY_B?"}]
        ra2 = sse_req(base, "/v1/chat/completions", {"model": model_id, "messages": ma, "max_tokens": 256, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}})
        rb2 = sse_req(base, "/v1/chat/completions", {"model": model_id, "messages": mb, "max_tokens": 256, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}})
        ca = (ra2["usage"] or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
        cb = (rb2["usage"] or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
        pa = (ra2["usage"] or {}).get("prompt_tokens", 1)
        pb = (rb2["usage"] or {}).get("prompt_tokens", 1)
        assert "4109" in ra2["content"] and "7723" in rb2["content"], (ra2, rb2)
        assert ca > 200 and cb > 200, f"Expected both interleaved sessions to keep KV hot, got A={ca}/{pa}, B={cb}/{pb}"
        print(f"[PASS] Multi-session KV pool (sessions={sessions}): interleaved A={ca}/{pa} ({100*ca/pa:.1f}%), B={cb}/{pb} ({100*cb/pb:.1f}%)!")

    # 7. Prometheus /metrics check
    st, raw = http_req(base, "GET", "/metrics")
    assert st == 200 and "jaikooo_glimmer_decode_tps" in raw and "jaikooo_glimmer_sessions" in raw
    print("[PASS] GET /metrics OK")
    print("\nALL JAIKOOO-GLIMMER OPENAI + ATEM TOOL TESTS PASSED!")


if __name__ == "__main__":
    main()
