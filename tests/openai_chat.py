"""Live smoke test for a local greedy Qwen4 server (optional base URL argument)."""
import json
import sys
from urllib.request import Request, urlopen

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11439"


def chat(content, history=(), **options):
    body = {"messages": [*history, {"role": "user", "content": content}], **options}
    request = Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "X-Session-Id": "openai-smoke"})
    with urlopen(request, timeout=90) as response:
        if options.get("stream"):
            events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
            assert events.pop() == b"[DONE]"
            return [json.loads(event) for event in events]
        return json.load(response)


def usage(response):
    u = response["usage"]
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    assert 0 <= u["prompt_tokens_details"]["cached_tokens"] <= u["prompt_tokens"]
    return u


parts = [{"type": "text", "text": "Reply with exactly "},
         {"text": 'the word "OK"', "type": "text"}]
reply = chat(parts, max_tokens=16)
assert reply["choices"][0]["message"]["content"].strip() == "OK", reply
plain = chat('Reply with exactly the word "OK"', max_tokens=16)
assert usage(reply)["prompt_tokens"] == usage(plain)["prompt_tokens"]
print("typed and plain prompts:", reply["choices"][0]["message"]["content"], usage(reply))

history = [{"role": "user", "content": parts}, plain["choices"][0]["message"]]
events = chat("Repeat your answer.", history=history, stream=True,
              stream_options={"include_usage": True}, max_completion_tokens=16)
assert events[-2]["choices"][0]["finish_reason"] == "stop"
assert events[-1]["choices"] == [] and isinstance(events[-1]["created"], int)
print("final SSE event:", events[-1])
assert usage(events[-1])["prompt_tokens_details"]["cached_tokens"] > 0

long_prompt = "List every integer from one to one hundred."
short = chat(long_prompt, max_tokens=32, max_completion_tokens=2)
assert short["choices"][0]["finish_reason"] == "length" and usage(short)["completion_tokens"] == 2
events = chat(long_prompt, stream=True, max_completion_tokens=2)
assert events[-1]["choices"][0]["finish_reason"] == "length"
assert all("usage" not in event for event in events)
print("two-token JSON and SSE finish reasons: length", usage(short))
