"""Run the real Qt tests and display-free CLI against isolated loopback fixtures."""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "Test <b>model</b>"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        obj = {"/health": {"status": "ok", "engine": self.server.engine},
               "/v1/models": {"data": [{"id": MODEL}]}}[self.path]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["stream"] and body["model"] == MODEL and not body["enable_thinking"]
        msgs = body["messages"]
        text = msgs[-1]["content"]
        if text == "again":
            assert [m["content"] for m in msgs] == ["hi", "Hi 🌱", "again"]
            reply = "continued"
        else:
            assert len(msgs) == 1
            if body["max_tokens"] == 32:
                assert body["temperature"] == 0 and body["seed"] == 1
                if "17 + 25" in text:
                    reply = self.server.arithmetic
                elif "Python" in text:
                    reply = self.server.code
                else:
                    assert body["response_format"] == {"type": "json_object"}
                    reply = self.server.json_reply
            else:
                reply = "partial" if text == "hold" else "Hi 🌱"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(obj):
            return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\r\n\r\n"

        for piece in ([reply] if text == "hold" else [reply[:1], reply[1:]]):
            data = event({"choices": [{"delta": {"content": piece}}]})
            split = data.index(b"\xf0") + 1 if b"\xf0" in data else 7
            self.wfile.write(data[:split])
            time.sleep(0.005)
            self.wfile.write(data[split:])
        if text == "hold":
            time.sleep(1)
            return
        key = "timings" if self.server.engine == "jaikooo-braid" else "jaikooo_stats"
        self.wfile.write(event({"choices": [{"delta": {}}], key: {"decode_tps": 52.5}}))
        if not self.server.truncate:
            self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.arithmetic, server.code = "42", "x * 2"
        server.engine, server.json_reply, server.truncate = "jaikooo", '{"ok":true}', False
        threading.Thread(target=server.serve_forever, daemon=True).start()
        os.environ["JAIKOOO_PORT"] = str(server.server_port)
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        subprocess.run([sys.argv[1]], check=True, timeout=30)

        def cli(code, count):
            run = subprocess.run([sys.argv[2], "--sanity"], capture_output=True, text=True, timeout=10)
            print(run.stdout, run.stderr)
            assert run.returncode == code and run.stdout.count("PASS") == count
            assert run.stdout.count("FAIL") == 4 - count
            assert run.stdout.count("TTFT") == run.stdout.count("52.5 tok/s") == 3

        cli(0, 4)
        server.engine = "jaikooo-braid"
        cli(0, 4)
        server.json_reply = '{"ok":true,"ok":true}'
        cli(1, 3)
        server.arithmetic, server.code = "142", "x * 2; print(1)"
        cli(1, 1)
        server.arithmetic, server.code, server.json_reply = "42", "x * 2", '{"ok":true}'
        server.truncate = True
        cli(1, 1)
        server.shutdown()
    failed = subprocess.run([sys.argv[2], "--sanity"], capture_output=True, text=True, timeout=8)
    assert failed.returncode == 1 and "FAIL" in failed.stdout and "offline" in failed.stdout
