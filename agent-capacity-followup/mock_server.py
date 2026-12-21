"""Mock llama-server (OpenAI-compatible, streaming) for CPU-only mechanics tests. NOT a model.

It runs the same whitelisted tools through the real harness code, has a real slot semaphore (queueing),
per-token pacing, timings in the final chunk, /health /props /slots /telemetry, and deterministic failure
injection (MOCK_FAIL_EVERY=N: seeds divisible by N fail with modes rotating wrong, http500, length, notool, loop).
"""
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import build  # noqa: E402

SLOTS = int(os.environ.get("MOCK_SLOTS", "1"))
TOK_MS = float(os.environ.get("MOCK_TOK_MS", "5"))
PREFILL_MS_PER_1K = float(os.environ.get("MOCK_PREFILL_MS_PER_1K", "20"))
FAIL_EVERY = int(os.environ.get("MOCK_FAIL_EVERY", "0"))
MODES = ["wrong", "http500", "length", "notool", "loop"]
SEM = threading.BoundedSemaphore(SLOTS)
_lock = threading.Lock()
ACTIVE = [0]
MEM_BASE = float(os.environ.get("MOCK_MEM_BASE_MIB", "22000"))
MEM_TOTAL = float(os.environ.get("MOCK_MEM_TOTAL_MIB", "32607"))


def mode_for(seed):
    if FAIL_EVERY and seed % FAIL_EVERY == 0:
        return MODES[(seed // FAIL_EVERY) % len(MODES)]
    return None


def parse_task(messages):
    user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    m = re.search(r"TASK_ID: ([a-z_]+):(\d+)", user)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def plan_turn(messages, fam, seed):
    """Return ('tool', name, args) | ('text', str) | ('error', code) | ('length', partial)."""
    turn = sum(1 for m in messages if m.get("role") == "assistant")
    mode = mode_for(seed)
    files, out, expected, _ = build(fam, seed)
    if mode == "http500" and turn == 1:
        return ("error", 500)
    if mode == "length" and turn == 1:
        return ("length", "partial")
    if mode == "notool":
        return ("text", "I would read the files and write the output now.")
    if mode == "loop":
        return ("tool", "list_dir", {"path": "."})
    if turn == 0:
        return ("tool", "list_dir", {"path": "."})
    if turn == 1:
        return ("tool", "read_file", {"path": sorted(files)[0]})
    if turn == 2:
        content = expected + ("X" if mode == "wrong" else "")
        return ("tool", "write_file", {"path": out, "content": content})
    return ("tool", "finish", {"summary": "done"})


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):  # noqa: A002
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path == "/props":
            return self._json(200, {"total_slots": SLOTS, "n_ctx": 32768 * SLOTS})
        if self.path == "/slots":
            return self._json(200, [{"id": i, "is_processing": False} for i in range(SLOTS)])
        if self.path == "/telemetry":
            with _lock:
                act = ACTIVE[0]
            return self._json(200, {"power_w": 60 + 40 * act, "mem_mib": MEM_BASE + 500 * SLOTS,
                                    "mem_total_mib": MEM_TOTAL, "util": 100 * act / max(1, SLOTS), "temp": 50})
        return self._json(404, {"error": "not found"})

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        messages = body.get("messages", [])
        parsed = parse_task(messages)
        with SEM:  # queue wait happens here, like a busy llama-server slot
            with _lock:
                ACTIVE[0] += 1
            try:
                self._respond(messages, parsed)
            finally:
                with _lock:
                    ACTIVE[0] -= 1

    def _respond(self, messages, parsed):
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        time.sleep(PREFILL_MS_PER_1K * prompt_chars / 1000.0 / 1000.0)
        if parsed is None:
            plan = ("text", "A GPU runs many threads in parallel, which suits matrix maths.")
        else:
            plan = plan_turn(messages, parsed[0], parsed[1])
        if plan[0] == "error":
            return self._json(500, {"error": {"message": "Context size has been exceeded.", "code": 500}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        t0 = time.time()
        if plan[0] == "tool":
            _, name, args = plan
            args_s = json.dumps(args)
            self._sse({"choices": [{"index": 0, "delta": {"reasoning_content": None}, "finish_reason": None}]})
            self._sse({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": f"call_{time.time_ns()}",
                        "function": {"name": name, "arguments": ""}}]}, "finish_reason": None}]})
            for i in range(0, len(args_s), 24):
                time.sleep(TOK_MS * 6 / 1000.0)
                self._sse({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args_s[i:i + 24]}}]},
                                        "finish_reason": None}]})
            finish, text = "tool_calls", ""
            n_tok = max(1, len(args_s) // 4)
        else:
            text = plan[1] if plan[0] == "text" else plan[1]
            words = text.split(" ")
            for w in words:
                time.sleep(TOK_MS / 1000.0)
                self._sse({"choices": [{"index": 0, "delta": {"content": w + " "}, "finish_reason": None}]})
            finish = "length" if plan[0] == "length" else "stop"
            n_tok = len(words)
        dt = time.time() - t0
        self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "timings": {"prompt_n": prompt_chars // 4, "prompt_ms": round(PREFILL_MS_PER_1K * prompt_chars / 1000.0, 2),
                               "predicted_n": n_tok, "predicted_ms": round(dt * 1000, 2)}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    port = int(os.environ.get("MOCK_PORT", sys.argv[1] if len(sys.argv) > 1 else "8391"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"mock listening 127.0.0.1:{port} slots={SLOTS} fail_every={FAIL_EVERY}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
