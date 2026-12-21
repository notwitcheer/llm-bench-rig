"""Tests for chat.py (stdlib only). Run: python3 test_chat.py   (CHAT_TEST_FULL=1 adds the 60 s mock window run)

Mock servers come from the pilot's agent-capacity directory and are only started, never edited. Bytecode writing
is disabled so no __pycache__ lands in the pilot or in this folder.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PILOT = HERE  # test the exact standalone mocks that ship with the follow-up
sys.path.insert(0, str(HERE))

import chat  # noqa: E402

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
MOCK_CONTENT_MARK = "A GPU runs many threads"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------ in-process fake server (failure modes)

class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # noqa: A002
        pass

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/props":
            return self._send_json(200, {"total_slots": 2, "model_path": "/models/test.gguf"})
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        srv = self.server
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        with srv.lock:
            srv.bodies.append(body)
            srv.inflight += 1
            srv.max_inflight = max(srv.max_inflight, srv.inflight)
        try:
            self._respond(srv.mode, body)
        except OSError:
            pass
        finally:
            with srv.lock:
                srv.inflight -= 1

    def _sse(self, frames):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for f in frames:
            self.wfile.write(f)
            self.wfile.flush()

    def _respond(self, mode, body):
        srv = self.server
        if srv.delay:
            time.sleep(srv.delay)
        if mode == "stall":
            time.sleep(srv.stall_s)
        if mode == "http500":
            return self._send_json(500, {"error": "boom"})
        content = [b'data: {"choices":[{"index":0,"delta":{"content":"Alpha "},"finish_reason":null}]}\n\n',
                   b'data: {"choices":[{"index":0,"delta":{"content":"beta gamma."},"finish_reason":null}]}\n\n']
        finish = b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        done = b"data: [DONE]\n\n"
        reasoning = b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"hmm"},"finish_reason":null}]}\n\n'
        frames = {
            "ok": content + [finish, done],
            "stall": content + [finish, done],
            "delay": content + [finish, done],
            "reasoning_first": [reasoning] + content + [finish, done],
            "no_done": content + [finish],
            "no_finish": content + [done],
            "empty": [finish, done],
            "error_chunk": [b'data: {"error":{"message":"x"}}\n\n'],
            "bad_json": [b"data: {nope\n\n"],
        }[mode]
        self._sse(frames)


class FakeServer:
    def __init__(self, mode="ok", delay=0.0, stall_s=3.0):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.srv.daemon_threads = True
        self.srv.mode = mode
        self.srv.delay = delay
        self.srv.stall_s = stall_s
        self.srv.bodies = []
        self.srv.lock = threading.Lock()
        self.srv.inflight = 0
        self.srv.max_inflight = 0
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    @property
    def bodies(self):
        return self.srv.bodies

    @property
    def max_inflight(self):
        return self.srv.max_inflight

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


# ------------------------------------------------------------ subprocess mock (pilot mock_server.py)

class MockProc:
    def __init__(self, slots=2, via_fake_launcher=False):
        self.port = free_port()
        self.state = tempfile.mkdtemp(prefix="chat-test-state-")
        env = dict(ENV, MOCK_SLOTS=str(slots), MOCK_PORT=str(self.port), FAKE_STATE=self.state)
        if via_fake_launcher:
            cmd = [sys.executable, str(PILOT / "tests" / "fakes" / "fake_llama_server.py"), "--port", str(self.port),
                   "--parallel", str(slots), "--alias", "qwen4-9e0", "--no-kv-unified", "--slots", "-c", "32768",
                   "--reasoning-budget", "0", "--spec-type", "draft-mtp"]
        else:
            cmd = [sys.executable, str(PILOT / "mock_server.py"), str(self.port)]
        self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(0.1)
        self.close()
        raise RuntimeError("mock server did not start")

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        shutil.rmtree(self.state, ignore_errors=True)


def run_cli(args, timeout=120):
    return subprocess.run([sys.executable, str(HERE / "chat.py"), *args], env=ENV, capture_output=True, text=True,
                          timeout=timeout)


# ------------------------------------------------------------ tests

class ParseTests(unittest.TestCase):
    def test_valid_urls(self):
        self.assertEqual(chat.parse_base_url("http://127.0.0.1:8090"), ("http", "127.0.0.1", 8090))
        self.assertEqual(chat.parse_base_url("http://localhost/"), ("http", "localhost", 80))
        self.assertEqual(chat.parse_base_url("https://example.invalid:9443"), ("https", "example.invalid", 9443))

    def test_rejects_credentials_path_query_scheme(self):
        for bad in ["http://user:pw@127.0.0.1:1", "http://127.0.0.1:1/v1", "http://127.0.0.1:1?x=1",
                    "ftp://127.0.0.1:1", "http://:1", "http://127.0.0.1:notaport"]:
            with self.assertRaises(chat.ConfigError, msg=bad):
                chat.parse_base_url(bad)

    def test_payload_is_fixed(self):
        p = chat.build_payload("qwen4-9e0", "Ref abc-00000. hi")
        self.assertEqual(p["max_tokens"], 16)
        self.assertIs(p["stream"], True)
        self.assertIs(p["cache_prompt"], False)
        self.assertEqual(p["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((p["temperature"], p["seed"], p["model"]), (0, 1234, "qwen4-9e0"))
        self.assertEqual(len(p["messages"]), 1)
        self.assertEqual(p["messages"][0]["role"], "user")

    def test_fixed_rules(self):
        self.assertEqual(chat.INTERVAL_S, 2.0)
        self.assertEqual(chat.REQUEST_TIMEOUT_S, 8.0)
        self.assertEqual(chat.WINDOW_S, 60.0)
        self.assertEqual(chat.MAX_TOKENS, 16)


class PromptTests(unittest.TestCase):
    def test_nonce_is_early_and_prompts_unique(self):
        nonce = chat.make_nonce()
        prompts = [chat.make_prompt(nonce, n) for n in range(500)]
        self.assertEqual(len(set(prompts)), 500)
        for p in prompts[:5]:
            self.assertTrue(p.startswith(f"Ref {nonce}-"), p)
            self.assertLess(p.index(nonce), 10)
            self.assertLess(len(p), 120)
        self.assertNotEqual(chat.make_nonce(), chat.make_nonce())

    def test_prompts_vary_by_topic(self):
        nonce = "0" * 12
        topics = {chat.make_prompt(nonce, n).split("the ")[1].split(" is")[0] for n in range(len(chat.TOPICS))}
        self.assertEqual(len(topics), len(chat.TOPICS))

    def test_bad_nonce_rejected(self):
        with self.assertRaises(ValueError):
            chat.make_prompt("zz-not-hex", 0)


class SseTests(unittest.TestCase):
    def _run(self, text_lines, clock=None):
        lines = [t.encode() + b"\n" for t in text_lines]
        return chat.consume_sse(lines, clock=clock or (lambda: 123.0))

    def test_ok_stream(self):
        st = self._run(['data: {"choices":[{"delta":{"content":"Hi"}}]}', 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}', "data: [DONE]"])
        self.assertIsNone(st["error"])
        self.assertEqual((st["chars"], st["finish"], st["done"]), (2, "stop", True))
        self.assertEqual(st["t_first"], 123.0)

    def test_first_content_not_reasoning(self):
        ticks = iter([1.0, 2.0])
        clock = lambda: next(ticks)  # noqa: E731
        st = self._run(['data: {"choices":[{"delta":{"reasoning_content":"x"}}]}',
                        'data: {"choices":[{"delta":{"content":"A"}}]}',
                        'data: {"choices":[{"delta":{"content":"B"}}]}',
                        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}', "data: [DONE]"], clock=clock)
        self.assertIsNone(st["error"])
        self.assertEqual(st["t_first"], 1.0)
        self.assertEqual(st["chars"], 2)

    def test_error_codes(self):
        fin = 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'
        cases = {
            "sse_unterminated": ['data: {"choices":[{"delta":{"content":"A"}}]}', fin],
            "no_finish_reason": ['data: {"choices":[{"delta":{"content":"A"}}]}', "data: [DONE]"],
            "empty_content": [fin, "data: [DONE]"],
            "stream_error": ['data: {"error":{"message":"x"}}'],
            "sse_bad_json": ["data: {nope"],
            "sse_unterminated_empty": [],
        }
        for code, lines in cases.items():
            st = self._run(lines)
            want = "sse_unterminated" if code == "sse_unterminated_empty" else code
            self.assertEqual(st["error"], want, code)

    def test_non_dict_chunk_is_bad_json(self):
        self.assertEqual(self._run(["data: [1,2]"])["error"], "sse_bad_json")

    def test_tool_or_reasoning_only_is_empty_content(self):
        st = self._run(['data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}',
                        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}', "data: [DONE]"])
        self.assertEqual(st["error"], "empty_content")

    def test_non_string_content_ignored(self):
        st = self._run(['data: {"choices":[{"delta":{"content":5}}]}',
                        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}', "data: [DONE]"])
        self.assertEqual(st["error"], "empty_content")


class ScheduleTests(unittest.TestCase):
    def test_on_time_and_jitter_keep_slot(self):
        self.assertEqual(chat.next_slot(3, 10.0 + 6.0, 10.0, 2.0, 0.05), (3, 0))
        self.assertEqual(chat.next_slot(3, 10.0 + 6.04, 10.0, 2.0, 0.05), (3, 0))

    def test_late_slots_are_skipped_not_caught_up(self):
        # slot 0 at t=0, now 2.5: slots 0 and 1 are past; next usable is slot 2 at t=4.
        self.assertEqual(chat.next_slot(0, 2.5, 0.0, 2.0, 0.05), (2, 2))
        # slot 1 overdue at t=3.9 -> next is slot 2
        self.assertEqual(chat.next_slot(1, 3.9, 0.0, 2.0, 0.05), (2, 1))

    def test_never_moves_backwards(self):
        for now in [0.0, 0.5, 1.99, 2.01, 7.3, 100.2]:
            for k in range(0, 40):
                kn, sk = chat.next_slot(k, now, 0.0, 2.0, 0.05)
                self.assertGreaterEqual(kn, k)
                self.assertEqual(sk, kn - k)
                if kn > k:
                    self.assertGreater(kn * 2.0 + 1e-9, now - 0.05)

    def test_window_is_left_closed_right_open(self):
        self.assertTrue(chat.in_window(100.0, 100.0, 160.0))
        self.assertFalse(chat.in_window(160.0, 100.0, 160.0))
        self.assertFalse(chat.in_window(99.999999, 100.0, 160.0))

    def test_constants_match_spec(self):
        self.assertEqual(chat.LATE_TOL_S, 0.05)
        self.assertLess(chat.LATE_TOL_S, chat.INTERVAL_S)


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.close()

    def _srv(self, **kw):
        s = FakeServer(**kw)
        self.servers.append(s)
        return s

    def _once(self, srv, timeout=8.0):
        payload = chat.build_payload("qwen4-9e0", chat.make_prompt(chat.make_nonce(), 0))
        return chat.stream_once("http", "127.0.0.1", srv.port, payload, time.time(), timeout_s=timeout)

    def test_ok_request(self):
        srv = self._srv(mode="ok")
        r = self._once(srv)
        self.assertIsNone(r["error"])
        self.assertEqual(r["http"], 200)
        self.assertGreater(r["chars"], 0)
        self.assertGreaterEqual(r["t_first"], r["t_send"])
        self.assertLessEqual(r["t_first"], r["t_end"])
        self.assertEqual(len(srv.bodies), 1)
        b = srv.bodies[0]
        self.assertEqual(b["max_tokens"], 16)
        self.assertIs(b["cache_prompt"], False)
        self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(b["model"], "qwen4-9e0")
        self.assertIs(b["stream"], True)

    def test_reasoning_first_still_measures_content(self):
        r = self._once(self._srv(mode="reasoning_first"))
        self.assertIsNone(r["error"])
        self.assertIsNotNone(r["t_first"])

    def test_error_modes(self):
        want = {"http500": "http_500", "no_done": "sse_unterminated", "no_finish": "no_finish_reason",
                "empty": "empty_content", "error_chunk": "stream_error", "bad_json": "sse_bad_json"}
        for mode, code in want.items():
            r = self._once(self._srv(mode=mode))
            self.assertEqual(r["error"], code, mode)

    def test_stall_times_out_at_deadline(self):
        srv = self._srv(mode="stall", stall_s=3.0)
        t0 = time.time()
        r = self._once(srv, timeout=0.5)
        wall = time.time() - t0
        self.assertEqual(r["error"], "timeout")
        self.assertLess(wall, 0.5 + 0.4, wall)
        self.assertGreater(wall, 0.4)

    def test_transport_error_on_closed_port(self):
        p = free_port()
        payload = chat.build_payload("m", "Ref 1-00000. x")
        r = chat.stream_once("http", "127.0.0.1", p, payload, time.time(), timeout_s=2.0)
        self.assertEqual(r["error"], "transport")
        self.assertIsNone(r["http"])

    def test_probe_output_never_contains_prompt_or_content(self):
        srv = self._srv(mode="ok")
        r = self._once(srv)
        blob = json.dumps({k: v for k, v in r.items()})
        self.assertNotIn("Alpha", blob)
        self.assertNotIn("Ref ", blob)


class RunProbesTests(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.close()

    def _srv(self, **kw):
        s = FakeServer(**kw)
        self.servers.append(s)
        return s

    def _run(self, srv, arm="chat", window_s=None, interval=0.1, stop=lambda: False, max_probes=None,
             timeout_s=8.0, late_tol=0.05):
        recs = []
        stats = {"attempted": 0, "valid": 0, "errors": 0, "skipped_slots": 0}
        epoch_base = time.time()
        mono_base = time.monotonic()
        stopped = chat.run_probes(
            scheme="http", host="127.0.0.1", port=srv.port, alias="qwen4-9e0", origin="nvidia", rep=2, arm=arm,
            mono_base=mono_base, epoch_base=epoch_base, emit=recs.append, stats=stats, stop=stop,
            window_s=window_s, interval=interval, timeout_s=timeout_s, late_tol=late_tol, max_probes=max_probes)
        return stopped, recs, stats, epoch_base

    def test_chat_window_closed_open_and_sequential(self):
        srv = self._srv(mode="ok")
        stopped, recs, stats, e0 = self._run(srv, window_s=1.0, interval=0.1)
        t1 = e0 + 1.0
        self.assertEqual(stopped, "window_end")
        self.assertGreaterEqual(len(recs), 8)
        for r in recs:
            self.assertTrue(chat.in_window(r["t_send"], e0, t1), r)
            self.assertEqual(r["mode"], "chat_only")
            self.assertEqual(r["arm"], "chat_only")
            self.assertEqual(r["rep"], 2)
            self.assertEqual(r["data_origin"], "nvidia")
            self.assertIsNone(r["error"])
            self.assertEqual(r["http"], 200)
            self.assertGreater(r["chars"], 0)
            self.assertIsNotNone(r["ttft_s"])
            self.assertLessEqual(r["t_send"] + r["ttft_s"], t1 + 1e-6)
        self.assertLess(max(r["t_send"] for r in recs), t1)
        self.assertEqual(srv.max_inflight, 1)
        # sequential: next send never starts before the previous one ends
        for a, b in zip(recs, recs[1:]):
            self.assertGreaterEqual(b["t_send"], a["t_send"] + a["wall_s"] - 1e-3)
        self.assertEqual(stats["attempted"], len(recs))
        self.assertEqual(stats["valid"], len(recs))

    def test_cadence_grid_and_no_catchup(self):
        srv = self._srv(mode="delay", delay=0.25)  # every request overruns a 0.1 s slot
        stopped, recs, stats, _ = self._run(srv, window_s=1.2, interval=0.1)
        self.assertGreater(stats["skipped_slots"], 0)
        slots = [r["slot"] for r in recs]
        self.assertEqual(slots, sorted(set(slots)))  # strictly increasing, no repeats
        for a, b in zip(recs, recs[1:]):
            self.assertGreaterEqual(b["t_send"] - a["t_send"], 0.2 - 0.05)  # no burst to catch up
        self.assertEqual(srv.max_inflight, 1)

    def test_on_time_cadence_is_grid(self):
        srv = self._srv(mode="ok")
        _, recs, stats, _ = self._run(srv, window_s=1.0, interval=0.2)
        self.assertEqual(stats["skipped_slots"], 0)
        for a, b in zip(recs, recs[1:]):
            self.assertAlmostEqual(b["t_send"] - a["t_send"], 0.2, delta=0.06)

    def test_loaded_stops_on_file_without_new_sends(self):
        srv = self._srv(mode="ok")
        tmp = Path(tempfile.mkdtemp(prefix="chat-test-until-"))
        flag = tmp / "until"
        threading.Timer(0.6, lambda: flag.write_text("x")).start()
        t_created = None
        try:
            stopped, recs, _, _ = self._run(srv, arm="S1", window_s=None, interval=0.1,
                                            stop=lambda: flag.exists())
            t_created = flag.stat().st_mtime
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(stopped, "stop")
        self.assertGreaterEqual(len(recs), 2)
        for r in recs:
            self.assertEqual(r["mode"], "loaded")
            self.assertEqual(r["arm"], "S1")
        self.assertLess(max(r["t_send"] for r in recs), t_created + 0.2)

    def test_max_probes(self):
        srv = self._srv(mode="ok")
        stopped, recs, _, _ = self._run(srv, arm="S2", interval=0.05, max_probes=3)
        self.assertEqual(stopped, "max_probes")
        self.assertEqual(len(recs), 3)

    def test_errors_are_counted_not_dropped(self):
        srv = self._srv(mode="http500")
        stopped, recs, stats, _ = self._run(srv, window_s=0.5, interval=0.1)
        self.assertEqual(stats["valid"], 0)
        self.assertEqual(stats["errors"], len(recs))
        self.assertTrue(all(r["error"] == "http_500" and r["ttft_s"] is None for r in recs))


class ReadoutCompatTests(unittest.TestCase):
    """Chat-only and loaded records must be accepted by readout.py's own probe and window loaders."""

    def test_readout_accepts_records_and_window(self):
        import readout  # noqa: E402  (imports prepare/run_arm from the pilot; bytecode disabled above)

        srv = FakeServer(mode="ok")
        scratch = Path(tempfile.mkdtemp(prefix="chat-test-readout-"))
        old = (chat.INTERVAL_S, chat.WINDOW_S, chat.REQUEST_TIMEOUT_S)
        chat.INTERVAL_S, chat.WINDOW_S = 0.05, 1.6  # fast, same code path as the 2 s / 60 s CLI
        try:
            win = scratch / "chat-only-rep2.json"
            out = scratch / "probe-chat-rep2.jsonl"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = chat.main(["--base-url", f"http://127.0.0.1:{srv.port}", "--out", str(out), "--rep", "2",
                                "--arm", "chat", "--origin", "nvidia", "--window", str(win)])
            self.assertEqual(rc, 0)
            loaded_out = scratch / "probe-S1-rep2.jsonl"
            until = scratch / "until-S1-rep2"
            threading.Timer(1.0, lambda: until.write_text("x")).start()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc2 = chat.main(["--base-url", f"http://127.0.0.1:{srv.port}", "--out", str(loaded_out), "--rep", "2",
                                 "--arm", "S1", "--origin", "nvidia", "--until-file", str(until)])
            self.assertEqual(rc2, 0)
        finally:
            chat.INTERVAL_S, chat.WINDOW_S, chat.REQUEST_TIMEOUT_S = old
            srv.close()

        win_obj = json.loads(win.read_text())
        self.assertEqual(win_obj["status"], "complete")
        self.assertEqual(win_obj["telemetry_kind"], "nvidia")
        probes, errs = readout.load_jsonl([str(out)])
        self.assertEqual(errs, [])
        self.assertGreaterEqual(len(probes), 20)
        s = readout.summarise_probes(probes, win_obj["t_win0"], win_obj["t_win1"], "chat_only", 2, "chat_only",
                                     supplied=True)
        self.assertEqual(s["valid_n"], len(probes))
        self.assertEqual(s["error_n"], 0)
        self.assertEqual(s["mode_bleed_in_window"], 0)
        self.assertEqual(s["tag_mismatch_in_window"], 0)
        self.assertEqual(s["malformed_n"], 0)
        self.assertIsNotNone(s["ttft_p95_s"])
        found, werrs = readout._load_chat_only_windows(str(scratch), str(win))
        self.assertEqual(werrs, [])
        self.assertEqual(found[2]["status"], "complete")

        lp, lerrs = readout.load_jsonl([str(loaded_out)])
        self.assertEqual(lerrs, [])
        self.assertGreater(len(lp), 0)
        ls = readout.summarise_probes(lp, 0.0, 4e9, "loaded", 2, "S1", supplied=True)
        self.assertEqual(ls["valid_n"], len(lp))
        self.assertEqual(ls["mode_bleed_in_window"], 0)
        self.assertEqual(ls["tag_mismatch_in_window"], 0)
        shutil.rmtree(scratch, ignore_errors=True)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="chat-test-cli-"))
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.close()
        shutil.rmtree(self.d, ignore_errors=True)

    def _fake(self, **kw):
        s = FakeServer(**kw)
        self.servers.append(s)
        return s

    def _base(self, port):
        return f"http://127.0.0.1:{port}"

    def test_refusals_create_no_files(self):
        srv = self._fake(mode="ok")
        b = self._base(srv.port)
        out = self.d / "p.jsonl"
        win = self.d / "chat-only-rep2.json"
        until = self.d / "until"
        cases = {
            "mock_without_fast_test": ["--origin", "mock", "--arm", "S1", "--until-file", str(until)],
            "fast_test_with_nvidia": ["--origin", "nvidia", "--fast-test", "--arm", "S1", "--until-file", str(until)],
            "chat_without_window": ["--origin", "nvidia", "--arm", "chat"],
            "chat_with_until": ["--origin", "nvidia", "--arm", "chat", "--window", str(win), "--until-file", str(until)],
            "loaded_with_window": ["--origin", "nvidia", "--arm", "S1", "--until-file", str(until), "--window", str(win)],
            "loaded_without_until": ["--origin", "nvidia", "--arm", "S1"],
            "bad_window_name": ["--origin", "nvidia", "--arm", "chat", "--window", str(self.d / "window.json")],
            "rep_zero": ["--origin", "nvidia", "--arm", "S1", "--until-file", str(until), "--rep", "0"],
        }
        for name, extra in cases.items():
            rep = [] if "--rep" in extra else ["--rep", "2"]
            p = run_cli(["--base-url", b, "--out", str(out)] + rep + extra)
            self.assertEqual(p.returncode, 2, name + p.stderr)
            self.assertFalse(out.exists(), name)
            self.assertFalse(win.exists(), name)
        self.assertFalse(until.exists())

    def test_url_with_credentials_refused_and_not_echoed(self):
        p = run_cli(["--base-url", "http://user:hunter2@127.0.0.1:1", "--out", str(self.d / "p.jsonl"), "--rep", "2",
                     "--arm", "S1", "--origin", "nvidia", "--until-file", str(self.d / "u")])
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("hunter2", p.stdout + p.stderr)

    def test_exclusive_create_never_overwrites(self):
        srv = self._fake(mode="ok")
        out = self.d / "p.jsonl"
        out.write_text("keep me\n")
        p = run_cli(["--base-url", self._base(srv.port), "--out", str(out), "--rep", "2", "--arm", "S1",
                     "--origin", "nvidia", "--until-file", str(self.d / "u")])
        self.assertEqual(p.returncode, 2)
        self.assertEqual(out.read_text(), "keep me\n")

    def test_until_file_already_present_refused(self):
        srv = self._fake(mode="ok")
        until = self.d / "u"
        until.write_text("x")
        p = run_cli(["--base-url", self._base(srv.port), "--out", str(self.d / "p.jsonl"), "--rep", "2",
                     "--arm", "S1", "--origin", "nvidia", "--until-file", str(until)])
        self.assertEqual(p.returncode, 2)
        self.assertFalse((self.d / "p.jsonl").exists())

    def test_nvidia_refuses_mock_fingerprint(self):
        mock = MockProc(slots=2)
        try:
            p = run_cli(["--base-url", mock.url, "--out", str(self.d / "p.jsonl"), "--rep", "2", "--arm", "S1",
                         "--origin", "nvidia", "--until-file", str(self.d / "u")])
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn("mock", p.stderr)
            self.assertFalse((self.d / "p.jsonl").exists())
        finally:
            mock.close()

    def test_mock_origin_refused_on_non_mock_server(self):
        srv = self._fake(mode="ok")
        p = run_cli(["--base-url", self._base(srv.port), "--out", str(self.d / "p.jsonl"), "--rep", "2",
                     "--arm", "S1", "--origin", "mock", "--fast-test", "--until-file", str(self.d / "u")])
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertFalse((self.d / "p.jsonl").exists())

    def test_mock_origin_needs_loopback(self):
        p = run_cli(["--base-url", "http://192.0.2.1:9", "--out", str(self.d / "p.jsonl"), "--rep", "2",
                     "--arm", "S1", "--origin", "mock", "--fast-test", "--until-file", str(self.d / "u")])
        self.assertEqual(p.returncode, 2)

    def test_mock_loaded_run_and_no_logging(self):
        mock = MockProc(slots=2)
        until = self.d / "until-S1-rep2"
        out = self.d / "probe-S1-rep2.jsonl"
        try:
            threading.Timer(5.0, lambda: until.write_text("x")).start()
            p = run_cli(["--base-url", mock.url, "--out", str(out), "--rep", "2", "--arm", "S1", "--origin", "mock",
                         "--fast-test", "--until-file", str(until)], timeout=60)
        finally:
            mock.close()
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = [json.loads(x) for x in out.read_text().splitlines()]
        self.assertGreaterEqual(len(lines), 2)
        for r in lines:
            self.assertEqual((r["mode"], r["arm"], r["data_origin"], r["rep"]), ("loaded", "S1", "mock", 2))
            self.assertIsNone(r["error"])
            self.assertEqual(r["http"], 200)
            self.assertGreater(r["chars"], 0)
            self.assertIsNotNone(r["ttft_s"])
        blob = out.read_text() + p.stdout + p.stderr
        self.assertNotIn(MOCK_CONTENT_MARK, blob)
        self.assertNotIn("In one short sentence", blob)
        self.assertNotIn(f"127.0.0.1:{mock.port}", blob)
        self.assertNotIn("content", json.dumps(lines))
        self.assertEqual(len({r["prompt_sha256_16"] for r in lines}), len(lines))

    def test_pilot_fake_launcher_is_accepted_as_mock(self):
        if not (PILOT / "tests" / "fakes" / "fake_llama_server.py").exists():
            self.skipTest("pilot fake launcher not present")
        mock = MockProc(slots=2, via_fake_launcher=True)
        until = self.d / "u"
        out = self.d / "p.jsonl"
        try:
            threading.Timer(2.5, lambda: until.write_text("x")).start()
            p = run_cli(["--base-url", mock.url, "--out", str(out), "--rep", "2", "--arm", "S2", "--origin", "mock",
                         "--fast-test", "--until-file", str(until)], timeout=60)
        finally:
            mock.close()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertGreaterEqual(out.read_text().count("\n"), 1)

    def test_partial_window_on_sigterm(self):
        mock = MockProc(slots=2)
        win = self.d / "chat-only-rep3.json"
        out = self.d / "probe-chat-rep3.jsonl"
        try:
            proc = subprocess.Popen([sys.executable, str(HERE / "chat.py"), "--base-url", mock.url, "--out", str(out),
                                     "--rep", "3", "--arm", "chat", "--origin", "mock", "--fast-test",
                                     "--window", str(win)], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True)
            time.sleep(4.5)
            proc.terminate()
            stdout, stderr = proc.communicate(timeout=30)
        finally:
            mock.close()
        self.assertEqual(proc.returncode, 1, stderr)
        obj = json.loads(win.read_text())
        self.assertEqual(obj["status"], "partial_deadline")
        self.assertEqual(obj["rep"], 3)

    @unittest.skipUnless(os.environ.get("CHAT_TEST_FULL") == "1", "set CHAT_TEST_FULL=1 for the 60 s window run")
    def test_full_chat_window_mock_has_20_plus_probes(self):
        mock = MockProc(slots=2)
        win = self.d / "chat-only-rep4.json"
        out = self.d / "probe-chat-rep4.jsonl"
        try:
            p = run_cli(["--base-url", mock.url, "--out", str(out), "--rep", "4", "--arm", "chat", "--origin", "mock",
                         "--fast-test", "--window", str(win)], timeout=180)
        finally:
            mock.close()
        self.assertEqual(p.returncode, 0, p.stderr)
        obj = json.loads(win.read_text())
        self.assertEqual(obj["status"], "complete")
        self.assertGreaterEqual(obj["probes_valid"], 20)
        self.assertEqual(obj["window_s"], 60.0)
        recs = [json.loads(x) for x in out.read_text().splitlines()]
        self.assertTrue(all(obj["t_win0"] <= r["t_send"] < obj["t_win1"] for r in recs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
