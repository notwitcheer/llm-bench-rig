#!/usr/bin/env python3
"""Foreground chat probe for the agent-capacity follow-up (stdlib only).

Two modes share one client:
  loaded     --arm S1|S2|S4 --until-file PATH : one probe per 2 s on the spare slot while an arm runs.
                                                 Stops when PATH exists (refused if it already exists).
  chat-only  --arm chat --window PATH          : one 60 s window on a fresh 2-slot S1 server, no agent load.
                                                 PATH must be named chat-only-rep<N>.json (readout glob).

Fixed rules (not CLI-configurable):
  - 2 s start-to-start on a fixed grid. A slot that is already late (beyond 50 ms) is skipped, never
    caught up. Requests are sequential, so at most one is outstanding.
  - 8 s total request deadline, measured from send through the last byte. Expiry is error "timeout".
  - Window is left-closed, right-open: a probe belongs to [t_win0, t_win1) iff t_win0 <= t_send < t_win1.
    Times are epoch seconds (time.time()), as in probe.py. Probes are never sent at or after t_win1.
  - First TTFT = first nonempty delta.content. A probe is valid only with HTTP 200, a [DONE] terminator,
    a finish_reason and nonempty content.
  - origin mock needs --fast-test, a loopback host and the mock_server.py /props fingerprint.
    origin nvidia refuses --fast-test and any server presenting the mock fingerprint.
  - Nothing logged or written contains prompt text, response content, the base URL, headers or credentials.
    Records hold numbers, error codes, and a 16-hex SHA-256 prefix of the prompt.

Records are readout.py compatible: probe, mode, rep, arm, data_origin, t_send, ttft_s, wall_s, http, error,
chars. Extra keys (think, slot, slots_skipped_before, prompt_sha256_16) are ignored by readout.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import secrets
import signal
import socket
import sys
import threading
import time
import urllib.parse
from typing import Any, Callable, Iterable

INTERVAL_S = 2.0
REQUEST_TIMEOUT_S = 8.0
WINDOW_S = 60.0
MAX_TOKENS = 16
SEED = 1234
LATE_TOL_S = 0.05
PROPS_TIMEOUT_S = 5.0
DEFAULT_ALIAS = "qwen4-9e0"
CHAT_PATH = "/v1/chat/completions"
LOADED_ARMS = ("S1", "S2", "S4")
ARM_CHOICES = LOADED_ARMS + ("chat",)
ORIGINS = ("mock", "nvidia")
MOCK_PROPS_KEYS = frozenset({"total_slots", "n_ctx"})
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
TOPICS = (
    "GPU", "CPU", "SSD", "router", "compiler", "kernel", "cache", "scheduler", "pipeline", "fan curve",
    "battery", "thermal pad", "network switch", "hash table", "linker", "debugger", "mutex", "queue",
    "socket", "tokenizer",
)


class ConfigError(Exception):
    """Refusal before any probe is sent. The message never contains the base URL or prompt text."""


# ---------------------------------------------------------------- prompts and payload

def make_nonce() -> str:
    return secrets.token_hex(6)


def make_prompt(nonce: str, n: int) -> str:
    """Short, unique per (nonce, n). The nonce sits at the start so no two prompts share a prefix."""
    int(nonce, 16)  # raises if not hex
    topic = TOPICS[(int(nonce[:8], 16) + n) % len(TOPICS)]
    return f"Ref {nonce}-{n:05d}. In one short sentence, say what the {topic} is for."


def build_payload(alias: str, prompt: str) -> dict[str, Any]:
    return {
        "model": alias,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "seed": SEED,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


# ---------------------------------------------------------------- base URL

def parse_base_url(url: str) -> tuple[str, str, int]:
    try:
        u = urllib.parse.urlsplit(url)
        port = u.port
    except ValueError:
        raise ConfigError("base-url is not a valid http(s)://host:port URL") from None
    if u.scheme not in ("http", "https"):
        raise ConfigError("base-url must use http or https")
    if u.username or u.password or u.query or u.fragment or u.path not in ("", "/"):
        raise ConfigError("base-url must be scheme://host:port with no credentials, path, query or fragment")
    if not u.hostname:
        raise ConfigError("base-url has no host")
    return u.scheme, u.hostname, port or (443 if u.scheme == "https" else 80)


# ---------------------------------------------------------------- SSE parsing (pure, tested)

def consume_sse(lines: Iterable[bytes], clock: Callable[[], float] = time.time) -> dict[str, Any]:
    """Parse OpenAI-style SSE lines. Returns done, finish, chars, t_first (first nonempty content) and error."""
    st: dict[str, Any] = {"done": False, "finish": None, "chars": 0, "t_first": None, "error": None}
    for raw in lines:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        line = text.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            st["done"] = True
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            st["error"] = "sse_bad_json"
            return st
        if not isinstance(chunk, dict):
            st["error"] = "sse_bad_json"
            return st
        if chunk.get("error"):
            st["error"] = "stream_error"
            return st
        for ch in chunk.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str) and content:
                if st["t_first"] is None:
                    st["t_first"] = clock()
                st["chars"] += len(content)
            if ch.get("finish_reason"):
                st["finish"] = ch["finish_reason"]
    if st["error"] is None:
        if not st["done"]:
            st["error"] = "sse_unterminated"
        elif st["finish"] is None:
            st["error"] = "no_finish_reason"
        elif st["chars"] == 0:
            st["error"] = "empty_content"
    return st


# ---------------------------------------------------------------- one request

def stream_once(scheme: str, host: str, port: int, payload: dict[str, Any], t_send: float,
                timeout_s: float = REQUEST_TIMEOUT_S) -> dict[str, Any]:
    """One streamed request with a total deadline. Returns timings and an error code (or None)."""
    body = json.dumps(payload).encode("utf-8")
    out: dict[str, Any] = {"t_send": t_send, "t_first": None, "t_end": None, "http": None,
                           "error": None, "chars": 0}
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout_s)
    expired = threading.Event()
    timer: threading.Timer | None = None
    resp = None
    try:
        conn.connect()
        sock = conn.sock
        remaining = timeout_s - (time.time() - t_send)
        if remaining <= 0 or sock is None:
            raise TimeoutError()

        def _expire() -> None:
            expired.set()
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = threading.Timer(remaining, _expire)
        timer.daemon = True
        timer.start()
        conn.request("POST", CHAT_PATH, body=body, headers={
            "Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
        resp = conn.getresponse()
        out["http"] = resp.status
        if resp.status != 200:
            resp.read(256)  # discarded, never logged
            out["error"] = f"http_{resp.status}"
        else:
            st = consume_sse(resp)
            out["t_first"] = st["t_first"]
            out["chars"] = st["chars"]
            out["error"] = st["error"]
            if expired.is_set() and not st["done"]:
                out["error"] = "timeout"
    except (TimeoutError, socket.timeout):
        out["error"] = "timeout"
    except (OSError, http.client.HTTPException):
        out["error"] = "timeout" if expired.is_set() else "transport"
    finally:
        if timer is not None:
            timer.cancel()
        if resp is not None:
            resp.close()
        conn.close()
        out["t_end"] = time.time()
    return out


def fetch_props(scheme: str, host: str, port: int, timeout_s: float = PROPS_TIMEOUT_S) -> bytes | None:
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout_s)
    try:
        conn.request("GET", "/props")
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        return resp.read(65536)
    except (OSError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def server_fingerprint(raw: bytes | None) -> str:
    """mock: /props has exactly the mock_server.py keys. mock_marker: body mentions mock. other / unreachable."""
    if raw is None:
        return "unreachable"
    try:
        obj = json.loads(raw)
    except ValueError:
        return "other"
    if isinstance(obj, dict) and frozenset(obj) == MOCK_PROPS_KEYS:
        return "mock"
    if b"mock" in raw.lower():
        return "mock_marker"
    return "other"


def origin_guard(scheme: str, host: str, port: int, origin: str) -> str:
    """Refuse a mismatch between --origin and the server's fingerprint. Returns the fingerprint."""
    fp = server_fingerprint(fetch_props(scheme, host, port))
    if origin == "mock" and fp != "mock":
        raise ConfigError(f"origin mock refused: server fingerprint is {fp}, expected mock")
    if origin == "nvidia" and fp != "other":
        raise ConfigError(f"origin nvidia refused: server fingerprint is {fp}")
    return fp


# ---------------------------------------------------------------- schedule (pure, tested)

def next_slot(k: int, now: float, mono_base: float, interval: float = INTERVAL_S,
              late_tol: float = LATE_TOL_S) -> tuple[int, int]:
    """Return (slot index to use, slots skipped). Slot k is kept while it is at most late_tol overdue.
    Otherwise every slot already in the past is skipped; there is no catch-up burst."""
    if now <= mono_base + k * interval + late_tol:
        return k, 0
    k_new = math.ceil((now - late_tol - mono_base) / interval)
    return k_new, k_new - k


def in_window(t: float, t0: float, t1: float) -> bool:
    """Left closed, right open."""
    return t0 <= t < t1


def _wait_for(target: float, stop: Callable[[], bool], now_mono: Callable[[], float],
              sleep: Callable[[float], None]) -> bool:
    while True:
        if stop():
            return False
        rem = target - now_mono()
        if rem <= 0:
            return True
        sleep(min(0.05, rem))


def run_probes(*, scheme: str, host: str, port: int, alias: str, origin: str, rep: int, arm: str,
               mono_base: float, epoch_base: float, emit: Callable[[dict[str, Any]], None],
               stats: dict[str, int], stop: Callable[[], bool] = lambda: False,
               window_s: float | None = None, interval: float = INTERVAL_S,
               timeout_s: float = REQUEST_TIMEOUT_S, late_tol: float = LATE_TOL_S,
               nonce: str | None = None, max_probes: int | None = None,
               now_mono: Callable[[], float] = time.monotonic,
               sleep: Callable[[float], None] = time.sleep) -> str:
    """Send probes on the grid until stop(), the window ends or max_probes. Returns stopped_by.

    stats is updated in place (attempted, valid, errors, skipped_slots) so an interrupt keeps the counts."""
    chat = arm == "chat"
    mode = "chat_only" if chat else "loaded"
    arm_tag = "chat_only" if chat else arm
    nonce = nonce or make_nonce()
    window_end_mono = mono_base + window_s if window_s is not None else None
    window_end_epoch = epoch_base + window_s if window_s is not None else None
    k = 0
    while True:
        if max_probes is not None and stats["attempted"] >= max_probes:
            return "max_probes"
        if stop():
            return "stop"
        k, skipped = next_slot(k, now_mono(), mono_base, interval, late_tol)
        stats["skipped_slots"] += skipped
        slot = mono_base + k * interval
        if window_end_mono is not None and slot >= window_end_mono:
            if not _wait_for(window_end_mono, stop, now_mono, sleep):
                return "stop"
            return "window_end"
        if not _wait_for(slot, stop, now_mono, sleep):
            return "stop"
        t_send = time.time()
        if window_end_epoch is not None and not in_window(t_send, epoch_base, window_end_epoch):
            return "window_end"
        n = stats["attempted"]
        prompt = make_prompt(nonce, n)
        r = stream_once(scheme, host, port, build_payload(alias, prompt), t_send, timeout_s)
        ok = r["error"] is None
        rec = {
            "probe": n, "mode": mode, "rep": rep, "arm": arm_tag, "data_origin": origin, "think": "off",
            "slot": k, "slots_skipped_before": skipped, "t_send": r["t_send"],
            "ttft_s": round(r["t_first"] - r["t_send"], 6) if (ok and r["t_first"] is not None) else None,
            "wall_s": round(r["t_end"] - r["t_send"], 6), "http": r["http"], "error": r["error"],
            "chars": r["chars"], "prompt_sha256_16": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
        }
        emit(rec)
        stats["attempted"] += 1
        stats["valid" if ok else "errors"] += 1
        k += 1


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Foreground chat probe, follow-up calibration (stdlib only).")
    p.add_argument("--base-url", required=True, help="http(s)://host:port of the llama-server")
    p.add_argument("--alias", default=DEFAULT_ALIAS)
    p.add_argument("--out", required=True, help="probe JSONL, created exclusively")
    p.add_argument("--rep", required=True, type=int)
    p.add_argument("--arm", required=True, choices=ARM_CHOICES, help="S1|S2|S4 loaded, or chat for the window")
    p.add_argument("--origin", required=True, choices=ORIGINS)
    p.add_argument("--until-file", default=None, help="loaded mode: stop once this path exists")
    p.add_argument("--window", default=None, help="chat mode: window JSON chat-only-rep<N>.json, created exclusively")
    p.add_argument("--fast-test", action="store_true", help="allow origin mock (CPU mock only)")
    return p


def validate(a: argparse.Namespace) -> tuple[str, str, int]:
    chat = a.arm == "chat"
    if a.rep < 1:
        raise ConfigError("--rep must be >= 1")
    if not a.alias.strip():
        raise ConfigError("--alias must not be empty")
    if chat and not a.window:
        raise ConfigError("--arm chat needs --window")
    if chat and a.until_file:
        raise ConfigError("--arm chat does not take --until-file")
    if not chat and not a.until_file:
        raise ConfigError("loaded arms need --until-file")
    if not chat and a.window:
        raise ConfigError("loaded arms do not take --window")
    if chat and os.path.basename(a.window) != f"chat-only-rep{a.rep}.json":
        raise ConfigError(f"window file must be named chat-only-rep{a.rep}.json")
    if a.origin == "mock" and not a.fast_test:
        raise ConfigError("origin mock requires --fast-test")
    if a.origin == "nvidia" and a.fast_test:
        raise ConfigError("--fast-test is mock only; origin nvidia refuses it")
    scheme, host, port = parse_base_url(a.base_url)
    if a.origin == "mock" and host not in LOOPBACK_HOSTS:
        raise ConfigError("origin mock must target a loopback host")
    for label, path in (("--out", a.out), ("--window", a.window), ("--until-file", a.until_file)):
        if not path:
            continue
        if os.path.exists(path):
            if label == "--until-file":
                raise ConfigError("--until-file already exists; remove it before starting a loaded probe")
            raise ConfigError(f"{label} already exists; probe files are created exclusively")
        parent = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(parent):
            raise ConfigError(f"directory for {label} does not exist")
    return scheme, host, port


def _open_exclusive(path: str):
    try:
        return open(path, "x", encoding="utf-8")
    except FileExistsError:
        raise ConfigError(f"{path} appeared before start; refusing to overwrite") from None


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    chat = a.arm == "chat"
    try:
        scheme, host, port = validate(a)
        fingerprint = origin_guard(scheme, host, port, a.origin)
        win_fh = _open_exclusive(a.window) if chat else None
        try:
            out_fh = _open_exclusive(a.out)
        except ConfigError:
            if win_fh is not None:
                win_fh.close()
                os.remove(a.window)
            raise
    except ConfigError as exc:
        print(f"chat.py refused: {exc}", file=sys.stderr)
        return 2

    def _term(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt()

    prev_term = signal.signal(signal.SIGTERM, _term)
    stats = {"attempted": 0, "valid": 0, "errors": 0, "skipped_slots": 0}

    def emit(rec: dict[str, Any]) -> None:
        line = json.dumps(rec, sort_keys=True)
        out_fh.write(line + "\n")
        out_fh.flush()
        os.fsync(out_fh.fileno())
        print(line, flush=True)

    stop = (lambda: os.path.exists(a.until_file)) if not chat else (lambda: False)
    short_fixture = a.fast_test and a.origin == 'mock' and os.getenv('CAP4_SHORT_FIXTURE') == '1'
    interval = 0.08 if short_fixture else INTERVAL_S
    duration = 2.4 if short_fixture else WINDOW_S
    epoch_base = time.time()
    mono_base = time.monotonic()
    stopped = "interrupted"
    rc = 0
    try:
        stopped = run_probes(
            scheme=scheme, host=host, port=port, alias=a.alias, origin=a.origin, rep=a.rep, arm=a.arm,
            mono_base=mono_base, epoch_base=epoch_base, emit=emit, stats=stats, stop=stop,
            window_s=duration if chat else None, interval=interval, timeout_s=REQUEST_TIMEOUT_S)
    except KeyboardInterrupt:
        rc = 1
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        if chat:
            win = {
                "rep": a.rep, "mode": "chat_only", "arm": "chat_only",
                "status": "complete" if stopped == "window_end" else "partial_deadline",
                "t_win0": epoch_base, "t_win1": epoch_base + duration, "window_s": duration,
                "telemetry_kind": a.origin, "data_origin": a.origin, "think": "off",
                "interval_s": interval, "request_timeout_s": REQUEST_TIMEOUT_S,
                "server_fingerprint": fingerprint,
                "probes_attempted": stats["attempted"], "probes_valid": stats["valid"],
                "probes_error": stats["errors"], "slots_skipped": stats["skipped_slots"],
            }
            win_fh.write(json.dumps(win, indent=2, sort_keys=True) + "\n")
            win_fh.close()
        out_fh.close()
    summary = {"summary": True, "arm": a.arm, "rep": a.rep, "origin": a.origin, "stopped_by": stopped,
               **stats}
    print(json.dumps(summary, sort_keys=True), flush=True)
    if stopped == "interrupted":
        return 1
    if chat and stopped != "window_end":
        return 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
