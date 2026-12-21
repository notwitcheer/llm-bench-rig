"""Deterministic tool-using agent loop with a whitelisted tool set.

This is NOT Hermes Agent. It is a small, auditable OpenAI-compatible loop: one
chat request per turn (streamed, so TTFT is observable), tool calls run only
from the whitelist below, paths are confined to the job's working directory,
and the session ends on finish, a turn budget, a wall budget, or a failure.
"""
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from tasks import calc, verify

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "list_dir", "description": "List a directory inside the working directory.",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file inside the working directory.",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a text file inside the working directory.",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "calc", "description": "Evaluate an arithmetic expression (numbers and + - * / // % **).",
      "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Call once the output file is written.",
      "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}

SYSTEM = ("You are a file-processing agent. Use only the provided tools. Read the inputs, compute the "
          "result, write the requested output file, then call finish.")
NUDGE = "Call one of the tools. Do not answer in plain text."


class ToolError(Exception):
    pass


def safe_path(workdir, rel):
    if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in rel.split("/"):
        raise ToolError("path must be a relative path without ..")
    full = os.path.realpath(os.path.join(workdir, rel))
    root = os.path.realpath(workdir)
    if not (full == root or full.startswith(root + os.sep)):
        raise ToolError("path escapes working directory")
    return full


def run_tool(name, args, workdir):
    """Return text result. Raises ToolError for a rejected call (returned to the model as an error)."""
    if name not in TOOL_NAMES:
        raise ToolError(f"unknown tool {name}")
    if name == "list_dir":
        p = safe_path(workdir, args.get("path", ".") or ".")
        if not os.path.isdir(p):
            raise ToolError("not a directory")
        return "\n".join(sorted(os.listdir(p)))
    if name == "read_file":
        p = safe_path(workdir, args.get("path"))
        if not os.path.isfile(p):
            raise ToolError("no such file")
        with open(p, encoding="utf-8", errors="replace") as fh:
            return fh.read()[:20000]
    if name == "write_file":
        p = safe_path(workdir, args.get("path"))
        content = args.get("content")
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(content)
        return f"wrote {len(content)} chars"
    if name == "calc":
        try:
            return str(calc(args.get("expression")))
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as exc:
            raise ToolError(f"calc rejected: {exc}")
    if name == "finish":
        return "finished"
    raise ToolError("unreachable")


def stream_chat(base_url, payload, timeout_s):
    """POST one streamed chat request. Returns a dict with timings and the assembled turn."""
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    rec = {"t_send": time.time(), "t_first": None, "t_end": None, "http": None, "finish": None,
           "prompt_ms": None, "predicted_ms": None, "prompt_n": None, "predicted_n": None,
           "content": "", "tool_calls": {}, "error": None}
    try:
        resp = urllib.request.urlopen(req, timeout=timeout_s)
        rec["http"] = resp.status
        for raw in resp:
            if time.time() - rec['t_send'] >= timeout_s:
                rec['error'] = 'stream_timeout'
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("timings"):
                tm = chunk["timings"]
                rec.update(prompt_ms=tm.get("prompt_ms"), predicted_ms=tm.get("predicted_ms"),
                           prompt_n=tm.get("prompt_n"), predicted_n=tm.get("predicted_n"))
            if chunk.get("error"):
                rec["error"] = "stream_error"
                break
            for ch in chunk.get("choices", []):
                delta = ch.get("delta", {}) or {}
                if ch.get("finish_reason"):
                    rec["finish"] = ch["finish_reason"]
                got = False
                if delta.get("content"):
                    rec["content"] += delta["content"]
                    got = True
                if delta.get("reasoning_content"):
                    got = True
                for tc in delta.get("tool_calls", []) or []:
                    idx = tc.get("index", 0)
                    slot = rec["tool_calls"].setdefault(idx, {"id": tc.get("id"), "name": "", "arguments": ""})
                    fn = tc.get("function", {}) or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                    got = True
                if got and rec["t_first"] is None:
                    rec["t_first"] = time.time()
    except urllib.error.HTTPError as exc:
        rec["http"] = exc.code
        rec["error"] = f"http_{exc.code}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        rec["error"] = "transport"
        rec["error_detail"] = type(exc).__name__
    rec["t_end"] = time.time()
    if not rec['finish'] and not rec['error']:
        rec['error'] = 'stream_error'
    return rec


def run_session(job, base_url, alias, workdir, cfg):
    """Run one job to an end state. Returns a session record (dict). Never raises for model/tool faults."""
    os.makedirs(workdir, exist_ok=True)
    from tasks import build, job_prompt
    files, _, _, _ = build(job["family"], job["seed"])
    for name, content in files.items():
        with open(os.path.join(workdir, name), "w", encoding="utf-8") as fh:
            fh.write(content)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": job_prompt(job["family"], job["seed"], job["job_id"])}]
    rec: dict[str, Any] = {"job_id": job["job_id"], "family": job["family"], "seed": job["seed"], "requests": [], "tools": [],
           "t0": time.time(), "verified": False, "fail_class": None, "turns": 0}
    nudges = 0
    while True:
        elapsed = time.time() - rec["t0"]
        if elapsed > cfg["wall_budget_s"]:
            rec["fail_class"] = "wall_budget"
            break
        if rec["turns"] >= cfg["max_turns"]:
            rec["fail_class"] = "turn_budget"
            break
        payload = {"model": alias, "messages": msgs, "tools": TOOLS, "stream": True,
                   "max_tokens": cfg["per_turn_max_tokens"], "temperature": 0, "seed": 1234,
                   "chat_template_kwargs": {"enable_thinking": False}}
        remaining = max(0.01, cfg["wall_budget_s"] - elapsed)
        r = stream_chat(base_url, payload, timeout_s=min(remaining, cfg["request_timeout_s"]))
        rec["requests"].append({k: r[k] for k in ("t_send", "t_first", "t_end", "http", "finish", "error",
                                                    "prompt_ms", "predicted_ms", "prompt_n", "predicted_n")})
        rec['requests'][-1]['response'] = {'text':r['content'], 'calls':r['tool_calls']}
        if r["error"]:
            rec["fail_class"] = r["error"]
            break
        if time.time() - rec['t0'] >= cfg['wall_budget_s']:
            rec['fail_class'] = 'wall_budget'
            break
        if r["finish"] == "length":
            rec["fail_class"] = "truncated"
            break
        rec["turns"] += 1
        calls = [r["tool_calls"][i] for i in sorted(r["tool_calls"])]
        if not calls:
            nudges += 1
            msgs.append({"role": "assistant", "content": r["content"] or "(no tool call)"})
            msgs.append({"role": "user", "content": NUDGE})
            if nudges > cfg["max_nudges"]:
                rec["fail_class"] = "no_tool_call"
                break
            continue
        msgs.append({"role": "assistant", "content": r["content"] or None, "tool_calls": [
            {"id": c["id"] or f"call{i}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for i, c in enumerate(calls)]})
        finished = False
        for i, c in enumerate(calls):
            t_tool = time.time()
            ok, out = True, ""
            try:
                args = json.loads(c["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ToolError("arguments must be an object")
                out = run_tool(c["name"], args, workdir)
            except (ToolError, ValueError, OverflowError, IsADirectoryError, NotADirectoryError, FileExistsError) as exc:
                ok, out = False, f"error: {type(exc).__name__}" if isinstance(exc, OSError) else f"error: {exc}"
            rec["tools"].append({"name": c["name"], "ok": ok, "dur_s": round(time.time() - t_tool, 4)})
            msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call{i}", "content": out})
            if c["name"] == "finish" and ok:
                finished = True
        if finished:
            t_v = time.time()
            rec["verified"], rec["fail_class"] = verify(workdir, job["family"], job["seed"])
            rec["verify_s"] = round(time.time() - t_v, 4)
            break
    rec["t1"] = time.time()
    rec["wall_s"] = round(rec["t1"] - rec["t0"], 3)
    rec["inference_s"] = round(sum(q["t_end"] - q["t_send"] for q in rec["requests"]), 3)
    rec["tool_s"] = round(sum(t["dur_s"] for t in rec["tools"]), 3)
    rec["harness_s"] = round(max(0.0, rec["wall_s"] - rec["inference_s"] - rec["tool_s"]), 3)
    return rec
