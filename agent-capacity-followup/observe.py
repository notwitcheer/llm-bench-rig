#!/usr/bin/env python3
"""Live event journal for the agent-capacity arm harness. CPU-only, read-only observer.

Attaches to the REAL call sites of run_arm.py / agent_loop.py / telemetry.py by swapping
module attributes. Each hook calls the original and returns (or re-raises) exactly what it got,
so arm results are unchanged. No sibling file is edited. Events are appended as JSON lines,
one per line, flushed on write.

Privacy: every event is built from an explicit field list. Never recorded: prompts, model
text, tool arguments or outputs, file contents, request/response payloads, URLs or hosts,
work/out directories. Tool file paths are kept only if they match a plain relative pattern.
Recorded: job id, family, seed, worker slot, whitelisted tool NAME, counts, HTTP status,
finish reason, token counts, latencies, verifier verdict, GPU board numbers.
No process listing; no new nvidia-smi calls (GPU events are read from the existing Sampler
samples list, which the existing sample thread already fills).

INTEGRATION (parent), pick one:
  A) wrapper entrypoint, run_arm.py untouched:
       python3 observe.py --journal <file.jsonl> [--gpu-poll 0.5] -- <same run_arm.py args>
  B) in-process:
       import observe
       j = observe.Journal("<file.jsonl>"); observe.install(j)
       rc = run_arm.main(argv)           # or any other driver
       observe.uninstall(); j.close()
View a journal as text:  python3 observe.py --summarise <file.jsonl>
Harness dir: the directory holding agent_loop.py (this dir if the copies are here, else
../agent-capacity). Override with env AC_HARNESS=/path.

EVENT SCHEMA (every line: seq, ev, t (epoch s), mono (s since journal open), + fields)
  arm_start   slots rep jobs alias telemetry deadline
  preflight   ok free_mib problems[]
  job_start   job_id family seed worker queued running done
  request     job_id worker turn http finish error ttft_ms total_ms prompt_n predicted_n
  tool        job_id worker name ok err path? chars? dur_ms
  verify      job_id worker verified fail_class verify_ms
  job_end     job_id worker status fail_class turns wall_s inference_s tool_s
              tools_live tools_unhooked queued running done
  gpu         sample_t util w mem_mib mem_total_mib temp
  arm_end     rc status ran n_sessions verified not_run sampler_errors
  journal_end dropped
"""
import argparse
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
_mods = None
_patches = []          # (obj, attr, original)
_J = None              # active Journal
_tl = threading.local()

TOKEN = re.compile(r"^[A-Za-z0-9_.=-]{1,40}$")
RELPATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,80}$")
PROBLEM = re.compile(r"^[A-Za-z0-9 _=:.<>/-]{1,80}$")
FILE_TOOLS = ("list_dir", "read_file", "write_file")


def harness_dir():
    cands = [os.environ.get("AC_HARNESS", ""), HERE, os.path.join(HERE, "..", "agent-capacity")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "agent_loop.py")):
            return os.path.abspath(c)
    raise RuntimeError("agent_loop.py not found: set AC_HARNESS or copy the harness into this dir")


def _load():
    """Import the real harness modules (once). Returns dict of modules."""
    global _mods
    if _mods is None:
        h = harness_dir()
        sys.dont_write_bytecode = True   # no __pycache__ written into the harness dir
        if h not in sys.path:
            sys.path.insert(0, h)
        import agent_loop, run_arm, tasks, telemetry  # noqa: E402
        _mods = {"agent_loop": agent_loop, "run_arm": run_arm, "tasks": tasks, "telemetry": telemetry}
    return _mods


# ---- sanitisers: every field passes through one of these ----

def tok(v, default=None):
    return v if isinstance(v, str) and TOKEN.match(v) else default


def relpath(v):
    if v == ".":
        return "."
    if not isinstance(v, str) or v.startswith("/") or ".." in v.split("/") or not RELPATH.match(v):
        return "redacted"
    return v


def num(v, nd=1):
    try:
        return None if v is None else round(float(v), nd)
    except (TypeError, ValueError):
        return None


def ms(a, b):
    return None if a is None or b is None else round((b - a) * 1000.0, 1)


def _safe(fn, *a):
    """Observer faults must never break the run."""
    try:
        fn(*a)
    except Exception:
        if _J is not None:
            _J.dropped += 1


class Journal:
    def __init__(self, path):
        self.path = path
        self.dropped = 0
        self.open_error = None
        self._lock = threading.Lock()
        self._seq = 0
        self._t0 = time.monotonic()
        self._fh = None
        self._samplers = []          # [sampler, next_sample_index]
        self._sampler_errors = 0
        self._workers = {}
        self._stop = threading.Event()
        self._th = None
        self.queue = {"total": 0, "started": 0, "done": 0, "running": 0}
        self._arm_ran = False
        try:
            self._fh = open(path, "a", encoding="utf-8")
        except OSError as exc:
            self.open_error = type(exc).__name__   # run still proceeds; events counted as dropped

    # ---- low level ----
    def emit(self, ev, **fields):
        with self._lock:
            self._seq += 1
            if self._fh is None:
                self.dropped += 1
                return
            rec = {"seq": self._seq, "ev": ev, "t": round(time.time(), 3),
                   "mono": round(time.monotonic() - self._t0, 3)}
            rec.update(fields)
            try:
                self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self._fh.flush()
            except (OSError, ValueError, TypeError):
                self.dropped += 1

    def start_poller(self, period_s):
        self._th = threading.Thread(target=self._poll, args=(period_s,), daemon=True)
        self._th.start()

    def _poll(self, period_s):
        while not self._stop.wait(period_s):
            self.flush_gpu()

    def close(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=5)
        self.flush_gpu(final=True)
        self.emit("journal_end", dropped=self.dropped)
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    # ---- queue / workers ----
    def worker_for(self, thread_name):
        with self._lock:
            if thread_name not in self._workers:
                self._workers[thread_name] = len(self._workers)
            return self._workers[thread_name]

    def _queue_fields(self):
        q = self.queue
        return {"queued": q["total"] - q["started"], "running": q["running"], "done": q["done"]}

    def arm_start(self, args):
        with self._lock:
            self._workers = {}
            self.queue = {"total": int(args.jobs), "started": 0, "done": 0, "running": 0}
            self._arm_ran = False
            self._sampler_errors = 0
        self.emit("arm_start", slots=int(args.slots), rep=int(args.rep), jobs=int(args.jobs),
                  alias=tok(args.alias, "other"), telemetry=tok(args.telemetry, "other"),
                  deadline=bool(args.deadline_epoch != float("inf")))

    def preflight(self, ok, d):
        probs = [p for p in (d.get("problems") or []) if isinstance(p, str) and PROBLEM.match(p)]
        self.emit("preflight", ok=bool(ok), free_mib=num(d.get("free_mib"), 0), problems=probs)

    def job_start(self, job, worker):
        with self._lock:
            self.queue["started"] += 1
            self.queue["running"] += 1
            q = self._queue_fields()
        self.emit("job_start", job_id=tok(job.get("job_id"), "other"), family=tok(job.get("family"), "other"),
                  seed=job.get("seed") if isinstance(job.get("seed"), int) else None, worker=worker, **q)

    def job_end(self, job, worker, rec, unhooked_tools, live_tools):
        with self._lock:
            self.queue["running"] -= 1
            self.queue["done"] += 1
            q = self._queue_fields()
        if rec is None:
            status, fc = "exception", None
        else:
            status = "verified" if rec.get("verified") else "failed"
            fc = tok(rec.get("fail_class"))
        rec = rec or {}
        self.emit("job_end", job_id=tok(job.get("job_id"), "other"), worker=worker, status=status,
                  fail_class=fc, turns=rec.get("turns"), wall_s=num(rec.get("wall_s"), 3),
                  inference_s=num(rec.get("inference_s"), 3), tool_s=num(rec.get("tool_s"), 3),
                  tools_live=live_tools, tools_unhooked=unhooked_tools, **q)

    # ---- per-event builders (explicit fields only) ----
    def request(self, job_id, worker, turn, r):
        self.emit("request", job_id=job_id, worker=worker, turn=turn, http=r.get("http"),
                  finish=tok(r.get("finish")), error=tok(r.get("error")),
                  err_detail=tok(r.get("error_detail")),
                  ttft_ms=ms(r.get("t_send"), r.get("t_first")), total_ms=ms(r.get("t_send"), r.get("t_end")),
                  prompt_n=r.get("prompt_n"), predicted_n=r.get("predicted_n"))

    def tool(self, job_id, worker, name, args, ok, err, t0, out):
        known = tok(name) in _load()["agent_loop"].TOOL_NAMES
        f = {"job_id": job_id, "worker": worker, "name": name if known else "unknown", "ok": ok,
             "err": err, "dur_ms": ms(t0, time.time())}
        if name in FILE_TOOLS and isinstance(args, dict):
            f["path"] = relpath(args.get("path", "."))
        if name == "write_file" and isinstance(args, dict) and isinstance(args.get("content"), str):
            f["chars"] = len(args["content"])
        if name == "read_file" and ok and isinstance(out, str):
            f["chars"] = len(out)
        self.emit("tool", **f)

    def verify(self, job_id, worker, res, t0):
        ok, fc = res
        self.emit("verify", job_id=job_id, worker=worker, verified=bool(ok), fail_class=tok(fc),
                  verify_ms=ms(t0, time.time()))

    # ---- GPU: read from the existing Sampler.samples list, never call the board ----
    def register_sampler(self, s):
        with self._lock:
            self._samplers.append([s, 0])
            self._arm_ran = True

    def flush_gpu(self, final=False):
        with self._lock:
            entries = list(self._samplers)
        for entry in entries:
            s, idx = entry
            samples = s.samples
            n = len(samples)
            for smp in samples[idx:n]:
                self.emit("gpu", sample_t=num(smp.get("t"), 3), util=num(smp.get("util"), 0),
                          w=num(smp.get("w"), 1), mem_mib=num(smp.get("mem_mib"), 0),
                          mem_total_mib=num(smp.get("mem_total_mib"), 0), temp=num(smp.get("temp"), 0))
            entry[1] = n
        if final:
            with self._lock:
                self._sampler_errors = sum(e[0].errors for e in self._samplers)
                self._samplers = []

    def arm_end(self, rc, args):
        out = os.path.join(args.out_dir, f"arm-S{args.slots}-rep{args.rep}.json")
        status, n, ver, nr = None, None, None, None
        try:
            with open(out, encoding="utf-8") as fh:
                d = json.load(fh)
            sess = d.get("sessions", [])
            status, n = tok(d.get("status")), len(sess)
            ver = sum(1 for x in sess if x.get("verified"))
            nr = len(d.get("not_run", []))
        except (OSError, ValueError, AttributeError):
            pass
        self.emit("arm_end", rc=rc if isinstance(rc, int) else None, status=status, ran=self._arm_ran,
                  n_sessions=n, verified=ver, not_run=nr, sampler_errors=self._sampler_errors)


# ---- hooks ----

def install(journal, gpu_poll_s=0.5):
    """Swap the harness call sites for observing wrappers. Undo with uninstall()."""
    global _J
    if _patches:
        raise RuntimeError("observe already installed")
    m = _load()
    ra, al, tel = m["run_arm"], m["agent_loop"], m["telemetry"]
    ToolError = al.ToolError
    _J = journal

    def patch(obj, attr, fn):
        _patches.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, fn)

    orig_arm, orig_pf, orig_rs = ra.run_arm, ra.preflight, ra.run_session
    orig_sc, orig_rt, orig_vf = al.stream_chat, al.run_tool, al.verify
    orig_start = tel.Sampler.start

    def arm_hook(args):
        _safe(journal.arm_start, args)
        rc = None
        try:
            rc = orig_arm(args)
            return rc
        finally:
            journal._stop.set()
            if journal._th is not None:
                journal._th.join(timeout=5)
            journal.flush_gpu(final=True)
            _safe(journal.arm_end, rc, args)

    def pf_hook(base, slots, telemetry, min_free_mib):
        res = orig_pf(base, slots, telemetry, min_free_mib)
        _safe(journal.preflight, res[0], res[1])
        return res

    def job_hook(job, base_url, alias, workdir, cfg):
        worker = journal.worker_for(threading.current_thread().name)
        jid = job.get("job_id") if isinstance(job, dict) else None
        _safe(journal.job_start, job, worker)
        _tl.job, _tl.worker, _tl.turn, _tl.live_tools = jid, worker, 0, 0
        rec = None
        try:
            rec = orig_rs(job, base_url, alias, workdir, cfg)
            return rec
        finally:
            live = _tl.live_tools
            unhooked = (len(rec.get("tools", [])) - live) if rec is not None else None
            _safe(journal.job_end, job, worker, rec, unhooked, live)
            _tl.job = None

    def sc_hook(base_url, payload, timeout_s):
        r = orig_sc(base_url, payload, timeout_s)
        if getattr(_tl, "job", None) is not None:
            _tl.turn += 1
            _safe(journal.request, _tl.job, _tl.worker, _tl.turn, r)
        return r

    def rt_hook(name, args, workdir):
        t0 = time.time()
        ok, err, out = True, None, None
        try:
            out = orig_rt(name, args, workdir)
            return out
        except BaseException as exc:
            ok = False
            err = "rejected" if isinstance(exc, ToolError) else type(exc).__name__
            raise
        finally:
            if getattr(_tl, "job", None) is not None:
                _tl.live_tools += 1
                _safe(journal.tool, _tl.job, _tl.worker, name, args, ok, err, t0, out)

    def vf_hook(workdir, family, seed):
        t0 = time.time()
        res = orig_vf(workdir, family, seed)
        if getattr(_tl, "job", None) is not None:
            _safe(journal.verify, _tl.job, _tl.worker, res, t0)
        return res

    def start_hook(self, *a, **k):
        _safe(journal.register_sampler, self)
        return orig_start(self, *a, **k)

    patch(ra, "run_arm", arm_hook)
    patch(ra, "preflight", pf_hook)
    patch(ra, "run_session", job_hook)
    patch(al, "stream_chat", sc_hook)
    patch(al, "run_tool", rt_hook)
    patch(al, "verify", vf_hook)
    patch(tel.Sampler, "start", start_hook)
    journal.start_poller(gpu_poll_s)


def uninstall():
    global _J
    while _patches:
        obj, attr, orig = _patches.pop()
        setattr(obj, attr, orig)
    _J = None


# ---- viewer: text summary of a journal (CPU only) ----

def _pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))]


def _lat(vals):
    """p50 always; p95 withheld below 20 observations (harness convention)."""
    p50 = _pct(vals, 50)
    p95 = _pct(vals, 95) if len(vals) >= 20 else "withheld"
    return f"n={len(vals)} p50={p50} p95={p95}"


def summarise(path):
    evs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                evs.append(json.loads(line))
    out = [f"events={len(evs)}"]
    for e in evs:
        if e["ev"] == "arm_end":
            out.append(f"arm: status={e.get('status')} ran={e.get('ran')} verified {e.get('verified')}/"
                       f"{e.get('n_sessions')} not_run={e.get('not_run')} sampler_errors={e.get('sampler_errors')}")
    workers = {}
    for e in evs:
        if e["ev"] in ("job_start", "job_end", "tool", "verify") and "worker" in e:
            w = workers.setdefault(e["worker"], {"started": 0, "ended": 0, "verified": 0, "failed": 0,
                                                 "tools": {}, "tool_err": 0})
            if e["ev"] == "job_start":
                w["started"] += 1
            elif e["ev"] == "job_end":
                w["ended"] += 1
                w["verified" if e["status"] == "verified" else "failed"] += 1
            elif e["ev"] == "tool":
                w["tools"][e["name"]] = w["tools"].get(e["name"], 0) + 1
                w["tool_err"] += 0 if e.get("ok") else 1
    for wid in sorted(workers):
        w = workers[wid]
        tools = ", ".join(f"{k}:{v}" for k, v in sorted(w["tools"].items()))
        out.append(f"worker {wid}: jobs {w['ended']}/{w['started']} ended, verified {w['verified']}, "
                   f"failed {w['failed']}, tools [{tools}] rejected={w['tool_err']}")
    reqs = [e for e in evs if e["ev"] == "request"]
    out.append("requests: errors=" + str(sum(1 for r in reqs if r.get("error"))))
    out.append("  ttft_ms " + _lat([r["ttft_ms"] for r in reqs if r.get("ttft_ms") is not None]))
    out.append("  total_ms " + _lat([r["total_ms"] for r in reqs if r.get("total_ms") is not None]))
    gpu = [e for e in evs if e["ev"] == "gpu"]
    if gpu:
        mw = [g["w"] for g in gpu if g.get("w") is not None]
        mu = [g["util"] for g in gpu if g.get("util") is not None]
        last = gpu[-1]
        out.append(f"gpu: n={len(gpu)} mean_util={round(sum(mu)/len(mu),1) if mu else None} "
                   f"mean_w={round(sum(mw)/len(mw),1) if mw else None} last util={last.get('util')} "
                   f"w={last.get('w')} mem_mib={last.get('mem_mib')}/{last.get('mem_total_mib')}")
    jobs = [e for e in evs if e["ev"] in ("job_start", "job_end")]
    if jobs:
        last = jobs[-1]
        out.append(f"queue (last job event): queued={last.get('queued')} running={last.get('running')} "
                   f"done={last.get('done')}")
    je = [e for e in evs if e["ev"] == "journal_end"]
    out.append(f"dropped={je[-1]['dropped'] if je else 'no journal_end'}")
    return "\n".join(out)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--summarise"] and len(argv) == 2:
        print(summarise(argv[1]))
        return 0
    if "--" not in argv:
        print("usage: observe.py --journal FILE [--gpu-poll S] -- <run_arm.py args>\n"
              "       observe.py --summarise FILE", file=sys.stderr)
        return 2
    i = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--journal", required=True)
    p.add_argument("--gpu-poll", type=float, default=0.5)
    own = p.parse_args(argv[:i])
    journal = Journal(own.journal)
    install(journal, gpu_poll_s=own.gpu_poll)
    try:
        return _load()["run_arm"].main(argv[i + 1:])
    finally:
        uninstall()
        journal.close()


if __name__ == "__main__":
    sys.exit(main())
