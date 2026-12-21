"""One arm = one server slot count, replaying the same fixed job list.

Resumable at arm boundaries: a finished arm JSON is skipped on re-run.
Writes arm-S<slots>-rep<rep>.json atomically; per-session records also go to a jsonl (audit).
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_loop import run_session  # noqa: E402
from tasks import FAMILIES  # noqa: E402
from telemetry import Sampler, summarise  # noqa: E402


def job_list(n_jobs, rep):
    """Same job ids and task seeds on every arm: paired by job."""
    jobs = []
    for i in range(n_jobs):
        fam = FAMILIES[i % len(FAMILIES)]
        jobs.append({"job_id": f"r{rep}-j{i:02d}", "family": fam, "seed": 1000 * rep + i})
    return jobs


def get_json(base, path):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=10) as r:
        return json.loads(r.read())


def preflight(base, slots, telemetry, min_free_mib):
    """Health, slot count (agent slots + probe slot), memory headroom. Returns (ok, detail dict)."""
    d = {"health": None, "slots": None, "mem": None, "problems": []}
    try:
        h = get_json(base, "/health")
        d["health"] = h.get("status", "unknown")
        if d["health"] != "ok":
            d["problems"].append(f"health={d['health']}")
    except Exception as exc:
        d["problems"].append(f"health_unreachable:{type(exc).__name__}")
        return False, d
    try:
        sl = get_json(base, "/slots")
        d["slots"] = len(sl)
        if len(sl) != slots + 1:
            d["problems"].append(f"slots={len(sl)} want {slots + 1} (agents + probe)")
    except Exception as exc:
        d["problems"].append(f"slots_unreadable:{type(exc).__name__}")
    try:
        t = telemetry()
        d["mem"] = {"used_mib": t["mem_mib"], "total_mib": t["mem_total_mib"]}
        free = t["mem_total_mib"] - t["mem_mib"]
        d["free_mib"] = free
        if free < min_free_mib:
            d["problems"].append(f"free {free:.0f} MiB < floor {min_free_mib} MiB")
    except Exception as exc:
        d["problems"].append(f"telemetry_unreadable:{type(exc).__name__}")
    return (not d["problems"]), d


def run_arm(args):
    out_path = os.path.join(args.out_dir, f"arm-S{args.slots}-rep{args.rep}.json")
    if os.path.exists(out_path):
        with open(out_path) as fh:
            prev = json.load(fh)
        if prev.get("status") == "complete":
            print(f"SKIP {out_path} (complete)")
            return 0
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = {"wall_budget_s": args.wall_budget_s, "max_turns": args.max_turns,
           "per_turn_max_tokens": args.per_turn_max_tokens, "max_nudges": 2,
           "request_timeout_s": args.request_timeout_s}
    sampler_kind = args.telemetry
    tele_fn = (lambda: __import__("telemetry").read_nvidia()) if sampler_kind == "nvidia" \
        else (lambda: __import__("telemetry").read_mock(args.base_url))
    ok, pf = preflight(args.base_url, args.slots, tele_fn, args.min_free_mib)
    result = {"arm": f"S{args.slots}", "slots": args.slots, "rep": args.rep, "base_url": args.base_url,
              "alias": args.alias, "jobs_expected": args.jobs, "per_session_ctx": args.per_session_ctx,
              "cfg": cfg, "preflight": pf, "sessions": [], "status": None, "not_run": []}
    if not ok:
        memory_only = len(pf['problems']) == 1 and pf['problems'][0].startswith('free ')
        result['status'] = 'not_fit' if memory_only else 'preflight_failed'
        result['reason'] = '; '.join(pf['problems'])
        _atomic(out_path, result)
        print(f"PREFLIGHT FAILED {pf['problems']} -> {out_path}")
        return 0 if memory_only else 2

    jobs = job_list(args.jobs, args.rep)
    sampler = Sampler(sampler_kind, base_url=args.base_url, period_s=args.sample_s).start()
    jsonl = out_path.replace(".json", ".sessions.jsonl")
    import tempfile
    attempt = tempfile.mkdtemp(prefix=f'S{args.slots}-rep{args.rep}-', dir=args.out_dir)
    result['attempt_dir'] = os.path.basename(attempt)
    if os.path.exists(jsonl):
        os.rename(jsonl, os.path.join(attempt, 'previous.sessions.jsonl'))
    if os.path.exists(out_path):
        os.rename(out_path, os.path.join(attempt, 'previous.arm.json'))
    t_arm0 = time.time()

    def one(job):
        if time.time() >= args.deadline_epoch:
            return {"job_id": job["job_id"], "not_run": True}
        wd = os.path.join(attempt, job['job_id'])
        remaining = args.deadline_epoch - time.time()
        if remaining <= 1:
            return {'job_id':job['job_id'], 'not_run':True}
        local_cfg = dict(cfg, wall_budget_s=min(cfg['wall_budget_s'], remaining))
        return run_session(job, args.base_url, args.alias, wd, local_cfg)

    with cf.ThreadPoolExecutor(max_workers=args.slots) as ex:
        for rec in ex.map(one, jobs):
            if rec.get("not_run"):
                result["not_run"].append(rec["job_id"])
                continue
            result["sessions"].append(rec)
            with open(jsonl, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
    t_arm1 = time.time()
    samples = sampler.stop()
    result["t_arm0"], result["t_arm1"] = t_arm0, t_arm1
    result["telemetry"] = summarise(samples, t_arm0, t_arm1)
    result["telemetry"]["sampler_errors"] = sampler.errors
    result["telemetry"]["kind"] = sampler_kind
    result['samples'] = samples
    result['status'] = 'partial_deadline' if result['not_run'] or t_arm1 >= args.deadline_epoch else 'complete'
    _atomic(out_path, result)
    v = sum(1 for s in result["sessions"] if s.get("verified"))
    print(f"ARM S{args.slots} rep{args.rep}: {v}/{len(result['sessions'])} verified, "
          f"not_run={len(result['not_run'])}, status={result['status']} -> {out_path}")
    return 3 if result['status'] == 'partial_deadline' else 0


def _atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--alias", default="qwen4-9e0")
    p.add_argument("--slots", type=int, required=True, help="agent sessions in flight (server has slots+1)")
    p.add_argument("--rep", type=int, default=1)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--deadline-epoch", type=float, default=float("inf"))
    p.add_argument("--telemetry", choices=["nvidia", "mock"], default="nvidia")
    p.add_argument("--min-free-mib", type=float, default=1200)
    p.add_argument("--wall-budget-s", type=float, default=240)
    p.add_argument("--request-timeout-s", type=float, default=200)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--per-turn-max-tokens", type=int, default=1024)
    p.add_argument("--per-session-ctx", type=int, default=32768)
    p.add_argument("--sample-s", type=float, default=1.0)
    args = p.parse_args(argv)
    return run_arm(args)


if __name__ == "__main__":
    sys.exit(main())
