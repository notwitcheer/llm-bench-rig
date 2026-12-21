#!/usr/bin/env python3
"""CPU-only tests for observe.py. Runs the REAL run_arm / agent_loop / telemetry code paths.

Fakes (test-only, in-process, no network, no GPU, no sockets):
  - agent_loop.stream_chat -> scripted tool-calling model (per job plan, real tool/verify path)
  - telemetry.read_nvidia  -> synthetic board numbers (counted, so we can prove observe adds no reads)
  - run_arm.preflight      -> always ok (no HTTP health check)

Run: python3 test_observe.py        (exit 0 = all checks passed)
"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True  # do not write __pycache__ into the sibling harness dir
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import observe  # noqa: E402

M = observe._load()
ra, al, tel, tasks = M["run_arm"], M["agent_loop"], M["telemetry"], M["tasks"]
FAILS = []
JOBS, REP = 12, 1
JOB_LIST = ra.job_list(JOBS, REP)
BY_ID = {j["job_id"]: j for j in JOB_LIST}
FORBIDDEN_KEYS = {"content", "arguments", "text", "response", "calls", "messages", "payload", "base_url",
                  "out_dir", "workdir", "request", "tool_calls", "summary", "error_detail_text", "wd"}
PLANS = {2: ["list", "badjson", "read", "write", "finish"],      # bad JSON args: not seen by run_tool hook
         4: ["list", "rejected", "read", "write", "finish"],     # path escape rejected by the real tool
         9: ["list", "rejected", "read", "write", "finish"],
         3: ["list", "read", "wrong", "finish"],                 # verifier -> wrong_output
         11: ["list", "read", "wrong", "finish"]}
DEFAULT_PLAN = ["list", "read", "write", "finish"]
_reads = [0]
_rlock = threading.Lock()


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond or not detail else "  " + str(detail)[:300]))
    if not cond:
        FAILS.append(name)


def fake_read_nvidia():
    with _rlock:
        _reads[0] += 1
        k = _reads[0]
    return {"w": 300.0 + k % 7, "mem_mib": 20000.0 + k, "mem_total_mib": 32607.0, "util": float(k % 100), "temp": 60.0}


def fake_preflight(base, slots, telemetry, min_free_mib):
    return True, {"health": "ok", "slots": slots + 1, "mem": None, "problems": [], "free_mib": 30000.0}


def fake_stream(base_url, payload, timeout_s):
    t_send = time.time()
    time.sleep(0.03)
    msgs = payload["messages"]
    user = next(m["content"] for m in msgs if m["role"] == "user")
    jid = re.search(r"JOB: (r\d+-j\d+)", user).group(1)
    job = BY_ID[jid]
    i = int(jid.split("-j")[1])
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    step = len(tool_msgs)
    base = {"t_send": t_send, "t_first": t_send + 0.01, "t_end": time.time(), "http": 200, "finish": "tool_calls",
            "prompt_ms": 5.0, "predicted_ms": 9.0, "prompt_n": 120, "predicted_n": 17, "content": "",
            "tool_calls": {}, "error": None}
    if i == 7 and step == 0:
        return dict(base, http=500, finish=None, error="http_500", error_detail="HTTPError", t_first=None)
    _, name, gold, _ = tasks.build(job["family"], job["seed"])
    action = (PLANS.get(i, DEFAULT_PLAN))[step]
    # first file name comes from the list_dir result (tool message 0); only read after a listing
    first = tool_msgs[0]["content"].splitlines()[0] if tool_msgs else ""
    cname, args = {
        "list": ("list_dir", "{}"),
        "read": ("read_file", json.dumps({"path": first})),
        "rejected": ("read_file", json.dumps({"path": "../x"})),
        "badjson": ("read_file", "{bad"),
        "write": ("write_file", json.dumps({"path": name, "content": gold})),
        "wrong": ("write_file", json.dumps({"path": name, "content": "wrong"})),
        "finish": ("finish", json.dumps({"summary": "done"})),
    }[action]
    return dict(base, tool_calls={0: {"id": f"c{step}", "name": cname, "arguments": args}})


def arm_argv(out_dir):
    return ["--base-url", "http://fake.invalid:0", "--slots", "2", "--rep", str(REP), "--jobs", str(JOBS),
            "--out-dir", out_dir, "--telemetry", "nvidia", "--sample-s", "0.1", "--wall-budget-s", "30",
            "--min-free-mib", "1000"]


def arm_json(out_dir):
    with open(os.path.join(out_dir, f"arm-S2-rep{REP}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def read_complete(path):
    try:
        data = open(path, encoding="utf-8").read()
    except FileNotFoundError:
        return []
    return [json.loads(x) for x in data.split("\n")[:-1] if x]


def observed_live(journal_path, out_dir):
    """Run observe.main in a thread and poll the journal file while the arm is still running."""
    box = {}

    def drive():
        with contextlib.redirect_stdout(io.StringIO()):
            box["rc"] = observe.main(["--journal", journal_path, "--gpu-poll", "0.05", "--", *arm_argv(out_dir)])
    th = threading.Thread(target=drive)
    th.start()
    live_seen = False
    while th.is_alive():
        kinds = [e["ev"] for e in read_complete(journal_path)]
        if "job_end" in kinds and "arm_end" not in kinds:
            live_seen = True
        time.sleep(0.02)
    th.join()
    return box.get("rc"), live_seen


def walk_keys(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            acc.add(k)
            walk_keys(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            walk_keys(v, acc)
    return acc


def walk_strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_strings(v)
    elif isinstance(obj, str):
        yield obj


def sanitiser_checks():
    check("tok accepts plain token", observe.tok("qwen4-9e0") == "qwen4-9e0")
    check("tok rejects spaces/slashes", observe.tok("a b") is None and observe.tok("/x") is None)
    check("relpath keeps plain relative name", observe.relpath("out/answer.txt") == "out/answer.txt")
    check("relpath rejects absolute", observe.relpath("/etc/passwd") == "redacted")
    check("relpath rejects traversal", observe.relpath("../x") == "redacted")
    check("relpath rejects non-string", observe.relpath(None) == "redacted")
    check("relpath rejects over-long", observe.relpath("a" * 120) == "redacted")


def run_tests(scratch):
    sanitiser_checks()
    plain_dir, obs_dir = os.path.join(scratch, "plain"), os.path.join(scratch, "observed")
    jpath = os.path.join(scratch, "journal.jsonl")

    # 1. baseline: real arm, no observer
    with contextlib.redirect_stdout(io.StringIO()):
        rc_plain = ra.main(arm_argv(plain_dir))
    plain = arm_json(plain_dir)

    # 2. observed arm, live-polled
    _reads[0] = 0
    rc_obs, live_seen = observed_live(jpath, obs_dir)
    obs = arm_json(obs_dir)
    reads_during_obs = _reads[0]
    check("baseline arm rc 0 and complete", rc_plain == 0 and plain["status"] == "complete", (rc_plain, plain["status"]))
    check("observed arm rc 0 and complete", rc_obs == 0 and obs["status"] == "complete", (rc_obs, obs.get("status")))
    check("live: job_end visible before arm_end was written", live_seen)

    def sig(d):
        return sorted((s["job_id"], s.get("verified"), s.get("fail_class"), s.get("turns"),
                       [t["name"] for t in s["tools"]], [t["ok"] for t in s["tools"]], len(s["requests"]))
                      for s in d["sessions"])
    check("observer does not change results (paired sessions identical)", sig(plain) == sig(obs))
    check("observed arm has 12 sessions", len(obs["sessions"]) == JOBS, len(obs["sessions"]))
    n_ver = sum(1 for s in obs["sessions"] if s.get("verified"))
    check("verified count is 9 (3 scripted failures)", n_ver == 9, n_ver)
    fc = {s["job_id"]: s.get("fail_class") for s in obs["sessions"] if not s.get("verified")}
    check("failure classes as scripted", fc == {"r1-j03": "wrong_output", "r1-j11": "wrong_output",
                                                "r1-j07": "http_500"}, fc)

    # 3. journal integrity
    raw = open(jpath, encoding="utf-8").read()
    lines = [x for x in raw.split("\n") if x]
    evs = [json.loads(x) for x in lines]
    check("every journal line is valid JSON", len(evs) == len(lines) and len(evs) > 0, len(evs))
    check("seq strictly increasing from 1", [e["seq"] for e in evs] == list(range(1, len(evs) + 1)))
    cnt = {}
    for e in evs:
        cnt[e["ev"]] = cnt.get(e["ev"], 0) + 1
    check("one arm_start and one arm_end", cnt.get("arm_start") == 1 and cnt.get("arm_end") == 1, cnt)
    check("12 job_start and 12 job_end", cnt.get("job_start") == JOBS and cnt.get("job_end") == JOBS, cnt)
    check("verify events 11 (http_500 job never reaches finish)", cnt.get("verify") == 11, cnt.get("verify"))
    check("verify events carry 9 verified", sum(1 for e in evs if e["ev"] == "verify" and e["verified"]) == 9)
    n_req = sum(len(s["requests"]) for s in obs["sessions"])
    check("request events == requests in arm record", cnt.get("request") == n_req, (cnt.get("request"), n_req))
    tools_rec = sum(len(s["tools"]) for s in obs["sessions"])
    tool_ev = [e for e in evs if e["ev"] == "tool"]
    unhooked = sum(e["tools_unhooked"] for e in evs if e["ev"] == "job_end")
    check("live tool events + unhooked == tool calls in arm record",
          len(tool_ev) + unhooked == tools_rec, (len(tool_ev), unhooked, tools_rec))
    check("bad-JSON call is counted as unhooked on job 2 (not as a tool event)",
          [e["tools_unhooked"] for e in evs if e["ev"] == "job_end" and e["job_id"] == "r1-j02"] == [1] and unhooked == 1,
          unhooked)
    rej = [e for e in tool_ev if e.get("path") == "redacted"]
    check("path-escape rejected: 2 events, ok False, err rejected",
          len(rej) == 2 and all(e["ok"] is False and e["err"] == "rejected" and e["name"] == "read_file" for e in rej), rej)
    check("tool names all whitelisted", all(e["name"] in al.TOOL_NAMES for e in tool_ev))
    wr = [e for e in tool_ev if e["name"] == "write_file" and e["ok"]]
    check("write_file events record char count, not content",
          wr and all(isinstance(e.get("chars"), int) and "content" not in e for e in wr), wr[:1])
    arm_end = [e for e in evs if e["ev"] == "arm_end"][0]
    check("arm_end matches arm record", arm_end["status"] == "complete" and arm_end["ran"] is True
          and arm_end["verified"] == 9 and arm_end["n_sessions"] == JOBS and arm_end["sampler_errors"] == 0, arm_end)

    # queue and workers
    starts = [e for e in evs if e["ev"] == "job_start"]
    ends = {e["job_id"]: e for e in evs if e["ev"] == "job_end"}
    check("max running <= slots and reaches 2", max(e["running"] for e in starts) == 2 and
          all(e["running"] <= 2 for e in starts), [e["running"] for e in starts])
    check("worker ids are 0..slots-1", {e["worker"] for e in starts} == {0, 1})
    check("job_start and job_end on same worker",
          all(ends[e["job_id"]]["worker"] == e["worker"] for e in starts))
    check("queued counts down to 0", starts[-1]["queued"] == 0 and starts[0]["queued"] == JOBS - 1, (starts[0]["queued"], starts[-1]["queued"]))

    # GPU: from the existing sampler, not new reads
    gpu = [e for e in evs if e["ev"] == "gpu"]
    samples = obs["samples"]
    check("gpu events == sampler samples of the arm", len(gpu) == len(samples) and len(gpu) >= 3, (len(gpu), len(samples)))
    check("observer added no board reads (reads == samples)", reads_during_obs == len(samples),
          (reads_during_obs, len(samples)))
    check("gpu fields present", all(all(g.get(k) is not None for k in ("util", "w", "mem_mib", "mem_total_mib"))
                                    for g in gpu))

    # privacy
    keys = walk_keys(evs, set())
    check("no forbidden keys in journal", not (keys & FORBIDDEN_KEYS), keys & FORBIDDEN_KEYS)
    strs = list(walk_strings(evs))
    check("no string over 80 chars", all(len(s) <= 80 for s in strs), max(map(len, strs)))
    check("no URL, host or scratch path in journal",
          not any(x in raw for x in ("http://", "https://", "127.0.0.1", "fake.invalid", scratch)))
    gold_lines = set()
    for j in JOB_LIST:
        _, _, gold, _ = tasks.build(j["family"], j["seed"])
        gold_lines |= {ln for ln in gold.splitlines() if len(ln.strip()) >= 6}
    leaked = [g for g in gold_lines if g in raw]
    check("no task output text in journal", not leaked, leaked[:2])

    # summary renders
    text = observe.summarise(jpath)
    check("summary renders per-worker lines", "worker 0:" in text and "worker 1:" in text, text)
    check("summary: one http error, zero drops", "requests: errors=1" in text and "dropped=0" in text, text)
    print("--- summarise output ---")
    print(text)
    print("------------------------")

    # 4. robustness: unwritable journal must not break the run
    bad_dir = os.path.join(scratch, "bad")
    with contextlib.redirect_stdout(io.StringIO()):
        rc_bad = observe.main(["--journal", os.path.join(scratch, "no", "such", "dir.jsonl"), "--",
                               *arm_argv(bad_dir)])
    check("unwritable journal path: arm still completes", rc_bad == 0 and arm_json(bad_dir)["status"] == "complete", rc_bad)

    # 5. install guard and clean uninstall
    orig = (ra.run_arm, ra.run_session, al.stream_chat, al.run_tool, al.verify, tel.Sampler.start)
    j = observe.Journal(os.path.join(scratch, "guard.jsonl"))
    observe.install(j, gpu_poll_s=0.5)
    try:
        observe.install(j)
        check("double install refused", False)
    except RuntimeError:
        check("double install refused", True)
    finally:
        observe.uninstall()
        j.close()
    restored = (ra.run_arm, ra.run_session, al.stream_chat, al.run_tool, al.verify, tel.Sampler.start)
    check("uninstall restores every patched attribute", all(a is b for a, b in zip(orig, restored)))

    # 6. CLI usage error
    with contextlib.redirect_stderr(io.StringIO()):
        check("CLI without -- returns 2", observe.main(["--journal", "x.jsonl"]) == 2)


def main():
    scratch = tempfile.mkdtemp(prefix="observe-test-")
    real = (al.stream_chat, tel.read_nvidia, ra.preflight)
    al.stream_chat, tel.read_nvidia, ra.preflight = fake_stream, fake_read_nvidia, fake_preflight
    try:
        run_tests(scratch)
    finally:
        al.stream_chat, tel.read_nvidia, ra.preflight = real
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
