#!/usr/bin/env python3
"""Speed leg for the Qwen4-35B-A3B UD-Q4_K_M full pass (item 9e0), SERVED decode through llama-server.

Why served and not llama-bench: the qwen4 build tree (~/llama.cpp-qwen4, master 72a780e6a, build 12974) ships
llama-server, llama-cli, llama-quantize only; llama-bench is not built and the item may not rebuild.
So the speed leg uses the served path: one llama-server per configuration, a filler prompt of the depth asked,
256 greedy decoded tokens, timings from the server's own response object, VRAM and RSS of THIS server pid.

Configurations (one server each):
  kv     : f16 and q8_0 KV, depths 0 / 8192 / 32768 / 65536, no drafting        (the board-regime KV pair)
  mtp    : f16 KV, --spec-type draft-mtp with --spec-draft-n-max 1 / 2 / 3, depths 0 / 8192    (drafting, acceptance)
  cmp    : (comparator, --cmp) Qwen3.8-27B Q6_K, f16 KV, depths 0 / 65536, no drafting, SAME harness and build
Every server carries the maker's layout flags: --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU.

usage: q4_speed.py --model M --bin B --out DIR [--cmp-model M6 --cmp-ctx 65536] [--ctx 66560] [--port 8211]
                   [--deadline-epoch E] [--only kv,mtp,cmp] [--decode 256] [--depths 0,8192,32768,65536]
exit 0 = all configurations done, 3 = deadline reached (resumable: finished configurations are kept), 2 = bad args.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

LAYOUT = ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]


def smi(*args):
    try:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return ""


def pid_mib(pid):
    for line in smi("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits").splitlines():
        a = [x.strip() for x in line.split(",")]
        if len(a) == 2 and a[0] == str(pid) and a[1].isdigit():
            return int(a[1])
    return None


def card_mib():
    v = smi("--query-gpu=memory.used", "--format=csv,noheader,nounits").strip().splitlines()
    return int(v[0]) if v and v[0].strip().isdigit() else -1


def rss_mib(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        return None
    return None


def cache_mib():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("Cached:"):
                return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        return None
    return None


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.peak, self.ev = pid, 0, threading.Event()

    def run(self):
        while not self.ev.is_set():
            v = pid_mib(self.pid)
            if v:
                self.peak = max(self.peak, v)
            self.ev.wait(0.5)


def http(url, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"{}")


FILLER = ("The quick brown fox jumps over the lazy dog while the cat watches from the old stone wall. " * 4000)  # rev 2 (A2): 4000 reps = ~76k tokens; the rev-1 2000 reps gave only ~38k, so depths above 38k were truncated


def run_config(a, name, model, extra, depths, decode, log, layout=True):
    """start one server, run every depth once (greedy), stop it. returns list of records."""
    cmd = [a.bin, "-m", model, "--port", str(a.port), "--n-gpu-layers", "99", "--host", "127.0.0.1", "--jinja",
           "--ctx-size", str(a.ctx), "--fit", "off", "--log-timestamps"] + (LAYOUT if layout else []) + extra
    env = dict(os.environ)
    lf = open(log, "a")
    lf.write(f"\n===== {name} {time.strftime('%F %T')} cmd: {' '.join(cmd[1:])}\n"); lf.flush()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    smp = Sampler(p.pid); smp.start()
    recs = []
    try:
        t0 = time.time(); up = False
        while time.time() - t0 < 420:
            if p.poll() is not None:
                break
            try:
                st, j = http(f"http://127.0.0.1:{a.port}/health", timeout=3)
                if st == 200 and str(j.get("status", "")).lower() == "ok":
                    up = True; break
            except Exception:
                pass
            time.sleep(1.5)
        load_s = round(time.time() - t0, 1)
        if not up:
            return {"config": name, "load_failed": True, "load_s": load_s, "reason": "no health (see server log)"}, recs
        cache_before = cache_mib()
        vram_loaded = pid_mib(p.pid)
        try:
            st, props = http(f"http://127.0.0.1:{a.port}/props", timeout=10)
            params = (props.get("default_generation_settings") or {}).get("params", {})
            n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        except Exception:
            params, n_ctx = {}, None
        st, tk = http(f"http://127.0.0.1:{a.port}/tokenize", {"content": FILLER, "add_special": False}, 120)
        ids_all = tk["tokens"]
        for d in depths:
            if d == 0:
                body = {"prompt": "Write one sentence about the sea.", "n_predict": decode, "temperature": 0, "cache_prompt": False}
            else:
                if d + decode + 16 > a.ctx:
                    recs.append({"config": name, "depth": d, "skipped": f"depth + decode exceeds -c {a.ctx}"}); continue
                if len(ids_all) < d:
                    recs.append({"config": name, "depth": d, "error": f"filler {len(ids_all)} tokens < depth {d} (A2 guard)"}); continue
                body = {"prompt": ids_all[:d], "n_predict": decode, "temperature": 0, "cache_prompt": False}
            smp.peak = 0
            t1 = time.time()
            try:
                st, r = http(f"http://127.0.0.1:{a.port}/completion", body, 1800)
            except Exception as ex:
                recs.append({"config": name, "depth": d, "error": repr(ex)[:200]}); continue
            wall = round(time.time() - t1, 2)
            tm = r.get("timings") or {}
            rec = {"config": name, "depth": d, "http": st, "prompt_n": tm.get("prompt_n", r.get("tokens_evaluated")),
                   "predicted_n": tm.get("predicted_n", r.get("tokens_predicted")),
                   "decode_tps": round(tm.get("predicted_per_second") or 0, 2) or None,
                   "prompt_tps": round(tm.get("prompt_per_second") or 0, 2) or None,
                   "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                   "wall_s": wall, "vram_loaded_mib": vram_loaded, "vram_peak_mib": smp.peak or None,
                   "rss_mib": rss_mib(p.pid), "cache_before_mib": cache_before, "cache_after_mib": cache_mib(),
                   "stop": r.get("stop_type") or r.get("stop"), "text_sha": __import__("hashlib").sha256((r.get("content") or "").encode()).hexdigest()[:16]}
            if rec["draft_n"]:
                rec["acceptance"] = round(rec["draft_n_accepted"] / rec["draft_n"], 4) if rec["draft_n_accepted"] is not None else None
            recs.append(rec)
            print(f"[speed] {name} depth {d}: {rec['decode_tps']} tok/s decode, prompt {rec['prompt_n']} tok, peak {rec['vram_peak_mib']} MiB", flush=True)
        return {"config": name, "load_failed": False, "load_s": load_s, "n_ctx": n_ctx, "params": {k: params.get(k) for k in ("temperature", "top_p", "top_k", "min_p")},
                "vram_loaded_mib": vram_loaded}, recs
    finally:
        smp.ev.set(); smp.join(timeout=3)
        try:
            p.terminate(); p.wait(timeout=25)
        except Exception:
            p.kill(); p.wait(timeout=15)
        lf.close()
        for _ in range(60):
            if 0 <= card_mib() < 1500:
                break
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cmp-model", default="")
    ap.add_argument("--ctx", type=int, default=66560)
    ap.add_argument("--cmp-ctx", type=int, default=66560)
    ap.add_argument("--port", type=int, default=8211)
    ap.add_argument("--deadline-epoch", type=int, default=0)
    ap.add_argument("--only", default="kv,mtp,cmp,served")
    ap.add_argument("--decode", type=int, default=256)
    ap.add_argument("--depths", default="0,8192,32768,65536")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res_p = os.path.join(a.out, "speed.json")
    res = json.load(open(res_p)) if os.path.exists(res_p) else {"configs": {}, "records": []}
    log = os.path.join(a.out, "speed-servers.log")
    depths = [int(x) for x in a.depths.split(",")]
    plan = []
    only = set(a.only.split(","))
    if "kv" in only:
        plan += [("f16_kv", a.model, [], depths), ("q8_0_kv", a.model, ["-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"], depths)]
    if "mtp" in only:
        for n in (1, 2, 3):
            plan.append((f"mtp_n{n}_f16", a.model, ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)], [0, 8192]))
    if "cmp" in only and a.cmp_model:
        plan.append(("cmp_q6k_f16", a.cmp_model, [], [0, 65536], False))
    if "served" in only:
        # as-served (rev 2, A2): MTP drafting, draft-n-max 2, f16 KV, depths 0 and 64k, both files; acceptance recorded per record
        mtp2 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
        plan.append(("served_q4_mtp2_f16", a.model, mtp2, [0, 65536], True))
        if a.cmp_model:
            plan.append(("served_q6_mtp2_f16", a.cmp_model, mtp2, [0, 65536], False))
    for item in plan:
        name, model, extra, ds = item[:4]
        layout = item[4] if len(item) > 4 else True
        if name in res["configs"] and res["configs"][name].get("done"):
            continue
        if a.deadline_epoch and time.time() > a.deadline_epoch - 300:
            print(f"[speed] deadline near, stopping before {name} (resumable)", flush=True)
            json.dump(res, open(res_p, "w"), indent=1)
            return 3
        is_cmp = name.startswith("cmp") or name.startswith("served_q6")
        ctx = a.cmp_ctx if is_cmp else a.ctx
        if is_cmp:
            a.ctx_saved = a.ctx; a.ctx = ctx
        head, recs = run_config(a, name, model, extra, ds, a.decode, log, layout=layout)
        if is_cmp:
            a.ctx = a.ctx_saved
        head["done"] = True
        res["configs"][name] = head
        res["records"] = [r for r in res["records"] if r.get("config") != name] + recs
        res["model_file"] = a.model
        json.dump(res, open(res_p, "w"), indent=1)
    res["complete"] = True
    json.dump(res, open(res_p, "w"), indent=1)
    print("[speed] DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
