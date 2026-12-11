#!/usr/bin/env python3
"""q4e_speed.py: unified OpenAI /v1/chat/completions decode + long-prompt prefill sweep for 9d8-qwen4-engines."""
import argparse, json, statistics, subprocess, time, urllib.request

PROMPTS = [
    ("conv", "Explain how a CPU cache line, false sharing, and NUMA locality interact when six worker threads update per-thread counters in a single array. Be concrete and thorough."),
    ("json", "Return a JSON object describing 14 fictional European rail routes with fields id, origin, destination, distance_km, stops (array of 4 cities), train_class, and notes. Output JSON only, no markdown fences."),
    ("code", "Write a single Python module implementing a thread-safe LRU cache with TTL expiry, hit/miss metrics, and a small self-test harness. Include concise docstrings and type hints."),
]


def vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def post_chat(url, payload, timeout=600):
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data, time.perf_counter() - t0


def make_long_text(target_tokens):
    base = (
        "Section {i}: On a single workstation GPU serving a sparse mixture-of-experts model, "
        "memory bandwidth during token decode is governed by active routed expert weights, "
        "attention key-value cache reads, and per-layer embedding lookups from host RAM. "
        "When drafting proposes multiple candidate tokens per verification pass, arithmetic intensity rises "
        "and the decode step shifts closer to compute-bound matrix tiles on tensor cores. "
    )
    n_sec = max(1, int(target_tokens / 68))
    chunks = [base.format(i=i) for i in range(1, n_sec + 1)]
    return "\n".join(chunks) + "\n\nQuestion: State the section number of the final section above in one short sentence."


def run_decode(url, model, reps, max_tokens, enable_thinking):
    post_chat(url, {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=180)
    rows = []
    tot_tok = 0
    tot_wall = 0.0
    tot_pred_ms = 0.0
    tot_draft_n = 0
    tot_draft_acc = 0
    peak_vram = vram_mib() or 0
    for pname, prompt in PROMPTS:
        for rep in range(1, reps + 1):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            data, dt = post_chat(url, payload, timeout=300)
            tim = data.get("timings") or {}
            usage = data.get("usage") or {}
            pred_n = tim.get("predicted_n") or usage.get("completion_tokens") or 0
            pred_ms = tim.get("predicted_ms")
            prompt_n = tim.get("prompt_n") or usage.get("prompt_tokens") or 0
            prompt_ms = tim.get("prompt_ms")
            draft_n = tim.get("draft_n") or 0
            draft_acc = tim.get("draft_n_accepted") or 0
            v = vram_mib() or 0
            if v > peak_vram:
                peak_vram = v
            srv_tps = (pred_n / (pred_ms / 1000.0)) if (pred_n and pred_ms and pred_ms > 0) else None
            wall_tps = (pred_n / dt) if (pred_n and dt > 0) else None
            rows.append({
                "prompt": pname, "rep": rep,
                "prompt_n": prompt_n, "prompt_ms": prompt_ms,
                "predicted_n": pred_n, "predicted_ms": pred_ms,
                "wall_s": round(dt, 4),
                "srv_tok_s": round(srv_tps, 2) if srv_tps is not None else None,
                "wall_tok_s": round(wall_tps, 2) if wall_tps is not None else None,
                "draft_n": draft_n, "draft_n_accepted": draft_acc,
                "finish_reason": data["choices"][0].get("finish_reason"),
                "vram_mib": v,
            })
            tot_tok += pred_n
            tot_wall += dt
            if pred_ms:
                tot_pred_ms += pred_ms
            tot_draft_n += draft_n
            tot_draft_acc += draft_acc
    srv_vals = [r["srv_tok_s"] for r in rows if r["srv_tok_s"] is not None]
    wall_vals = [r["wall_tok_s"] for r in rows if r["wall_tok_s"] is not None]
    return {
        "rows": rows,
        "total_tokens": tot_tok,
        "total_wall_s": round(tot_wall, 3),
        "weighted_wall_tok_s": round(tot_tok / tot_wall, 2) if tot_wall > 0 else None,
        "weighted_srv_tok_s": round(tot_tok / (tot_pred_ms / 1000.0), 2) if tot_pred_ms > 0 else None,
        "median_srv_tok_s": round(statistics.median(srv_vals), 2) if srv_vals else None,
        "median_wall_tok_s": round(statistics.median(wall_vals), 2) if wall_vals else None,
        "draft_n": tot_draft_n,
        "draft_n_accepted": tot_draft_acc,
        "draft_accept_rate": round(tot_draft_acc / tot_draft_n, 4) if tot_draft_n > 0 else None,
        "peak_vram_mib": peak_vram,
    }


def run_prefill(url, model, depths):
    out = {}
    for target in depths:
        text = make_long_text(target)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data, dt = post_chat(url, payload, timeout=600)
        tim = data.get("timings") or {}
        usage = data.get("usage") or {}
        prompt_n = tim.get("prompt_n") or usage.get("prompt_tokens") or 0
        prompt_ms = tim.get("prompt_ms")
        pred_n = tim.get("predicted_n") or usage.get("completion_tokens") or 0
        pred_ms = tim.get("predicted_ms")
        pp_tps = (prompt_n / (prompt_ms / 1000.0)) if (prompt_n and prompt_ms and prompt_ms > 0) else (prompt_n / dt if dt > 0 else None)
        out[f"pp{target}"] = {
            "target_tokens": target,
            "prompt_n": prompt_n,
            "prompt_ms": round(prompt_ms, 2) if prompt_ms is not None else None,
            "pp_tok_s": round(pp_tps, 2) if pp_tps is not None else None,
            "predicted_n": pred_n,
            "predicted_ms": round(pred_ms, 2) if pred_ms is not None else None,
            "wall_s": round(dt, 4),
            "vram_mib": vram_mib(),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--prefill-depths", default="16384,32768")
    ap.add_argument("--load-s", type=float, default=None)
    args = ap.parse_args()
    depths = [int(x) for x in args.prefill_depths.split(",") if x.strip()]
    dec = run_decode(args.base_url, args.model, args.reps, args.max_tokens, enable_thinking=False)
    pp = run_prefill(args.base_url, args.model, depths) if depths else {}
    res = {
        "arm": args.arm,
        "model": args.model,
        "load_s": args.load_s,
        "decode": dec,
        "prefill": pp,
        "peak_vram_mib": max([dec.get("peak_vram_mib") or 0] + [(v.get("vram_mib") or 0) for v in pp.values()]),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({
        "arm": args.arm,
        "weighted_srv_tok_s": dec["weighted_srv_tok_s"],
        "weighted_wall_tok_s": dec["weighted_wall_tok_s"],
        "draft_accept_rate": dec["draft_accept_rate"],
        "pp": {k: v["pp_tok_s"] for k, v in pp.items()},
        "peak_vram_mib": res["peak_vram_mib"],
    }))


if __name__ == "__main__":
    main()
