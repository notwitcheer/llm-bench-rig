#!/usr/bin/env python3
"""q4e_toolcall.py: Paired OpenAI /v1/chat/completions BFCL v4 single-turn evaluator (899 frozen items).
Runs under ~/toolcall-v1/.venv using UNCHANGED bfcl_eval ast_checker via ~/voxel-stage/q4full/tc/bfcl_items.py.
Resumable per-item via append-only JSONL.
"""
import argparse, json, os, sys, time, urllib.request

sys.path.insert(0, "/home/witcheer/voxel-stage/q4full/tc")
import bfcl_items  # noqa: E402


def load_st_ids(frozen_path, limit=None):
    raw = json.load(open(frozen_path))
    ids = []
    for cat in bfcl_items.SINGLE_CATS:
        ids.extend(raw.get(cat, []))
    if limit is not None:
        ids = ids[:limit]
    return ids


def openai_tool_calls_to_bfcl(tool_calls):
    if not tool_calls:
        return None, "no_tool_calls"
    decoded = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name")
        raw_args = fn.get("arguments", "{}")
        if not name:
            return None, "missing_fn_name"
        if isinstance(raw_args, dict):
            parsed = raw_args
        else:
            try:
                parsed = json.loads(raw_args) if raw_args else {}
            except Exception as e:
                return None, f"json_decode_error:{e}"
            if not isinstance(parsed, dict):
                return None, f"args_not_dict:{type(parsed).__name__}"
        decoded.append({name: parsed})
    return decoded, None


def post_chat(url, payload, timeout=180):
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True, help="append-only JSONL output path")
    ap.add_argument("--frozen-ids", default="/home/witcheer/toolcall-v1/frozen/toolcall-v1/test_case_ids_to_generate.json")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stop-hm", default=None, help="optional HHMM local stop cutoff (e.g. 1710)")
    args = ap.parse_args()

    ids = load_st_ids(args.frozen_ids, args.limit)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    done.add(json.loads(ln)["id"])
                except Exception:
                    pass

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_run = 0
    n_ok = 0
    t_start = time.time()
    with open(args.out, "a") as outf:
        for item_id in ids:
            if item_id in done:
                continue
            if args.stop_hm and time.strftime("%H%M") == args.stop_hm:
                print(f"[q4e_toolcall] reached stop_hm {args.stop_hm} after {len(done)+n_run}/{len(ids)}", flush=True)
                break
            cat = bfcl_items.category_of(item_id)
            e = bfcl_items.entry(item_id)
            tools = bfcl_items.tools_for(e)
            messages = bfcl_items.messages_for(e)
            payload = {
                "model": args.model,
                "messages": messages,
                "tools": tools,
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
            }
            http_err = None
            data = None
            dt = 0.0
            try:
                data, dt = post_chat(args.base_url, payload, timeout=180)
            except Exception as ex:
                http_err = f"{type(ex).__name__}:{ex}"

            if http_err is not None:
                row = {
                    "id": item_id, "category": cat, "arm": args.arm,
                    "valid": False, "outcome": "http_error",
                    "error_type": http_err, "wall_s": round(dt, 4),
                }
            else:
                ch = data["choices"][0]
                msg = ch.get("message") or {}
                tcs = msg.get("tool_calls") or []
                decoded, dec_err = openai_tool_calls_to_bfcl(tcs)
                chk = bfcl_items.check_single(item_id, e, decoded, dec_err)
                if chk["valid"]:
                    outcome = "correct"
                    n_ok += 1
                elif cat == "irrelevance":
                    outcome = "false_call"
                else:
                    outcome = bfcl_items.outcome_after_check(chk, decoded or [], tools)
                tim = data.get("timings") or {}
                usage = data.get("usage") or {}
                row = {
                    "id": item_id, "category": cat, "arm": args.arm,
                    "valid": bool(chk["valid"]),
                    "outcome": outcome,
                    "error_type": chk.get("error_type"),
                    "finish_reason": ch.get("finish_reason"),
                    "n_tool_calls": len(tcs),
                    "wall_s": round(dt, 4),
                    "prompt_n": tim.get("prompt_n") or usage.get("prompt_tokens"),
                    "predicted_n": tim.get("predicted_n") or usage.get("completion_tokens"),
                    "predicted_ms": tim.get("predicted_ms"),
                    "draft_n": tim.get("draft_n"),
                    "draft_n_accepted": tim.get("draft_n_accepted"),
                }
            outf.write(json.dumps(row) + "\n")
            outf.flush()
            n_run += 1
            if n_run % 50 == 0 or (len(done) + n_run) == len(ids):
                print(
                    f"[q4e_toolcall:{args.arm}] {len(done)+n_run}/{len(ids)}"
                    f" (batch_ok={n_ok}/{n_run}, elapsed={time.time()-t_start:.1f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
