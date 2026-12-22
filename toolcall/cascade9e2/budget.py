"""Optional BFCL request builder and response grader; no server or tool execution."""

import hashlib
import json
import sys
from pathlib import Path

TC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TC))
import bfcl_items as B


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def getids():
    m = (TC / "toolcall-v1/manifest.json").read_bytes()
    require(
        digest(m) == "eccb1bb4e1f69a15c8f2a244bf5449f55c98016f959852e232d1aaf1667e54e5",
        "manifest",
    )
    rows = json.loads(m)["items"]
    groups = []
    seen = set()
    for s in ["S2", "S1", "S3", "S4"]:
        a = sorted(
            [r["id"] for r in rows if s in r["sets"] and r["id"] not in seen],
            key=lambda i: digest(("cascade3:" + i).encode()),
        )
        seen.update(a)
        groups.append(a)
    require(len(seen) == 899, "id set")
    ids = [
        i
        for k in range(1, max(map(len, groups)) + 1)
        for a in groups
        for i in a[k - 1 : k]
    ]
    return ids


def payload(i, arm, mode):
    e = B.entry(i)
    return {
        "model": "local",
        "messages": B.messages_for(e),
        "tools": B.tools_for(e),
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_budget_tokens": 3072 if arm.endswith("1") else 512,
        "temperature": 0 if mode == "greedy" else 1,
        "top_p": 1 if mode == "greedy" else 0.95,
        "top_k": 0,
        "min_p": 0,
        "seed": 1221,
        "max_tokens": 4096,
        "cache_prompt": False,
        "stream": False,
    }


def grade(i, resp):
    choice = resp["choices"][0]
    m = choice["message"]
    end = choice["finish_reason"]
    calls = m.get("tool_calls") or []
    u = resp["usage"]
    n = u["completion_tokens"]
    t = resp["timings"]
    require(
        n > 0 and t["predicted_n"] > 0 and end in ("length", "stop", "tool_calls"),
        "invalid completion",
    )
    val = {
        "tokens": n,
        "prompt": u["prompt_tokens"],
        "tps": t["predicted_per_second"],
        "finish": end,
        "reason_chars": len(m.get("reasoning_content") or ""),
        "calls": len(calls),
        "id": i,
    }
    if end == "length":
        return dict(val, result="capped")
    if not calls:
        text = m.get("content") or ""
        if (
            "<|tool_call" in text
            or "<tool_call" in text
            or end == "tool_calls"
            or not text.strip()
        ):
            return dict(val, result="malformed")
        return dict(val, result="pass" if i.startswith("irrelevance_") else "miss")
    try:
        decoded = [
            {c["function"]["name"]: json.loads(c["function"]["arguments"])}
            for c in calls
        ]
        if any(not isinstance(next(iter(c.values())), dict) for c in decoded):
            raise ValueError()
    except (ValueError, KeyError, TypeError):
        return dict(val, result="malformed")
    e = B.entry(i)
    check = B.check_single(i, e, decoded, None)
    return dict(
        val,
        result="pass" if check["valid"] else "wrong",
        schema=B.schema_violations(decoded, B.tools_for(B.entry(i))),
    )


if __name__ == "__main__":
    import argparse
    import csv

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--id")
    ap.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
    ap.add_argument("--arm", choices=["C0", "C1", "Q0", "Q1"], default="C0")
    ap.add_argument("--response", type=Path)
    args = ap.parse_args()
    ids = getids()
    if args.verify:
        with (Path(__file__).parent / "data" / "budget.csv").open() as f:
            rows = list(csv.DictReader(f))
        index = {(r["mode"], r["arm"], r["id"]): r for r in rows}
        require(len(rows) == len(index) == 7192, "count")
        for mode in ("greedy", "sample"):
            for arm in ("C0", "C1", "Q0", "Q1"):
                for i in ids:
                    x = payload(i, arm, mode)
                    require(
                        digest(json.dumps(x, sort_keys=True).encode())
                        == index[mode, arm, i]["request_sha256"],
                        i,
                    )
        print("7192 requests match")
    elif args.id not in ids:
        ap.error("supply a valid --id or --verify")
    elif args.response:
        print(json.dumps(grade(args.id, json.loads(args.response.read_text()))))
    else:
        print(json.dumps(payload(args.id, args.arm, args.mode)))
