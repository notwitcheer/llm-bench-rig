"""Offline replay and request export. Standard library, Python 3.10+."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
DEPTHS = (64, 1024, 2304)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


# Same deterministic request generator as the measurement.
def payload(i, arm, mode):
    depth, case = map(int, i.split("_"))
    ref = "part-" + digest(("order9e4:" + str(case)).encode())[:12]
    make = lambda k: digest((str(case) + ":" + str(k) + ":long9e4").encode())
    size = depth
    pos = [size // 10, size // 2, 9 * size // 10][case % 3]
    code = make(pos)[20:28]
    ledger = "".join(
        ("part-" + make(k)[:12] if k != pos else ref)
        + " batch="
        + make(k)[20:28]
        + "\n"
        for k in range(size)
    )
    msg = (
        "Use the ledger to look up the exact batch for the requested part. Call dispatch once with that part and batch, as strings. No other action.\n"
        + ledger
        + "\nRequested part: "
        + ref
    )
    props = {k: {"type": "string"} for k in ("part", "batch")}
    tool = {
        "type": "function",
        "function": {
            "name": "dispatch",
            "description": "Record the requested part and its batch.",
            "parameters": {
                "type": "object",
                "properties": props,
                "required": list(props),
            },
        },
    }
    x = {
        "model": "local",
        "messages": [{"role": "user", "content": msg}],
        "tools": [tool],
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_budget_tokens": 512,
        "temperature": 0,
        "seed": 1221,
        "max_tokens": 1024,
        "cache_prompt": False,
        "stream": False,
    }
    return x, {"part": ref, "batch": code}


def exact(left, right):
    require(set(left) == set(right), "unpaired IDs")
    a = sum(left[k] and not right[k] for k in left)
    b = sum(right[k] and not left[k] for k in left)
    n = a + b
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(a, b) + 1)) / (1 << n))
    return a, b, p


def score(functions, expected, finish):
    if finish == "length" or len(functions) != 1 or functions[0]["name"] != "dispatch":
        return False
    try:
        return json.loads(functions[0]["arguments"]) == expected
    except (ValueError, TypeError):
        return False


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summary(rows):
    times = sorted(float(r["wall_s"]) for r in rows)
    require(all(math.isfinite(t) and t > 0 for t in times), "bad time")
    n = sum(r["result"] == "pass" for r in rows)
    print(
        f"{n}/{len(rows)}   median={median(times):.3f}s   p95={times[math.ceil(0.95 * len(times)) - 1]:.3f}s   sum={sum(times):.2f}s   correct/h={3600 * n / sum(times):.1f}   median decode={median(float(r['decode_tps']) for r in rows):.1f} tok/s   forced={sum(int(r['forced']) for r in rows)}"
    )


def replay(folder, show=None):
    rows = read(folder / "ledger.csv")
    index = {(r["arm"], r["id"]): r for r in rows}
    require(len(index) == len(rows) == 900, "incomplete or duplicate ledger")
    for d in DEPTHS:
        passed = {"C": {}, "Q": {}}
        for case in range(150):
            i = f"{d}_{case}"
            request, want = payload(i, None, None)
            key = digest(json.dumps(request, sort_keys=True).encode())
            for arm, scores in passed.items():
                r = index[arm, i]
                require(
                    key == r["request_sha256"]
                    and int(r["case_id"]) == case
                    and int(r["depth"]) == d
                    and int(r["target_row"])
                    == 1 + [d // 10, d // 2, 9 * d // 10][case % 3]
                    and int(r["budget"]) == 512,
                    i,
                )
                calls = json.loads(r["functions"])
                ok = score(calls, want, r["finish"])
                require(r["result"] == ("pass" if ok else "miss"), i + " grade")
                if not ok:
                    require(
                        not calls
                        and r["finish"] == "stop"
                        and all(r["text"].count(v) == 1 for v in want.values()),
                        i + " miss audit",
                    )
                scores[i] = ok
                if show == i:
                    print(
                        i,
                        arm,
                        "expected:",
                        want,
                        "content:",
                        repr(r["text"]),
                        "functions:",
                        calls,
                    )
        for a, scores in passed.items():
            print(d, a, end=": ")
            summary([index[a, i] for i in scores])
        print("C only, Q only, two-sided exact p:", exact(*passed.values()))
    budget = read(folder / "budget.csv")
    require(len(budget) == 7192, "incomplete budget table")
    ids = None
    for mode in ("greedy", "sample"):
        arms = {}
        for a in ("C0", "C1", "Q0", "Q1"):
            part = [r for r in budget if r["arm"] == a and r["mode"] == mode]
            arms[a] = {r["id"]: r["result"] == "pass" for r in part}
            if ids is None:
                ids = set(arms[a])
            require(
                len(part) == len(arms[a]) == 899 and set(arms[a]) == ids, "budget IDs"
            )
            require(
                all(
                    int(r["budget"]) == (512 if a.endswith("0") else 3072)
                    and r["result"] in ("pass", "wrong", "malformed", "miss", "capped")
                    for r in part
                ),
                "budget metadata",
            )
            print(mode, a, dict(Counter(r["result"] for r in part)), end=": ")
            summary(part)
        print("C0 only, C1 only, two-sided exact p:", exact(arms["C0"], arms["C1"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=BASE / "data")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--show", help="show both outputs, e.g. 2304_71")
    g.add_argument("--request", help="write one chat request to stdout")
    args = ap.parse_args()
    i = args.show or args.request
    if i is not None and i not in {f"{d}_{n}" for d in DEPTHS for n in range(150)}:
        ap.error("unknown case")
    if args.request:
        print(json.dumps(payload(i, None, None)[0]))
    else:
        replay(args.data, args.show)
