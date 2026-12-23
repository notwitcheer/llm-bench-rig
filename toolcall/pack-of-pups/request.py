"""Optional BFCL request reconstruction and grading. Requires the full checkout."""

import argparse, hashlib, json, sys
from pathlib import Path
from replay import read, ROOT
from score import grade

sys.path.insert(0, str(ROOT.parent))
import bfcl_items as bf


def request(i):
    item = bf.entry(i)
    return dict(
        model="local",
        messages=bf.messages_for(item),
        tools=bf.tools_for(item),
        chat_template_kwargs=dict(enable_thinking=True),
        reasoning_budget_tokens=3072,
        temperature=0,
        top_p=1,
        top_k=0,
        min_p=0,
        seed=1221,
        max_tokens=4096,
        cache_prompt=False,
        stream=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--id")
    p.add_argument("--response", type=Path)
    args = p.parse_args()
    if args.verify and args.response:
        p.error("--response requires --id")
    rows = {r["id"]: r for r in read(ROOT / "data/pairs.csv")}
    if args.id is not None and args.id not in rows:
        p.error("unknown ID")
    for i in rows if args.verify else [args.id]:
        body = json.dumps(request(i), sort_keys=True)
        if hashlib.sha256(body.encode()).hexdigest() != rows[i]["request_sha256"]:
            raise ValueError(f"{i}: BFCL input drift")
        if args.response:
            item = grade(i, json.loads(args.response.read_text()), bf)
            print(json.dumps({k: item[k] for k in ("id", "result", "reason")}))
        elif not args.verify:
            print(body)
    if args.verify:
        print(len(rows), "request hashes match")


if __name__ == "__main__":
    main()
