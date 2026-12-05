#!/usr/bin/env python3
"""rev 2 / A2 proof (on the card, part of the smoke, not a result).
server text with --special vs the HF decode of the ids the server returns (return_tokens), on frozen think-on items S1..S4.
checks: byte-equality of server text and HF decode on every item; frozen parser-2 acceptance on the well-formed ones.
usage: special_parity.py <server_url> <tokenizer_dir> <prompts.jsonl.gz> <manifest.json> <out.json> [n=20]"""
import gzip, json, sys, urllib.request
from pathlib import Path

TC = Path(__file__).resolve().parent.parent  # the toolcall code dir (qwen38_xml, bfcl_items)
sys.path.insert(0, str(TC))
import qwen38_xml as X  # noqa: E402  (frozen parser-2)
import bfcl_items as B  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

END = ("<|im_end|>", "<|endoftext|>")


def main(server, tokdir, prompts, manifest, out, n=20):
    tok = AutoTokenizer.from_pretrained(tokdir)
    man = {d["id"]: d for d in json.load(open(manifest))["items"]}
    recs = {}
    with gzip.open(prompts, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["think"] and r["id"] in man and set(man[r["id"]]["sets"]) & {"S1", "S2", "S3", "S4"}:
                recs.setdefault(r["id"], r)
    pick = []
    for s in ("S1", "S2", "S3", "S4"):
        pick += [i for i in sorted(recs) if s in man[i]["sets"] and i not in pick][: n // 4]
    pick = pick[:n]
    items, eq, acc_wf, wf = [], 0, 0, 0
    for i in pick:
        pids = tok.encode(recs[i]["prompt"], add_special_tokens=False)
        body = {"prompt": pids, "n_predict": 3000, "temperature": 0.0, "top_k": 1, "cache_prompt": False,
                "stream": False, "return_tokens": True}
        req = urllib.request.Request(server + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=900).read())
        text, toks = r.get("content", ""), r.get("tokens") or []
        hf = tok.decode(toks, skip_special_tokens=False)
        same = text == hf
        eq += same
        end = next((t for t in END if text.endswith(t)), None)
        body_text = text[: -len(end)] if end else text
        e = B.entry(i)
        p = X.parse_reply(body_text, B.tools_for(e), True, r.get("stop_type"))
        wellformed = "</think>" in text and end is not None and r.get("stop_type") == "eos"
        wf += wellformed
        # acceptance = the frozen parser returns a structured result: "ok" (calls parsed) or "no_call" (valid reply with no call,
        # the correct shape for irrelevance items). a malformed bucket is the failure. counted per bucket in the output.
        if wellformed and p.bucket in ("ok", "no_call"):
            acc_wf += 1
        diff = None if same else next((k for k in range(min(len(text), len(hf))) if text[k] != hf[k]), min(len(text), len(hf)))
        items.append({"id": i, "sets": man[i]["sets"], "ids_returned": len(toks), "server_text_chars": len(text), "hf_decode_chars": len(hf),
                      "byte_equal": same, "first_diff_at": diff, "eos_stripped": end, "stop_type": r.get("stop_type"),
                      "parser_bucket": p.bucket, "wellformed": wellformed})
    from collections import Counter
    res = {"n_items": len(items), "byte_equal": eq, "mismatches": len(items) - eq, "wellformed": wf, "wellformed_accepted": acc_wf,
           "accept_rule": "parser bucket in {ok, no_call} (A2 clarification, 2026-12-04 09:31 CET: no_call is the correct shape for irrelevance items)",
           "parser_buckets": dict(Counter(x["parser_bucket"] for x in items)),
           "scoring_path": "server_text" if eq == len(items) else "hf_decode (switch required, see A2)",
           "server_flags_note": "server started with --special (rev 2)", "items": items}
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, default=str))
    return 0 if eq == len(items) and acc_wf == wf else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 20))
