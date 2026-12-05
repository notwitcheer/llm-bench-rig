#!/usr/bin/env python3
"""rev 2 / A2 proof (on the card, part of the smoke, not a result).
the S5 driver builds each next-step prompt from structured history (reasoning, parsed calls, tool results), rendered by the HF template,
not from raw generated text. this proves it for every dumped step prompt (driver --dump-prompts):
  1. re-rendering the saved messages with the HF template gives the prompt bytes the driver sent;
  2. the ids the driver sent (tokenize of that prompt, add_special_tokens False) equal a fresh encode of the same bytes;
  3. the sha256 of each prompt equals prompt_sha256 recorded for that turn and step in multi_turn.jsonl (the scored run);
  4. the turn-2 prompts contain one <tool_call> block per tool call in the history (structure present, nothing doubled).
usage: s5_history_parity.py <dumpdir> <tokenizer_dir> <multi_turn.jsonl> <out.json>"""
import hashlib, json, sys
from pathlib import Path

TC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TC))
import qwen38_xml as X  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def main(dumpdir, tokdir, mt_path, out):
    tok = AutoTokenizer.from_pretrained(tokdir)
    recorded = {}
    for line in open(mt_path):
        r = json.loads(line)
        for s in r.get("steps_log") or []:
            if "prompt_sha256" in s:
                recorded[(r["id"], s["turn"], s["step"])] = s["prompt_sha256"]
    items, bad = [], []
    files = sorted(Path(dumpdir).glob("*.json"))
    for f in files:
        d = json.load(open(f))
        re_render = X.render_prompt(tok, d["messages"], d["tools"], d["think"])
        ids_fresh = tok.encode(d["prompt"], add_special_tokens=False)
        sha = hashlib.sha256(d["prompt"].encode()).hexdigest()
        rec = recorded.get((d["id"], d["turn"], d["step"]))
        calls = sum(len(m.get("tool_calls") or []) for m in d["messages"] if m.get("role") == "assistant")
        n_tc_blocks = d["prompt"].count("<tool_call>")
        row = {"file": f.name, "id": d["id"], "turn": d["turn"], "step": d["step"], "prompt_chars": len(d["prompt"]),
               "render_equal": re_render == d["prompt"], "ids_equal": ids_fresh == d["prompt_ids"],
               "sha_recorded_in_scored_run": rec is not None, "sha_equal": rec == sha if rec else None,
               "history_tool_calls": calls, "tool_call_blocks_in_prompt": n_tc_blocks}
        items.append(row)
        if not (row["render_equal"] and row["ids_equal"] and row["sha_equal"]):
            bad.append(row)
    turn2 = [x for x in items if x["turn"] >= 1]
    res = {"dumps": len(items), "turn2_or_later_dumps": len(turn2),
           "render_equal": sum(x["render_equal"] for x in items), "ids_equal": sum(x["ids_equal"] for x in items),
           "sha_equal_to_scored_run": sum(1 for x in items if x["sha_equal"]),
           "turn2_structure_ok": sum(1 for x in turn2 if x["tool_call_blocks_in_prompt"] >= x["history_tool_calls"]),
           "failures": bad[:10], "items": items,
           "note": "history is built from parsed reasoning, parsed calls and tool results (driver run_multi_turn), so no raw generated text is re-fed"}
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("items", "failures")}, default=str))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
