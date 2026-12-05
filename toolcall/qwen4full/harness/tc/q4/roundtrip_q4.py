"""Qwen4 round trip (CPU). The FROZEN parser qwen38_xml.py is imported unchanged; only the wrapper marker
differs: the Qwen4 think-on generation prompt ends with '<think>' (no newline) and an empty-reasoning turn
renders '<think></think>' (HF template, assistant branch). The tool-call block grammar is the Qwen3.8 one.
usage: python roundtrip_q4.py <frozen manifest.json> <tokenizer dir> <out.json>; exit 0 only if all pass."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # toolcall code dir (frozen parser, bfcl_items)
from transformers import AutoTokenizer  # noqa: E402
import bfcl_items as B  # noqa: E402
import qwen38_xml as X  # noqa: E402
import roundtrip_test as RT  # noqa: E402  (negative controls only; its main() is not called)


def render_q4(tokenizer, messages, tools, calls):
    msgs = list(messages) + [
        {"role": "assistant", "content": "", "reasoning_content": "",
         "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}}
                        for c in calls for n, a in c.items()]}]
    full = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=True)
    marker = "<|im_start|>assistant\n<think>"
    i = full.rindex(marker) + len(marker)
    tail = full[i:]
    assert tail.endswith("<|im_end|>\n"), repr(tail[-40:])
    return tail[: -len("<|im_end|>\n")]


def main(manifest_path, tok_dir, out_path):
    man = json.loads(Path(manifest_path).read_text())
    tok = AutoTokenizer.from_pretrained(tok_dir)
    ids = [d["id"] for d in man["items"] if set(d["sets"]) & {"S1", "S2", "S3"}]
    fails, n = [], 0
    for i in ids:
        n += 1
        e = B.entry(i); tools = B.tools_for(e)
        canon = B.canonical(B.ground_truth(i), e["function"])
        text = render_q4(tok, B.messages_for(e), tools, canon)
        p = X.parse_reply(text, tools, think=True, stop_type="eos")
        rec = {"id": i}
        if p.bucket != "ok":
            rec.update(stage="parse", bucket=p.bucket, detail=p.detail)
        elif not X.strict_equal(p.calls, canon):
            rec.update(stage="lossless", parsed=p.calls, canonical=canon)
        else:
            chk = B.check_single(i, e, p.calls, None)
            if not chk["valid"]:
                rec.update(stage="bfcl_checker", error_type=chk.get("error_type"), error=chk.get("error"), parsed=p.calls)
        if len(rec) > 1:
            rec["rendered"] = text[:600]; fails.append(rec)
    neg = RT.negative_controls()
    out = {"parser_version": X.PARSER_VERSION, "parser_file": "qwen38_xml.py (frozen, unchanged)", "marker": "<|im_start|>assistant\\n<think>",
           "items_tested": n, "roundtrip_failures": len(fails), "failures": fails, "negative_controls": neg,
           "negative_controls_pass": all(c["pass"] for c in neg)}
    Path(out_path).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("parser_version", "items_tested", "roundtrip_failures", "negative_controls_pass")}))
    for f in fails[:5]:
        print("FAIL", json.dumps({k: v for k, v in f.items() if k != "rendered"}, default=str)[:400])
    return 0 if not fails and out["negative_controls_pass"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
