"""CPU: server /tokenize vs HF tokenizer ids on every frozen prompt (both think arms) + boundary strings.
usage: python tok_parity.py <server port> <tok dir> <prompts.jsonl.gz> <out.json>"""
import gzip, hashlib, json, sys, urllib.request
from transformers import AutoTokenizer
port, tokdir, prompts, outp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
tok = AutoTokenizer.from_pretrained(tokdir)
def srv(content):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", data=json.dumps({"content": content, "add_special": False, "parse_special": True}).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["tokens"]
n = bad = 0; ex = []; hf_total = 0
with gzip.open(prompts, "rt") as f:
    for line in f:
        r = json.loads(line); p = r["prompt"]
        hf = tok.encode(p, add_special_tokens=False); sv = srv(p); n += 1; hf_total += len(hf)
        if hf != sv:
            bad += 1
            if len(ex) < 5: ex.append({"id": r["id"], "think": r["think"], "hf_len": len(hf), "srv_len": len(sv)})
bounds = ["<|im_start|>user\nhi<|im_end|>\n", "<|im_start|>assistant\n<think>\nabc\n</think>\n\nhello", "<|im_start|>assistant\n<think></think>\n\nok<|im_end|>\n", "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"]
bres = []
for t in bounds:
    hf = tok.encode(t, add_special_tokens=False); sv = srv(t)
    bres.append({"text": t, "hf": hf, "srv": sv, "equal": hf == sv})
out = {"prompts": n, "mismatches": bad, "hf_total_tokens": hf_total, "examples": ex, "boundary": bres, "tokenizer_dir_files": sorted(__import__("os").listdir(tokdir))}
json.dump(out, open(outp, "w"), indent=1)
print("PARITY prompts", n, "mismatches", bad, "hf_total_tokens", hf_total)
print("BOUNDARY", [(b["text"][:30], b["equal"]) for b in bres])
