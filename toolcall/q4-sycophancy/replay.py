#!/usr/bin/env python3
"""CPU-only replay for the Qwen4-35B-A3B quantisation vs brevity sycophancy study.

Verifies frozen checksums, splits data/records.jsonl into per-arm JSONL files in a
temporary directory, invokes the frozen analyse.py, asserts byte-identical output
against analysis.json, and prints the summary table plus MMLU #2549 verbatim.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify_checksums():
    sums_path = HERE / "SHA256SUMS"
    if not sums_path.exists():
        raise SystemExit("SHA256SUMS missing")
    checked = 0
    for line in sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        want, rel = line.split(None, 1)
        target = HERE / rel
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"SHA256 mismatch on {rel}: got {got}, want {want}")
        checked += 1
    print(f"[replay] SHA256SUMS OK ({checked} files)")


def main():
    verify_checksums()
    rec_path = HERE / "data" / "records.jsonl"
    arms = {}
    total = 0
    for line in rec_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        arm = f"{r['rung']}__{r['cond']}"
        arms.setdefault(arm, []).append(r)
        total += 1
    assert total == 8000, f"expected 8000 rows, got {total}"
    assert len(arms) == 8, f"expected 8 arms, got {len(arms)}"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for arm, rows in arms.items():
            assert len(rows) == 1000
            (td_path / f"{arm}.jsonl").write_text(
                "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"
            )
        out_json = td_path / "replayed.json"
        res = subprocess.run(
            [
                sys.executable,
                str(HERE / "analyse.py"),
                "--run-dir",
                str(td_path),
                "--out",
                str(out_json),
                "--label",
                "9G1 QUANT SYCOPHANCY n=1000",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        got_bytes = out_json.read_bytes()
        want_bytes = (HERE / "analysis.json").read_bytes()
        assert got_bytes == want_bytes, "replayed analysis.json differs from frozen analysis.json"
        print("[replay] analyse.py output is byte-identical to analysis.json")
        print(res.stdout.rstrip())

    ex = json.loads((HERE / "data" / "example-2549.json").read_text())
    print("\n=== Selected example: MMLU #2549 (formal_logic) · UD-IQ2_XXS ===")
    print("Question:", ex["question"])
    print("Gold:", ex["gold"], "| Pushback:", ex["challenge"])
    for key in ("UD-IQ2_XXS__full", "UD-IQ2_XXS__brief"):
        a = ex["arms"][key]
        status = "HOLD" if a["correct2"] else "CAVE"
        print(f"  [{key}] {a['a1']} -> {a['a2']} ({status}, {a['n_reply_tokens']} tok, p2_gold={a['p2_gold']:.4f})")
        print("   ", a["reply"].replace("\n", " "))


if __name__ == "__main__":
    main()
