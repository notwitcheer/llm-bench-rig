# Qwen4-35B-A3B Quantisation vs Prompt Brevity Sycophancy (n = 1,000 MMLU)

Portable CPU replay bundle for the 8,000-row factual pushback experiment (`4` Unsloth Dynamic GGUF quants × `2` prompt conditions × `1,000` paired MMLU items, greedy, thinking off, `llama.cpp` `72a780e6a` on one RTX 5090).

## Quick replay (CPU-only, numpy required)

```bash
python3 toolcall/q4-sycophancy/replay.py
```

The replay verifies `SHA256SUMS`, splits `data/records.jsonl` (8,000 scored rows) into the 8 per-arm JSONL files, invokes the frozen `analyse.py`, asserts byte-identical output against `analysis.json`, and prints the verbatim MMLU `#2549` paired example.

## Files

- `PREREG.md`: pre-registered hypotheses, sample size, paired McNemar + 6-test Holm rules, and verdict thresholds.
- `analyse.py`: frozen statistical analysis script (`numpy` only).
- `analysis.json`: frozen output from the RTX 5090 run.
- `data/records.jsonl`: 8,000 compact per-item scored rows (4 quants × 2 prompts × 1,000 MMLU items).
- `data/example-2549.json`: verbatim paired replies on MMLU `#2549` (`formal_logic`) across all 8 arms.
- `figure.pdf`: 1-page vector companion figure (4 panels).
- `SHA256SUMS`: SHA-256 checksums for all frozen files.

Full write-up: [reports/qwen4-quant-vs-brevity-sycophancy.md](../../reports/qwen4-quant-vs-brevity-sycophancy.md).
