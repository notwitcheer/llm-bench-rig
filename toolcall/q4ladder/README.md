# toolcall/q4ladder: Qwen4-35B-A3B 16 GB quant ladder (item 9d5)

Four smaller Qwen4-35B-A3B GGUF files (11.88 to 19.36 GB shard 1, sharing the 11.52 GB IQ4_NL per-layer n-gram table on disk) tested against the `9d2z` `UD-Q4_K_M` baseline (23.66 GB shard 1) on one RTX 5090 under `llama.cpp` `72a780e6a` (build 12974).

## Verdict (frozen readout `readout/readout.json`, PREREG A2)

- **R1 `ISTA-DASLab GSQ-RCO IQ3_XXS` (15.54 GB, `--ple`):** **HOLDS** (`st` 782/899 vs 783, `S5` 65/100 vs 65, `board5` 91.31 vs 90.95; loaded VRAM `15,876 MiB` at 64K f16 KV; `d0` 217.59 / `d64k` 191.41 / as-served `334.13 tok/s`).
- **R2 `Unsloth UD-IQ3_XXS` (17.21 GB):** **HOLDS** (`st` 780/899, `S5` 70/100, `board5` 91.24; `d0` 201.72 / `d64k` 186.52 / as-served `316.59 tok/s`).
- **R3 `Unsloth UD-Q3_K_XL` (19.36 GB):** **HOLDS** (`st` 794/899, `S5` 69/100, `board5` 91.11; `d0` 168.40 cold mmap page-in / `d64k` 183.32 / as-served `323.75 tok/s`).
- **R4 `Unsloth UD-IQ2_XXS` (11.88 GB):** **INCONCLUSIVE** (`st` 786/899 HOLDS, `board5` 90.60 HOLDS, `S5` 64/100 paired CI lower bound `-10.40 pp` vs `-10.0 pp` margin; `d0` 207.26 / `d64k` 188.66 / as-served `329.78 tok/s`).
- **Gates:** 0 gate trips, 0 incomplete legs across R1-R4 (`readout/readout.md`).

## Layout

- `PREREG.md`, `FROZEN.sha256`, `9d5-qwen4-quant-ladder.sh`: pre-registration, capsule freeze manifest, and top-level queue item.
- `nb/`: per-rung runner (`9d5-rung-body.sh`), speed/fit/cell/plan/readout scripts (`q4_*.py`, `q4ladder_readout.py`, `test_q4ladder_readout.py`), per-rung row specs (`rows-q4ladder-*.json`), and the embedded chat template.
- `proof/`: CPU `--ple` gate proof (`cpu-ple-gate-r1.json`, `cpu-ple-completion-r1.json`, `cpu-ple-props-r1.json`), tokenize parity (`tok-parity.json`), parser round-trip (`roundtrip-q4.json`), GGUF metadata and SHA-256 record.
- `tools/`: GGUF header inspector (`gguf_hdr.py`) and freeze helper (`freeze-9d5.sh`).
- `readout/`: final frozen readout (`readout.md`, `readout.json`).

## Public-copy redactions

Only internal ops header comments/notes were stripped before publication (`9d5-qwen4-quant-ladder.sh`, `nb/9d5-rung-body.sh`, one status-note path in `PREREG.md`, and one local scratch note string in `nb/rows-q4ladder-*.json`). Executable code, rules, thresholds, and readout outputs are byte-identical to the as-run capsule files; the original capsule hashes remain in `FROZEN.sha256`.
