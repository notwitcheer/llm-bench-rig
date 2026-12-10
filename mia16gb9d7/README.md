# mia16gb9d7: Mia-AiLab Qwen4-35B-A3B-EXL3-16GB replication (item 9d7)

Independent single-card RTX 5090 replication of `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` (`7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5`) under `turboderp-org/exllamav3` `dev` (`7664d484e0f44d15c65bf1b89259649b185ebd4c`) with a requested 16 GiB per-device VRAM budget (`--cache_size 266240 --cache_quant 4 --mtp --gpu_split 16`).

## Verdict (`run/readout.json`)

**REPRODUCED ON 32 GB, NOT UNDER 16 GB**

- **Legs:** **8/8 PASS** (`startup`, `short_text`, `tool_call`, `ctx_8192`, `ctx_32768`, `ctx_65536`, `ctx_131072`, `ctx_262144`), total wall time `31.08 s`.
- **262K needle recall (`ctx_262144`):** `262,171` prompt tokens, TTFT `11.486 s` (~22,869 tok/s prefill), decode `215.2 tok/s`, PASS.
- **Measured VRAM:** `17,872 MiB` (17.45 GiB) whole-card `nvidia-smi` peak (`+1,488 MiB` over the `16,384 MiB` 16 GiB ceiling), with the 40.96 GB engram table in OS page cache.

## Layout

- `PREREG.md`, `FROZEN.sha256`: rev 4 pre-registration and SHA-256 freeze manifest (5/5 frozen files pass `sha256sum -c FROZEN.sha256` verbatim).
- `runner.py`, `analysis.py`, `test_runner_api.py`, `test_analysis.py`: runner with CPU `--tensor-keys` and unmocked `--chat-template` preflights, analyser, and unit tests.
- `9d7-mia-q4-exl3-16gb.sh`: as-run queue item (only one internal admission tag comment removed from the header; executable body unchanged).
- `run/`: measured outputs (`readout.md`, `readout.json`, `summary.json`, `manifest.json`, `line1.txt`, `chat_template.json`, `admit.json`, `tensor_keys.json`, `plan.json`).
