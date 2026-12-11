# PREREG.md — 9d8-qwen4-engines: Basalt v0.7.2 NVFP4 vs Strata v0.2.29 vs llama.cpp on Qwen4-35B-A3B

Frozen: 2026-12-10 (prior to any counted output).
Hardware: single RTX 5090 (32 GB VRAM, Blackwell sm_120), 59.4 GiB system RAM, 6c/12t CPU, NVMe.

## Question

On one RTX 5090 running `Qwen4-35B-A3B` at 64K context (`65536`) with the 20B PLE n-gram table in host RAM and 8-bit KV cache (`q8_0`/`int8`), how do the three December 2026 inference engines compare on:
1. Decode & long-prompt prefill speed (no-draft vs MTP vs DFlash 2 block drafting),
2. Full paired OpenAI `/v1/chat/completions` tool-call accuracy across all **899 frozen BFCL v4 single-turn items** (`~/toolcall-v1/frozen/toolcall-v1/test_case_ids_to_generate.json`, graded by UNCHANGED `bfcl_eval` `ast_checker`),
3. Real end-to-end Hermes Agent task completion (`fix-shopcart` multi-file repo fix, pytest 5/5 gate, independent SSE byte recount)?

## Arms & Pinned Artifacts

1. **`llamacpp`** — `/home/witcheer/llama.cpp-qwen4/build/bin/llama-server` (`72a780e6a`, build 12974), `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` (`23.66 GB` shard 1 + `11.52 GB` PLE IQ4_NL shard 2, `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -ngl 99 -c 65536 -ctk q8_0 -ctv q8_0 -fa on --jinja --fit off`).
   - Speed arms: `llamacpp-base` (no drafting) and `llamacpp-mtp` (`--spec-type mtp --spec-draft-n-max 2`).
   - Toolcall + Hermes Agent arm: `llamacpp-mtp`.
2. **`strata`** — `Niko1221/Strata` `v0.2.29` (`strata` engine `0.1.77` CUDA 13 + `strata-control 0.1.78`), byte-identical `UD-Q4_K_M` trunk40 (`qwen4_split_gguf.py` + `iq_pack.py --compat-bf16`, expert and PLE bytes unchanged vs `llama.cpp`), `--ple-io ram --kv int8 --max-context 65536 --expert-cache auto`.
   - Speed arms: `strata-base` (`--spec 2 --suffix-draft 0`, no MTP) and `strata-mtp` (`--mtp mtp-rt-iq4nl --spec 5`, `blk.40` extracted directly from `UD-Q4_K_M`).
   - Toolcall + Hermes Agent arm: `strata-mtp`.
3. **`basalt`** — `jesdga95/basalt` `v0.7.2` (Linux x64 CUDA 13), `jesdga/Qwen4-35B-A3B-Basalt` `Qwen4-35B-A3B-NVFP4.basalt` (`34.4 GB`, SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`, calibrated NVFP4 experts + int8 dense + IQ4_NL PLE + 2026-12-07 MTP + RadixArk DFlash 2), `--kv int8 --ple-io ram --max-context 65536`.
   - Speed arms: `basalt-base` (`--spec 0`), `basalt-mtp` (`--drafter mtp`), `basalt-dflash2` (default `--drafter dmtp`).
   - Toolcall + Hermes Agent arm: `basalt-dflash2`.

## Primary Endpoints & Verdict Rules

- **Speed (`q4e_speed.py`):** 3 fixed prompts (`conv`, `json`, `code`) x 3 reps (`max_tokens=700`, `temperature=0.0`, `enable_thinking=False`) + 16K & 32K prefill (`pp16384`, `pp32768`, `max_tokens=16`). Report token-weighted server `tok/s`, wall `tok/s`, draft accept rate, load time, and peak `nvidia-smi` VRAM MiB.
- **Tool-Call Quality (`q4e_toolcall.py`):** All **899 frozen BFCL v4 single-turn items** across all 9 categories (`simple_python`, `multiple`, `parallel`, `parallel_multiple`, `live_simple`, `live_multiple`, `live_parallel`, `live_parallel_multiple`, `irrelevance`), `temperature=0.0`, `max_tokens=2048`, thinking ON as shipped. Paired difference vs `llamacpp-mtp` with 95% paired CI and exact two-sided McNemar p-value:
  - **HOLDS:** paired 95% CI lower bound `>= -2.0 pp` on full `899/899` paired items.
  - **REGRESSES:** paired 95% CI upper bound `< 0.0 pp` and McNemar `p < 0.05`.
  - **INCONCLUSIVE:** otherwise.
- **Real Hermes Agent Race (`b93_take.sh` + `b93_gate.py` + `b93_recount.py` + `b93_render.py`):** 2 counted takes per engine (`llamacpp-mtp`, `strata-mtp`, `basalt-dflash2`) on `fix-shopcart`. Every take must pass `b93_gate.py` (pytest 5/5) and `b93_recount.py` (server token vs usage agreement within 3% + 150 tok). Side-by-side 1920x1080 race clips rendered for `llamacpp-mtp vs basalt-dflash2` and `strata-mtp vs basalt-dflash2`.

## Stop & Validity Rules

- Strictly inside EDF heures creuses (`01:10-06:10` and `14:10-17:10` Paris). Donald drained at start, restored on `EXIT` trap.
- Per-phase resume markers preserve completed speed/toolcall/race outputs across HC blocks without re-running completed legs.
- Any `http_error` rate > 1% (>9/899) on a toolcall arm flags `HARNESS` rather than silently scoring as wrong call.
