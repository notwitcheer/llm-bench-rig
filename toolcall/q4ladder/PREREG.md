# 9d5 qwen4-35b-a3b quant ladder: PREREG

Frozen before any counted output. Item 9d5, subject: the Qwen4-35B-A3B model file on ONE RTX 5090, under the qwen4 engine build (llama.cpp 72a780e6a, build 12974). The subject is never Hermes Agent. Identity: witcheer only.

## 0. scope and what this freeze does not claim

- It freezes rungs, file identity, the `--ple` regime, the harness lineage, the lean leg set and the verdict rules. It does NOT freeze a result: no leg has run on the GPU.
- The served slot is closed (9d2z readout: KEEP). Nothing here changes `~/llama-swap/config.yaml`.
- The ladder readout script is NOT built yet. Until a `q4ladder_readout.py` is written, reviewed and added to FROZEN (by amendment), no verdict is printed. The raw artifacts are the counted output.
- The GPU legs of the item have NOT been smoke-tested. The only checks run before this freeze are CPU-side (header, sha256, CPU `--ple` load, tokenizer parity, DRYRUN plan).

## 1. rungs (run order, sequential)

Baseline (NOT re-run, counted in 9d2z): UD-Q4_K_M, shard 1 `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` 23,664,328,800 B, sha256 `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76`; shard 2 sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (on disk, `~/models/qwen4-35b-a3b/UD-Q4_K_M/`).

| rung | slug | file 1 (shard 1) | bytes | sha256 (computed on capsule 2026-12-07) | HF LFS oid | table (shard 2) |
|---|---|---|---:|---|---|---|
| R1 | q4ladder-r1-ista-iq3xxs | ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | 187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d | 187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d | `--ple` on the unsloth UD-IQ3_XXS shard 2 (IQ4_NL, PLE-only) |
| R2 | q4ladder-r2-ud-iq3xxs | unsloth/Qwen4-35B-A3B-GGUF `UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` | 17,214,963,808 | 5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb | 5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb | hardlink of the on-disk shard 2 |
| R3 | q4ladder-r3-ud-q3kxl | unsloth/Qwen4-35B-A3B-GGUF `UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` | 19,360,743,520 | 3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967 | 3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967 | hardlink of the on-disk shard 2 |
| R4 | q4ladder-r4-ud-iq2xxs | unsloth/Qwen4-35B-A3B-GGUF `UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` | 11,876,524,128 | 514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295 | 514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295 | hardlink of the on-disk shard 2 |

Shard 2 (11,520,258,240 B, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`) is ONE file on disk, hardlinked (same inode, device 64512, link count 4) into `ladder/UD-IQ3_XXS/`, `ladder/UD-Q3_K_XL/`, `ladder/UD-IQ2_XXS/` under each rung's own `-00002-of-00002` name. The hardlinks were checked by inode and by sha256 on the link path. Zero extra disk.

R5 (UD-IQ2_S, 14.02 GB) is NOT admitted. Adding it needs an amendment before any counted output.

Disk: 461 GB free before the download; 401 GB free after it (floor 122 GB; `df -h /` on capsule, 2026-12-07 09:32).

Verification of the shard-1 files: each sha256 is computed from the downloaded bytes and compared to the HF tree-API LFS oid (the oid is the sha256) for the same path. Both must match. `FROZEN.sha256` (top level) lists all four rung files by absolute path.

R1 (ISTA) has no `-00002` file in the ISTA repo. Its shard 2 is the unsloth table above, read through `--ple`.

## 2. the `--ple` regime (exact)

- R1 load: `llama-server -m <ISTA shard 1> --ple <unsloth UD-IQ3_XXS shard 2>`, with `CUDA_VISIBLE_DEVICES=""` for the CPU load gate. The flag `--ple` is an alias of `--shard` (llama-server --help, build 12974; env `LLAMA_ARG_SHARD`).
- In the item, the R1 rung's processes get the same table through `LLAMA_ARG_SHARD=<unsloth shard 2 path>` exported for R1 only (`unset` for R2–R4). This is the same loader path as the flag; the CPU gate loads with the flag as specified.
- The table is the unsloth IQ4_NL table, NOT the ISTA README's recommended BF16 table (40.96 GB). This holds the table constant across the ladder, so R1 vs R2 compares the quantizer, not the table. The ISTA BF16 table is not measured here.
- Layout for every rung (as 9d2z): `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --fit off`, `--jinja --special`, KV f16 or q8_0 per the fit leg.
- Embedded chat template: every rung's `tokenizer.chat_template` sha256 must equal the baseline's (`50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`, qwen4exp). Checked by `tools/gguf_hdr.py --arch-tmpl` (the header read is part of the gate; a rung whose template differs is not run).
- Fallbacks (NOT taken): +11.52 GB engram IQ4_NL file (net 75.51 GB); ISTA BF16 table (net 104.95 GB). Either needs an amendment before any counted output.

Gate result (CPU, 2026-12-07 09:30 to 09:32 CET, `logs/cpu-ple-gate-r1.sh`, `proof/cpu-ple-gate-r1.json`):
- `--ple` load: the server came up on CUDA-hidden CPU, `/health` HTTP 200. Log: `model has unused tensor blk.40.*` x30, the same warning as the baseline's CPU server (`proof/cpu-tok-server.log`), so the MTP head is loaded-but-unused in both builds (no `--spec-type` on this path).
- tokenizer parity against the HF tokenizer (`tok/`): 1,998 of 1,998 frozen prompts, 0 mismatches (1,996,951 HF tokens); the four boundary strings equal.
- one-prompt completion (temperature 0): " Paris. The capital of Germany is Berlin", so the table and weights are not garbage on a trivial prompt. This is a sanity check, not a quality measure.
- env route: the item loads R1 with `LLAMA_ARG_SHARD` set to the same path; same completion text. Both routes checked.
- R1 served chat template (from `/props`) contains the ISTA-specific hunk (see below).

**FINDING, blocks R1 under this PREREG (section 2 rule): the ISTA embedded chat template differs from the baseline.**
- baseline (UD-Q4_K_M shard 1): `tokenizer.chat_template` sha256 `50383841da44...` (= the frozen value, 11,373 chars).
- ISTA shard 1: sha256 `fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f` (11,670 chars). NOT the frozen value.
- the diff is one hunk (17 lines, assistant-history rendering): ISTA prefills `<think>` for every assistant turn in history and emits `</think>` directly when effort is off (`if effort == 'off' and not reasoning`). The baseline emits `<think>` + reasoning + `</think>` + content.
- consequence: single-turn raw-mode tc legs (client-rendered from the HF template in `tok/`) are not affected by the embedded template; the agent leg (server `/v1/chat/completions`, `--jinja`) and any multi-turn rendering are. R1 is therefore HELD: it is not admitted, and the item's R1 body DRYRUN fails on the template check. A decision is needed (amendment A1, see section 12), not a silent change.

The fallback download (+11.52 GB engram IQ4_NL file, or ISTA BF16 table) is NOT run. Any `--ple` load failure with the on-disk shard 2 stops the item and is reported.

## 3. MTP head

`blk.40` (MTP head) presence is read from the GGUF header only (`tools/gguf_hdr.py`, no tensor data). Control: the on-disk UD-Q4_K_M shard 1 has `blk.40` with 30 tensors. Result (header only, 2026-12-07): all three unsloth shard 1 files (UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ2_XXS) have `blk.40` with 30 tensors, 911 tensors, 70 KV, arch qwen4exp (same as the control). The ISTA shard 1 also has `blk.40` (30 tensors), 911 tensors, 68 KV. The MTP speed path is not measured here. An absent MTP head in a rung means that rung runs without `--spec-type` on its speed leg and the speed leg says so; no rung is dropped for it.

## 4. harness lineage

- Copied (not moved) from `~/voxel-stage/q4full/`: `nb/` (q4_fit.py, q4_speed.py, q4_cell.py, q4_plan.py, q4_readout.py, est-rev2.env, rows-cmp.json), `tc/`, `tok/`, `at/`, `proof/render/`, `proof/tok-parity.json`, `proof/roundtrip-q4.json`, `proof/gguf-meta.json`. Nothing under `~/voxel-stage/q4full/` was modified. The copies are listed in `nb/FROZEN.sha256` with their sha256.
- New: `tools/gguf_hdr.py` (header-only GGUF parser, stdlib). Control-checked on the on-disk UD-Q4_K_M shard 1 (911 tensors, blk.40 30 tensors, arch qwen4exp) and shard 2 (PLE-only, 1 tensor).
- Body: `nb/9d5-rung-body.sh` is the 9d2z staged-copy body (`9d2z-qwen4-35b-fullpass.sh.staged-copy`, rev 2 / A2) with the replacements made by `tmp-scripts/9d5/make_body.py`: Q → q4ladder; per-rung MD/F1/F2/B1/B2/F2P, slug, ROWF, MANIFEST, RUNLOG, AT_RES/AT_WORK from env; agent row slugs and done stamp per rung; the speed call without `--cmp-model` and with `--only kv,mtp,served`; the header check per rung; the baseline `q4_readout.py` call replaced by a DEFERRED line; labels per rung. Every other line is the 9d2z code.
- Wrapper: `9d5-qwen4-quant-ladder.sh` (night-lib, DRYRUN per rung, NOT_BEFORE, rung loop, exit codes below).

## 5. legs (lean rung, per rung, sequential rungs)

`fit` (context ceiling, f16 and q8_0 KV), `speed` (served decode, f16/q8_0 KV at 0/8k/32k/64k; MTP n-max 1/2/3 at 0/8k; NO comparator), `tc_s5` (toolcall-v1 S5, 100 entries, think-on, ctx 40,960), `tc_st` (toolcall-v1 S1..S4, 899 unique ids, think-on, ctx 24,576), `agent` (agenttest v2, the 30 frozen tasks, -c 65536, f16 row, q8_0 row only where f16 is NOFIT), `board5` (mmlu/arc/hellaswag/humaneval/gsm8k, sample 0.5, think-off, greedy, ctx 8192). gpqa and aime are NOT in this item. The comparator (Qwen3.8-27B Q6_K) is NOT re-run; its 9d2z numbers are printed beside the rungs for context and never enter a verdict.

Card minutes: estimate 82 min per rung (9d2z legs, 5 min cold-load allowance UNVERIFIED), 328 min for four rungs before contingency. Blocks: NOT_BEFORE Tue 01:10 (299 min window, 01:10–06:10 Paris), rungs resume across blocks.

## 6. verdict rules (for the future readout; copied from the proposal, unchanged)

Baseline (9d2z counted): st-on 783 of 899 unique ids; S5 65 of 100; board5 q_avg 90.95 (mmlu 83.1, arc 95.56, hellaswag 93.59, humaneval 89.02, gsm8k 93.48); speed no-draft 186.94 tok/s at d0, 182.01 at d64k; as-served 287.07 at d64k (the 64k as-served figure may read high, acceptance 1.000 over 170 drafts on repetitive text; report with that caveat).

- Statistics: paired, per rung against the baseline, on the same ids. Exact two-sided McNemar on discordant pairs. Holm across the 4 rungs, alpha 0.05, applied separately to st and to S5.
- st (899 ids): HOLDS if rung minus baseline ≥ −5.0 points. FALLS BEHIND if ≤ −5.0 AND Holm-adjusted exact McNemar p < 0.05. Otherwise INCONCLUSIVE. A significant loss inside the margin prints "significant, within margin" and counts as HOLDS.
- S5 (100 entries): HOLDS if the 95% paired CI lower bound of (rung minus baseline) ≥ −10 points. FALLS BEHIND if worse with Holm p < 0.05 AND the point difference ≤ −10. Otherwise INCONCLUSIVE.
- board5 (think-off, greedy): HOLDS if q_avg minus 90.95 ≥ −3.0. FALLS BEHIND if ≤ −5.0 AND at least 2 of 5 tasks are lower. Otherwise INCONCLUSIVE.
- speed: reported only (ratio to the 9d2z baseline at d0, d64k no-draft, as-served d64k). A speed win at a no-draft d64k ratio ≥ 1.10. Speed does not enter the verdict.
- Per rung: FALLS BEHIND if st or S5 is FALLS BEHIND; HOLDS if st, S5 and board5 all HOLDS; INCONCLUSIVE otherwise.
- Minimum detectable effect is an ESTIMATE: S5 at about 24 discordant pairs needs 18 vs 6 for p < 0.05 (a net gap of about 12 points); st resolves a 5-point gap at about 15 percent discordance.

## 7. gates (any trip makes the rung INCONCLUSIVE; a rerun needs an amendment before counted output)

- first-50 gate: more than 5 harness failures in the first 50 records of an arm stops the item (exit 4), as in 9d2z.
- tokenizer parity against HF on the frozen prompts: 100 percent. CPU gate run on the ISTA `--ple` load: `tok_parity.py` on the 1998 frozen prompts plus the four boundary strings, compared to the HF tokenizer of the unsloth baseline (`tok/`, the same tokenizer files). 9d2z baseline: 1,998 prompts, 0 mismatches.
- special parity on the tc legs: byte-equal 20 of 20 on the smoke set (9d2z A2) and 0 mismatches on the full frozen set (the body's `special_parity.py`).
- S5: budget aborts or force quits above 0 make S5 INCONCLUSIVE.
- st: capped rows above 2 percent mark the leg as a floor; INCONCLUSIVE if the capped rows could change the verdict.
- any leg incomplete at the end of the rung's blocks: INCONCLUSIVE, resume noted.
- chat template per rung equal to the baseline (section 2): a rung failing this is not run.

## 8. not built / deferred (blocking for any verdict, not for the run)

- `q4ladder_readout.py` (paired McNemar, Holm, CI, verdict prints) is not written. The item prints "ladder readout DEFERRED" and writes no verdict.
- `9d5-rung-body.sh` has no GPU smoke. The first real run is the first GPU use of the derived body. A failure in a leg is recorded by the body's tombstone logic (two failures per leg) and the rung is not counted until the readout is built.

## 9. schedule

- NOT_BEFORE: Tue 2026-12-08 01:10 Europe/Paris = epoch 1796688600 (`TZ=Europe/Paris date -d '2026-12-08 01:10' +%s`, checked). Before it the wrapper exits 3 after the CPU checks, no drain, no card use. It never competes with 9d4 (Mon 14:10, epoch 1796649000).
- Queue order (`~/idle-queue/`, lexical): 9b1 (weekday yield), 9d4 (Mon 14:10), 9d5 (waits for Tue 01:10).
- Pre-count schedule update (2026-12-07 ~16:10 CET, zero counted output): NOT_BEFORE pulled forward from Tue 2026-12-08 01:10 (`1796688600`) to Mon 2026-12-07 14:10 (`1796649000`) because 9d4 exited COMPLETE at 14:10:19 (`HARNESS` at startup load), freeing the remainder of the Mon 14:10-17:10 block. Rungs, files, harness, legs and verdict rules are unchanged.
- Exit codes: 0 all rungs complete; 3 partial or NOT_BEFORE (resumable); 2 preflight; 4 harness stop; 1 a rung failed (others continue).
- Donald: drained by the body only for its GPU section, restored by the body's EXIT trap; 9b1 and 9d4 are never touched by this item.

## 10. open UNVERIFIED points

- ISTA `--ple` on the GPU (the CPU gate is the only load test).
- HF download pace (measured: about 70 MB/s on 2026-12-07).
- Cold-load time per 12 to 19 GB file (not measured).
- Speed of MTP on either ISTA or unsloth IQ builds (not measured).
- The served-slot question is closed; nothing here reopens it.

## 11. freeze

`FROZEN.sha256` (top level) and `nb/FROZEN.sha256` (harness only, no GGUF; the body and the wrapper check this one on each launch). Both are written after the PREREG and the item files are final.

## 12. amendments and decisions

- A1 (2026-12-07, pre-count resolution, zero counted output yet): R1 (`ISTA-DASLab GSQ-RCO IQ3_XXS`) embeds chat template `fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f`, which differs from the baseline `UD-Q4_K_M` template (`50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`) in one assistant-history hunk. Rather than accept a template confound or re-run the baseline, the exact baseline GGUF template was extracted to `nb/chat-template-50383841.jinja` (sha256 `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78`, frozen in `FROZEN.sha256`) and passed to R1 via `LLAMA_ARG_CHAT_TEMPLATE_FILE`. CPU-only `/props` verification on `llama-server` `72a780e6a` (port 8311, CUDA hidden) confirmed R1 serves the byte-identical baseline template (11,372 vs 11,373 bytes; `llama-server` strips the single trailing newline on `--chat-template-file`). All five arms (baseline `9d2z` + R1-R4) therefore run under one identical chat template and one identical IQ4_NL n-gram table (pure quantiser comparison).

- A2 (2026-12-08, readout freeze per s0/s8; all R1-R4 counted artefacts complete and untouched, verdict rules s6 and gates s7 unchanged): `nb/q4ladder_readout.py` (sha256 `a47171b0688434a1d6b6724ad202d42f17a5454dfcb60099c604782cd4304b44`) and `nb/test_q4ladder_readout.py` (sha256 `167f80aefe17301c617e9e99a7fd152b6d1b83c9aac2e0024d3351b9481b5fc1`, 91/91 unit tests passing, CPU only, read-only on results) reviewed, cross-checked independently against raw JSONL stores, and added to `FROZEN.sha256` and `nb/FROZEN.sha256`. Non-gating baseline text errata recorded from `9d2z` `speed.json` (`de3f6655...`) via `--self-check`: `f16_kv` depth 0 no-draft decode measures `195.85` tok/s (s6 text wrote `186.94`); `served_q4_mtp2_f16` depth 65536 draft acceptance measures `0.8511` over `188` drafts (s6 text wrote `1.000` over `170` drafts). Neither enters any verdict; speed ratios divide by the measured `9d2z` `speed.json` values.
