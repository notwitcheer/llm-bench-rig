# Qwen4-35B-A3B UD-Q4_K_M full pass vs Qwen3.8-27B Q6_K, on one RTX 5090

**Rig:** single RTX 5090 32GB · llama.cpp master 72a780e6a (build 12974) for every Qwen4 leg · Qwen3.8-27B Q6_K as the served comparator
**Subject:** `Qwen4-35B-A3B` UD-Q4_K_M (file 1 of 2 on the card) against the file served today
**Pre-registration:** `toolcall/qwen4full/harness/nb/PREREG.md`, sha256 `6555ad43…` (rev 2, after amendments A1 and A2, before any counted output)
**Status:** all 9 legs complete. Served-slot word: **KEEP**.

---

## TL;DR

- **Qwen4-35B-A3B UD-Q4_K_M does not earn the served slot.** On the S5 multi-turn toolcall set it loses 65 vs 81 of 100 (exact McNemar p = 0.0015). The pre-registered rule makes any loss beyond the margin a KEEP.
- **Everything else is a tie or a loss inside the noise band.** Single-turn toolcall 783 vs 794 of 899 (p = 0.26). Hermes agent 27 vs 28 of 30 (p = 1.0). GPQA-diamond think-on 161 vs 157 of 198 (p = 0.57). AIME 2026 at 32k 25 vs 25 of 30 (p = 1.0). Board5 q_avg 90.95 vs 93.66, a loss beyond the ±1.2 margin, but board5 is not a served-slot leg.
- **Speed at 64k is 2.14x as served and 3.29x without the draft** (287.07 vs 134.31 tok/s with MTP n-max 2; 182.01 vs 55.34 tok/s no draft). The as-served figure rests on one repetitive 64k reply and a Q6_K draft acceptance of 1.000. Treat it as a ceiling, not as a number for real work (see the speed caveat).
- **Context:** Qwen4 loads at 262,144 tokens with f16 and with q8_0 KV on this card. That is a load-and-small-prefill ladder result, not a full-window fill.
- One run per leg, one card, one engine build for the Qwen4 side. The verdict is about these two files on this card under this build. It is not a general ranking of the two models.

![The served-slot decision: Qwen4 scores 65 against Qwen3.8's 81 of 100 on multi-turn tool calls](qwen4-35b-a3b-fullpass-card.png)

## Setup

| item | Qwen4-35B-A3B UD-Q4_K_M | Qwen3.8-27B Q6_K (comparator) |
|---|---|---|
| file | `UD-Q4_K_M-00001-of-00002.gguf`, 23,664,328,800 B (+ 11,520,258,240 B second shard, n-gram table, read from disk) | single file, 22,884,408,288 B |
| source | `unsloth/Qwen4-35B-A3B-GGUF`, repo sha `85a51187…`, LFS oids match the local sha256 | the file `~/llama-swap/config.yaml` serves today |
| engine, Qwen4 legs | llama.cpp master `72a780e6a`, build 12974 (carries ggml-org/llama.cpp#33626) | see the engine table below |
| layout flags | `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` | none (single-file GGUF) |
| reasoning effort | think-on legs at `high` (the template accepts low, high, xhigh, off; medium, minimal, max return HTTP 400); board5 think-off (`off`) | effort as recorded in the comparator's own regime strings (not re-checked here) |
| sampling | toolcall, board5, GPQA, AIME greedy; agent rows with the card's sampling (temp 1.0, top_p 0.95, top_k 20, min_p 0) | greedy for the scored comparator legs; the c1 and fresh agent rows used the card's sampling |
| token caps (ours) | 16,384 for toolcall and GPQA, 32,768 for AIME | the same |
| toolcall parser | `toolcall-v1-parser-2` (frozen `qwen38_xml.py`, unchanged) | the same |

Engine builds across the comparator rows:

| row | build |
|---|---|
| Qwen4, all legs | llama.cpp master 72a780e6a (build 12974) |
| Qwen3.8 Q6_K board5, toolcall, GPQA, AIME (comparator) | llama.cpp b10371 |
| Qwen3.8 Q6_K fresh agent row (comparator) | bolt cd0a5b6a1 (build 11668) |
| Speed legs, both files | the same binary (72a780e6a): one `--bin` for both configs |

Hermes Agent for the agent legs: `v0.22.5+17312.gcaafe53` (commit `caafe5389ae5`) on both the Qwen4 row and the fresh Qwen3.8 row. The older c1 Qwen3.8 row ran Hermes `9bda188`; it is printed as context only.

Toolcall legs (single-turn and S5) run in raw mode: token-id prompts rendered with the Qwen4 HF chat template, sent to `llama-server /completion`, with `--special` so the control tokens reach the parser. This is Hermes-free. The agent legs are the only Hermes-driven legs.

## Per-leg results

Paired tests are exact two-sided McNemar on the same ids (per-item files in `run/paired/`). Margins are the item-77 margins, unchanged; the PREREG has the reasoning.

| leg | Qwen4 UD-Q4_K_M | Qwen3.8 Q6_K | discordant (Q4 only / Q6 only) | exact p | margin | verdict |
|---|---:|---:|---:|---:|---|---|
| tc single-turn, 899 unique ids | 783 (87.08%) | 794 (88.32%) | 34 / 45 | 0.2604 | ±2.5 pts (diff −1.22) | tie |
| tc S5 multi-turn, 100 entries | **65** | **81** | 4 / 20 | **0.0015** | win/loss needs p < 0.05 | **loss** |
| agent, 30 Hermes tasks | 27 | 28 (fresh row) | 0 / 1 | 1.0 | lead under 3 tasks | tie |
| board5 q_avg (5 tasks, think-off, greedy) | 90.95 | 93.66 | n/a (aggregate) | n/a | ±1.2 pts (diff −2.71) | loss, not a served-slot leg |
| GPQA-diamond think-on, 198 items, cap 16,384 | 161 (81.31) | 157 (79.29) | 16 / 12 | 0.5716 | ±3 pts | tie |
| AIME 2026, 30 problems, cap 32,768 | 25 (83.33) | 25 (83.33) | 2 / 2 | 1.0 | ±2 problems | tie |

Board5 per task (Qwen4 vs Q6_K): mmlu 83.10 vs 85.28, arc_challenge 95.56 vs 96.67, hellaswag 93.59 vs 94.34, humaneval 89.02 vs 94.51, gsm8k 93.48 vs 97.50. The Q4_K_M class comparator (93.17) is in the readout and was not re-derived in this pass.

Agent detail: Qwen4 fails t06, t22 and t23. The fresh Q6_K row fails t06 and t23. Both rows hit the same t06 budget failure. Wall time was 672.4 s for Qwen4 against 2,308.1 s for the fresh row (different tool-call volumes: 215 against 295). Approval blocks were 23 for Qwen4 and 17 for the fresh row; tool errors other than approval were 7 and 14. The c1 row (30/30 on Hermes 9bda188) is context only and is in no verdict.

### S5 loss, checked

- Both `multi_turn.jsonl` stores hold 100 unique entries with the same id set. Zero force quits, zero budget aborts, zero context limits, zero entries short of their turns, on both sides.
- Of the 20 entries only the comparator gets right, 17 fail on `instance_state_mismatch` and 3 on `execution_response_mismatch`.
- One of those 20 (`multi_turn_base_94`) also carries a malformed step. Without that entry the split is 4 vs 19, still below p = 0.05.
- Qwen4 emitted 1,084 steps, every one ended by EOS with `<|im_end|>` stripped (725 ok, 357 no_call, 1 malformed_structure, 1 leaked). The comparator emitted 1,158 (799 ok, 359 no_call).
- Read: the loss is the file's calls under this regime. It is not a parser or cap artefact on the checks above. The comparator's older engine build (b10371) remains a named confound.

## The KEEP decision

PREREG section 7, applied by the readout code and not by hand:

- **SWAP** needs no loss beyond the margins on S5, single-turn and agent, plus either a win on one of them, or all three tied and the 64k as-served ratio at least 1.5x with the q8_0 ceiling at 131,072 or more and 1.5 GiB free at peak.
- **KEEP** = a loss beyond the margin on any of the three.

S5 is a loss beyond the margin (4 vs 20 discordant, p = 0.0015). The readout prints `served-slot: KEEP` and `served-slot reason: a loss beyond the margin on s5`. The readout never changes the served config. The served configuration is unchanged.

## Speed

Served decode (llama-server timings, 256 predicted tokens per record). Sampling as the server recorded it: temp 1.0, top_p 0.95, top_k 20, min_p 0.05. The PREREG card setting is min_p 0.0, so the speed legs deviate on min_p (see caveats). Not llama-bench.

| config | d0 | d8k | d32k | d64k | acceptance d64k |
|---|---:|---:|---:|---:|---:|
| Qwen4 f16 KV, no draft | 195.85 | 199.04 | 191.12 | 182.01 | - |
| Qwen4 q8_0 KV, no draft | 193.61 | 190.63 | 167.80 | 146.08 | - |
| Qwen4 f16, MTP n-max 1 | 252.03 | 275.81 | - | - | - |
| Qwen4 f16, MTP n-max 2 | 257.63 | 319.37 | - | - | - |
| Qwen4 f16, MTP n-max 3 | 242.63 | 315.60 | - | - | - |
| Qwen4 f16, as served (MTP n-max 2) | 268.17 | - | - | **287.07** | 0.851 |
| Qwen3.8 Q6_K f16, no draft | 64.26 (27-token reply, not used) | - | - | 55.34 | - |
| Qwen3.8 Q6_K f16, as served (MTP n-max 2) | 95.89 (27-token reply, not used) | - | - | **134.31** | 1.000 |

- As-served pair at 64k: 287.07 / 134.31 = **2.137x**. No-draft pair at 64k: 182.01 / 55.34 = **3.289x**. The no-draft pair is printed beside the as-served one; only the as-served pair is the served-slot clause.
- Both 64k replies carry the same text hash (`23fcb03198d985f0`). The Q6_K draft acceptance is 1.000 over 170 drafts. The same hash shows up in the Qwen4 no-draft 64k run, the q8_0 64k run and the Q6_K no-draft 64k run, so the 64k continuation is one repetitive sequence that both models reproduce. Acceptance on it is not representative of real text: the as-served 64k numbers probably read high. The no-draft pair does not depend on acceptance and is the safer number. This was not verified further.
- Depth 0 served numbers for Q6_K rest on a 27-token reply and are not used.

## Context ceiling (fit)

- f16 KV: ceiling 262,144, no first fail. Card peak 30,204 MiB at the ceiling.
- q8_0 KV: ceiling 262,144, no first fail. Per-process VRAM peak 27,212 MiB, card-wide peak 27,222 MiB at the ceiling.
- Method: one llama-server per ladder point, `-fa on --fit off`, layout flags, about 6k-token prefill and 16 decoded tokens. A point is ok when the reply comes back. This shows the window loads and answers a short prefill at each size. It does not measure quality or full-window fill at 262k.

## Caveats and limits

- **Quant confound:** Qwen4 is UD-Q4_K_M (4-bit dynamic) and the comparator is Q6_K. The pair differs in quant and in model generation, so the result cannot separate the two.
- **Engine-build confound:** the Qwen4 side runs llama.cpp 72a780e6a. The comparator rows for board5, toolcall, GPQA and AIME ran b10371, and the fresh agent row ran bolt cd0a5b6a1. The speed legs are clean (both files on one binary).
- **Hermes confound:** agent rows ran on Hermes `caafe5389a` (v0.22.5). The c1 comparator row ran `9bda188` and is not compared.
- **Layout flags:** the Qwen4 servers run with layout flags (mmap, lazy, per-layer embeddings on CPU). The comparator GGUF is single-file and does not carry the n-gram table.
- **Cap floors:**
  - GPQA: Qwen4 has 24 of 198 items at the 16,384 cap (12.1%). The comparator has 43 of 198 at the cap by completion-token count (21.7%), and its result JSON has no capped field, so the readout prints no comparator cap rate. Both sides score capped items through the reasoning-fallback path (Qwen4 24, Q6_K 43). The cap pushes the comparator's GPQA score down more than Qwen4's, so the 4-item gap in Qwen4's favour is partly cap-driven. This is not a ranking.
  - AIME 2026: Qwen4 4 of 30 capped (13.3%), comparator 7 of 30 (23.3%). Both results are floors under the caps.
  - Caps are ours. The card evaluates at an unlimited budget and samples at temp 1.0; a gap to the card's own numbers is a budget and sampling difference first.
- **Greedy scoring:** toolcall, board5, GPQA and AIME are greedy on every scored leg. The agent rows use the card's sampling, min_p 0.0.
- **Speed sampling deviation:** the speed configs ran min_p 0.05 (the server default), not the PREREG's card setting of min_p 0.0. Decode is measured over 256 tokens, so the effect on the rates is expected to be small, but it was not measured separately.
- **One run per leg, one card, one engine build for Qwen4.** Differences inside the margins are not findings.
- **Not measured:** UD-Q6_K (the second file, not on disk), vision input, the card's own harnesses (Terminal-Bench, SWE-Bench Pro and others), more than one run per leg.
- **Regime strings:** the GPQA and AIME result JSONs for Qwen4 carry the phrase `tokenizer fix add_space_prefix=false` in their regime string. PREREG section 6 says the GGUF has no such key and no tokenizer trap. That phrase is not explained in the run files and was not investigated in this pass.
- **Readout wording:** the readout template's line 1 says "on Hermes Agent tool calls". The S5 and single-turn legs are raw toolcall-v1 (Hermes-free). Only the agent leg is Hermes. Read the S5 result as raw tool-call behaviour, not as Hermes behaviour.
- **PREREG title:** the PREREG header still says "item 9e0". The item was renamed 9d2z at rev 2 (amendment A2). The frozen file is not edited.

## Sources

Paths are relative to the capsule home directory (`~`). Nothing in this list is a staged or public copy; the public copies are under `toolcall/qwen4full/`.

- Queue item (as run): `~/idle-queue/done/9d2z-qwen4-35b-fullpass.sh`, md5 `073a45971fefd46ee4ceaa973802b79a`
- Frozen set and PREREG: `~/voxel-stage/q4full/nb/PREREG.md`, `~/voxel-stage/q4full/nb/FROZEN.sha256`
- Readout: `~/voxel-stage/q4full/readout/readout.md`, `readout.json` (regenerated at the end of the second block)
- Fit: `~/benchmark-rig/results/qwen4-35b-a3b-ud-q4-k-m/fit/fit-f16.json`, `fit-q8_0.json`
- Speed: `~/benchmark-rig/results/qwen4-35b-a3b-ud-q4-k-m/speed.json`
- Board5: `~/benchmark-rig/results/qwen4-35b-a3b-ud-q4-k-m/quality.json`; comparator `~/benchmark-rig/results/qwen3-8-27b-q6-k/quality.json`
- Toolcall: `~/benchmark-rig/results/toolcall-v1/qwen4-35b-a3b-ud-q4-k-m-st-on/items.jsonl`, `…-s5-on/multi_turn.jsonl`; comparator `~/benchmark-rig/results/toolcall-v1/qwen3-8-27b-q6-k-st-on/items.jsonl`, `…-s5-on/multi_turn.jsonl`
- Agent: `~/agenttest-v2/results/q4full/qwen4-35b-a3b-ud-q4km-f16/t*.result.json`; fresh comparator `~/agenttest-v2/results/q4full/qwen38-27b-q6k-fresh/t*.result.json`; c1 context `~/agenttest-v2/results/c1/qwen38-27b-q6k/t*.result.json`
- GPQA: `~/benchmark-rig/results/qwen4-35b-a3b-ud-q4-k-m-thinkon/gpqa_progress.json`, `gpqa.json`; comparator `~/benchmark-rig/results/qwen3-8-27b-q6-k-thinkon-rerun/gpqa_progress.json`, `gpqa.json`
- AIME: `~/benchmark-rig/results/qwen4-35b-a3b-ud-q4-k-m-matharena-32k/ma_aime_2026_progress.json`, `ma_aime_2026_detail.json`; comparator `~/benchmark-rig/results/qwen3-8-27b-q6-k-matharena-32k/ma_aime_2026_progress.json`, `ma_aime_2026_detail.json`
- Parity proofs: `~/voxel-stage/q4full/proof/special-parity.json`, `s5-history-parity.json`, `tok-parity.json`

Run timing: block 1 ran Fri 2026-12-04 14:10:08 to 17:07:18 Paris (eight legs). Block 2 ran Sat 2026-12-05 03:41:59 to 04:06:58 Paris (aime only). Both fall in the heures creuses windows. Card minutes: 202 against a 432-minute estimate.
