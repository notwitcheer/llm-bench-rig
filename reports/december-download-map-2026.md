# December download map: which file to pull, on one RTX 5090 (9d0 to 9d3)

**Rig:** one RTX 5090 (32 GB). llama.cpp b10371 for the Ornith 9B rows and the Qwen3.8-27B comparators. llama.cpp b12923 (02227e87) for every Inkling 2 Mini and Caveling-2-Mini row.
**Subjects:** model files, not families. Ornith-1.5-9B (Q6_K, Q4_K_M), Inkling-2-Mini (UD-IQ2_XXS, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_M), Caveling-2-Mini (Q4_K_M), with the Qwen3.8-27B files they were compared against.
**Pre-registration:** 9d0, 9d1 and 9d2 have a `PREREG.md` and `FROZEN.sha256` in their harness folders (`toolcall/smallcard9d0/`, `toolcall/inkling9d1/`, `toolcall/caveling9d2/`). The 9d3 board ran with the rig's board harness; see the caveats.
**Status:** four items complete. Verdicts: 9d0 NOT SEPARABLE, 9d1 all three files HOLD, 9d2 CUT REPLICATES, 9d3 no verdict (board numbers only).

---

## TL;DR

- **A 9B at 6 bits ties a 27B on single tool calls, and decodes about 3 times faster.** Ornith-1.5-9B Q6_K scored 794 of 899 and the Qwen3.8-27B Q6_K scored 794 of 899. Decode median 184.4 against 61.7 tok/s. The 27B at UD-IQ3_XXS scored 810 of 899, which is not separable from the 9B (p = 0.064). On multi-turn the 27B leads (80 against 69 for the 9B Q6_K), and that gap does not survive correction.
- **Inkling-2-Mini's four files are within 5 points of each other on single tool calls.** The 7.9 GiB UD-IQ2_XXS scored 759 of 899, against 766 for the 15.5 GiB UD-Q4_K_M. On multi-turn the smallest file reasons 41 percent more per entry and takes 48 percent longer on that set.
- **Caveling-2-Mini cut mean reasoning tokens on the frozen tool-call prompts.** On 299 ids (one capped reply removed), 298.1 against 140.9 tokens, -52.8 percent (bootstrap 95 percent -60.5 to -43.8). Both arms use Q4_K_M. Accuracy is not separable on 300 ids (249 against 256 correct, p = 0.092).
- **Fit tiers (budget, not runs on those cards):** the 8 GB tab gets its first file that fits at 16k, Ornith-1.5-9B Q4_K_M. The 12 GB tab adds Ornith-1.5-9B Q6_K and Inkling UD-IQ2_XXS (think-on).
- Worth it if you want a small model on a small card and your tool calls are mostly one-shot. Not worth it if your work is long multi-turn agent sessions and you have the VRAM for a 27B: the 27B leads there, and the Caveling cut is measured on tool calls only.

---

## Setup and what was measured

| item | what it is | regime |
|---|---|---|
| 9d0 | Ornith-1.5-9B Q6_K and Q4_K_M against Qwen3.8-27B UD-IQ3_XXS (plus the Q6_K comparator) on toolcall-v1 | think-on, greedy, 16,384-token cap, ctx 24,576 single-turn, ctx 40,960 multi-turn (100 entries) |
| 9d1 | Four Inkling-2-Mini files, tool calls only, 899 single-turn ids and 100 multi-turn entries | every arm at the template's minimum reasoning effort (`reasoning_effort: none`); the model still reasons at that setting |
| 9d2 | Caveling-2-Mini Q4_K_M against Inkling-2-Mini UD-Q4_K_M, 300 frozen tool-call ids | `reasoning_effort` xhigh (0.99), greedy, 16,384-token cap, ctx 24,576 |
| 9d3 | Five-task board (MMLU, ARC-Challenge, HellaSwag, GSM8K, HumanEval) on the four Inkling files, plus tg128 and pp512 speed | think-on at the template default effort (0.9), greedy, MMLU and HellaSwag on a 0.06 seed-42 sample, the other three full |

Files (GiB, from the speed record of each file):

| file | GiB |
|---|---:|
| Ornith-1.5-9B Q6_K | 6.84 |
| Ornith-1.5-9B Q4_K_M | 5.23 |
| Inkling-2-Mini UD-IQ2_XXS | 7.89 |
| Inkling-2-Mini UD-IQ3_XXS | 10.85 |
| Inkling-2-Mini UD-Q3_K_XL | 12.68 |
| Inkling-2-Mini UD-Q4_K_M | 15.46 |
| Caveling-2-Mini Q4_K_M | 17.13 (18,398,579,616 bytes) |
| Qwen3.8-27B UD-IQ3_XXS (October row) | 11.09 (11,913,559,104 bytes) |
| Qwen3.8-27B Q6_K (October row) | 21.31 (22,884,408,288 bytes, the plain Q6_K, not UD-Q6_K) |

---

## 9d0: Ornith-1.5-9B against Qwen3.8-27B on single and multi-turn tool calls

| arm | single turn, think-on | multi-turn, 100 entries | decode median, single turn |
|---|---:|---:|---:|
| Ornith-1.5-9B Q6_K | 794 of 899 (88.3%) | 69 | 184.4 tok/s |
| Ornith-1.5-9B Q4_K_M | 786 of 899 (87.4%) | 73 | 220.9 tok/s |
| Qwen3.8-27B UD-IQ3_XXS | 810 of 899 (90.1%) | 80 | 93.3 tok/s |
| Qwen3.8-27B Q6_K | 794 of 899 (88.3%) | 81 | 61.7 tok/s |

**Pre-registered primary:** Ornith-1.5-9B Q6_K against Qwen3.8-27B UD-IQ3_XXS, exact two-sided McNemar on the 899 paired ids. 25 ids only the 9B got right, 41 only the 27B. p = 0.064. The net gap was -16 against the -18 needed for p below 0.05. Verdict: **NOT SEPARABLE**.

**Reported, not called:**

- Q4_K_M against the 27B UD-IQ3_XXS, single turn: 786 against 810, p = 0.0049. It survives a Bonferroni correction over the eight comparisons in the readout (0.039).
- Q6_K against the 27B UD-IQ3_XXS, multi-turn: 69 against 80, p = 0.043. It does not survive the same correction (0.35).
- Ornith-1.5-9B Q6_K against the Qwen3.8-27B Q6_K, single turn: 794 against 794, 40 and 40 discordant ids, p = 1.0.

So every arm leans toward the 27B, and the Q4_K_M file falls behind on single calls. The 27B does not win multi-turn on this evidence.

Speed (speed record, 16k sweep): tg128 189.98 tok/s for Q6_K and 229.17 for Q4_K_M. The single-turn decode medians above come from the same runs.

**Limits:**

- The Ornith GGUFs on the bench box are the 2026-08-20 cut (repo commit 85bf2b98), not the current revision. The current Q6_K LFS size differs from the local file.
- Each arm renders its own official template. The frozen ids are shared; the rendered prompt bytes are not.
- The 27B rows ran on 2026-10-15 and 16, on b10371 with the same parser.
- Ornith is a different family and GGUF maker from the Qwen 27B. This is a comparison of two files, not an architecture-controlled test.
- The Ornith licence was not verified: the Hugging Face API licence field is empty for both repos.
- Peaks: 7,902 MiB (Q6_K) and 6,504 MiB (Q4_K_M) at ctx 24,576, all on the 32 GB card.

---

## 9d1: which Inkling-2-Mini file

Every arm ran at the template's minimum reasoning effort. The model still reasons there, so these rows sit beside each other only, not beside the think-on rows.

| file | GiB | single turn (899) | multi-turn (100) | reasoning per multi-turn entry | decode, single turn | peak, ctx 24,576 |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_M | 15.46 | 766 (85.2%) | 54 | 655.6 | 130.8 tok/s | 17,300 MiB |
| UD-Q3_K_XL | 12.68 | 771 (85.8%) | 56 | 696.2 | 133.9 tok/s | 14,628 MiB |
| UD-IQ3_XXS | 10.85 | 762 (84.8%) | 52 | 654.7 | 135.6 tok/s | 12,806 MiB |
| UD-IQ2_XXS | 7.89 | 759 (84.4%) | 46 | 925.9 | 142.8 tok/s | 9,790 MiB |

Against the reference file UD-Q4_K_M (exact McNemar, Holm over three, 5-point margin): UD-IQ3_XXS holds (p = 0.689, Holm 1.0), UD-IQ2_XXS holds (p = 0.477, Holm 1.0), UD-Q3_K_XL holds (p = 0.522, Holm 1.0). None of the three falls behind.

The cost of the smallest file: the UD-IQ2_XXS spends 41 percent more reasoning per multi-turn entry (925.9 against 655.6) and takes 48 percent longer on that set (1,930 s against 1,305 s). Its single-turn reasoning mean is 166.7 tokens against 128.5 for UD-Q4_K_M.

**Limits:**

- The multi-turn set is 100 entries. The intervals overlap widely: UD-IQ2_XXS at 46 and UD-Q4_K_M at 54 is a lead, not a finding.
- The single-turn rows are at minimum effort. Compare them only with each other.
- The smallest file's multi-turn leg has 3 entries with capped steps and 2 force-terminated entries (the leg summary has the detail).
- 9d1 is tool calls only. The board rows for the same four files are in 9d3.

---

## 9d2: Caveling-2-Mini against Inkling-2-Mini, reasoning tokens on tool calls

Both arms at `reasoning_effort` xhigh (0.99), greedy, 300 frozen ids, the same prompt bytes on every id (sha256 equal for all 300).

| measure | Inkling-2-Mini UD-Q4_K_M | Caveling-2-Mini Q4_K_M | change |
|---|---:|---:|---:|
| mean reasoning tokens, 300 ids | 333.9 | 140.4 | -58.0% (bootstrap 95% -68.4 to -45.8) |
| mean reasoning tokens, 299 ids (capped reply removed) | 298.1 | 140.9 | **-52.8%** (bootstrap 95% -60.5 to -43.8) |
| median per-id ratio, Caveling over Inkling | | | 0.61 |
| share of ids where Caveling is lower | | | 88.3% |
| mean completion tokens | 446.7 | 300.5 | -32.7% |
| mean wall seconds per item | 3.56 | 2.66 | -25.3% |
| decode median | 130.8 tok/s | 119.9 tok/s | |
| correct, of 300 | 249 (83.0%) | 256 (85.3%) | McNemar 3 against 10, p = 0.092 |
| peak VRAM, ctx 24,576 | 17,294 MiB | 19,226 MiB | |

**Verdict:** CUT REPLICATES on both the 300-id and the 299-id reading. The number to carry is -52.8 percent with its interval.

**Why the capped reply is removed:** one Caveling reply (`irrelevance_196`) opened its thinking block and never closed it. It hit the 16,384-token cap and counts 0 reasoning tokens under the frozen count. Counting it at the cap instead gives -41.6 percent (bootstrap 95% -58.9 to -20.7). That is a sensitivity check, not in the pre-registration.

**Secondary, minimum effort (not the card's setting):** Inkling 125.0 reasoning tokens against Caveling 79.2 (-36.7%, bootstrap 95% -41.1 to -32.1).

**The card's own claim (context, not tested here):** the Caveling model card reports -43.1% reasoning tokens at xhigh over nine suites (n 3,935, vLLM, temperature 1.0), and -54.9% on its BFCL v4 row (n 750). Its "same score" claim (88.2 against 87.7 on the nine suites) is not a tool-call test and is not checked here.

**Limits:**

- Accuracy is underpowered. The smallest detectable gap at 80 percent power is about 3.4 points. The 2.3-point accuracy difference in the table (83.0 against 85.3) is not a verdict.
- Two quantisers, so the gap is the fine-tune and the quant together. The two files are 1.79 GB apart.
- Greedy decoding on tool calls, one run. The card reports temperature 1.0.
- Tool calls only, not the card's nine suites.
- Caveling uses more VRAM than the Inkling Q4_K_M file at the same context (19,226 against 17,294 MiB). It is larger on disk too.

---

## 9d3: the four Inkling files on the five-task board

Think-on at the template default effort (0.9), greedy, MMLU and HellaSwag on a 0.06 sample (819 and 602 items, seed 42), ARC-Challenge, GSM8K and HumanEval full. Engine b12923. Scores are percent correct, with the counts in brackets. Capped replies (16,384 tokens) score as no answer.

| file | GiB | MMLU | HellaSwag | ARC-Challenge | GSM8K | HumanEval | q_avg | VRAM peak (16k sweep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ2_XXS | 7.89 | 81.56 (668/819) | 83.89 (505/602) | 97.10 (1,138/1,172) | 96.89 (1,278/1,319) | 90.85 (149/164) | 90.06 | 10,068 MiB |
| UD-IQ3_XXS | 10.85 | 84.00 (688/819) | 83.22 (501/602) | 97.10 (1,138/1,172) | 96.89 (1,278/1,319) | 93.29 (153/164) | 90.90 | 13,084 MiB |
| UD-Q3_K_XL | 12.68 | 84.37 (691/819) | 85.38 (514/602) | 96.50 (1,131/1,172) | 97.35 (1,284/1,319) | 95.12 (156/164) | 91.74 | 14,906 MiB |
| UD-Q4_K_M | 15.46 | 84.37 (691/819) | 84.72 (510/602) | 96.25 (1,128/1,172) | 97.12 (1,281/1,319) | 93.90 (154/164) | 91.27 | 17,580 MiB |

Speed (tg128 and pp512, the same engine): UD-IQ2_XXS 147.6 and 6,544 tok/s; UD-IQ3_XXS 139.8 and 6,677; UD-Q3_K_XL 138.8 and 7,487; UD-Q4_K_M 134.4 and 7,826.

**Limits:**

- q_avg is the mean of the five task scores. The readout gives no interval for the average. Per-task 95 percent Wilson intervals overlap across the four files, so do not rank these four by q_avg. The ranking the picker shows is by the average, and the picker's own rule says intervals that overlap are not ranked.
- MMLU and HumanEval are floors. Capped replies score as no answer: MMLU 91, 73, 69 and 69 capped (11.1, 8.9, 8.4 and 8.4 percent of scored items, in the order of the table); HumanEval 12, 11, 8 and 8.
- MMLU and HellaSwag are a 0.06 sample. The other three tasks are full.
- Think-on at the template default effort. Not comparable with a think-off row on the board.
- Engine b12923 for these rows, against b10371 for the older board rows.
- Unsloth UD quants only.
- Run on one card at ctx 24,576. The tier labels in the picker are a budget from the measured peak, not runs on 8, 12 or 16 GB cards.
- The board harness was re-gated once during the item, after the first block's counted output existed. The change was logged as a deviation. It changed how tasks are scheduled, not the prompts, the cap, the sample, the effort or the scoring.

---

## Fit tiers (the picker's rule)

The picker's card-fit rule: a file is `no` if its size is larger than the card. Otherwise `yes` when the measured peak plus 768 MiB of headroom fits, and `tight` when the file fits but the 16k peak does not. The peak used here is the higher of the 16k speed-sweep peak and the measured peak at ctx 24,576 on the tool-call or board run of the same file. Every tier is re-derived from these numbers, not from file size.

| file | GiB | peak used | 8 GB | 12 GB | 16 GB | 24 GB | 32 GB |
|---|---:|---:|:---:|:---:|:---:|:---:|:---:|
| Ornith-1.5-9B Q4_K_M | 5.23 | 6,504 | yes | yes | yes | yes | yes |
| Ornith-1.5-9B Q6_K | 6.84 | 7,902 | tight | yes | yes | yes | yes |
| Inkling-2-Mini UD-IQ2_XXS | 7.89 | 10,068 | tight | yes | yes | yes | yes |
| Inkling-2-Mini UD-IQ3_XXS | 10.85 | 13,084 | no | tight | yes | yes | yes |
| Qwen3.8-27B UD-IQ3_XXS (October) | 11.09 | 13,088 | no | tight | yes | yes | yes |
| Inkling-2-Mini UD-Q3_K_XL | 12.68 | 14,906 | no | no | yes | yes | yes |
| Inkling-2-Mini UD-Q4_K_M | 15.46 | 17,580 | no | no | tight | yes | yes |
| Caveling-2-Mini Q4_K_M | 17.13 | 19,226 | no | no | no | yes | yes |

The 8 GB tab had no file that fit at 16k before this bundle. Ornith-1.5-9B Q4_K_M is the first.

---

## Caveats that travel with every number above

- These are model files on one RTX 5090 (32 GB). "12 GB" and "16 GB" are budgets from measured peaks, not runs on those cards. Decode on a smaller card will be slower.
- Think-on and minimum-effort rows are different regimes. Do not put a 9d1 row next to a 9d3 row as if they were the same test.
- Caveling and Inkling differ in quantiser and in fine-tune. The 9d2 gap is both together.
- Two builds are in play: b10371 for the Ornith and Qwen 27B rows, b12923 for the Inkling and Caveling rows. Cross-build comparisons are not like-for-like.
- The Ornith GGUFs are not the current revision of that repo.
- Qwen3.8-27B rows are from October. They are the comparator files as they were then.
- Board averages have no interval in the readouts. Per-task intervals are in the readout files.
- The picker rows are staged, not live. The Space shows the previous 43-row table until the data is pushed.
- Licences were not checked for these files.

---

## Sources

- 9d0 readout (`readout.json`, Ornith 9B against the Qwen 27B rows): `toolcall/smallcard9d0/` holds the PREREG and FROZEN hashes. Readout and per-leg summaries are published with the next harness push.
- 9d1 readout (`readout/readout.json`, `readout/mcnemar.json`): `toolcall/inkling9d1/` holds the PREREG and FROZEN hashes.
- 9d2 analysis (`readout/analysis.json`, nine legs of `items.jsonl`): `toolcall/caveling9d2/` holds the PREREG, FROZEN hashes and the renderer. Per-item reasoning counts are in the readout.
- 9d3 board (`quality.json`, `speed.json`, per-task detail files, `quality.regime.txt`): one folder per file, published with the next harness push.
- Qwen3.8-27B comparator rows: `dataset/toolcall_v1.csv` (file bytes, single-turn and multi-turn counts) and `dataset/card_fit.csv` (size and peak).
- Picker rule: `scripts/card_fit.py`, `fit()`. Picker data build: `build_data.py` in the Space folder.
