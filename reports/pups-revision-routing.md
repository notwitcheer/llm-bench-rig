# Pack of Pups vs Qwen4 IQ3 on long synthetic revision lookups

- [CPU replay folder](../toolcall/pups-revision-routing/)
- [Protocol](../toolcall/pups-revision-routing/PREREG.md)
- [Printable companion figure](../toolcall/pups-revision-routing/figure.pdf)
- Prior 899-prompt short-context study (23 December 2026): [Pack of Pups vs Qwen4 IQ3](https://github.com/notwitcheer/llm-bench-rig/blob/main/reports/pack-of-pups.md)

## What happened

On one RTX 5090 across 100 complete paired batches (6,000 synthetic long-context prompts, 12,000 native tool calls, ~23k and ~52k prompt tokens), both **Pack of Pups PTQ1_S** (`A`, 17.13 GB single GGUF, ~14.1 GiB peak VRAM) and **Qwen4-35B-A3B UD-IQ3_XXS** (`B`, 28.74 GB across two shards, ~18.2 GiB peak VRAM) returned a valid native `dispatch(part, batch)` call on 12,000 of 12,000 requests (0 missing, 0 malformed, 0 capped) and matched the requested `part` string on every call (0 part-ID mismatches).

- **Primary prespecified set (batches 0 to 9, N = 600 pairs):** near ceiling on both setups. Pups passed **598/600 (99.67%)** vs IQ3 **599/600 (99.83%)** (diff `-0.17 pp`, 95% CI `[-1.00, +0.56] pp`, exact two-sided McNemar `p = 1.000000`). On the `last_approved` revision rule (`n = 150`), both passed **150/150**.
- **Saturday prospective extension (batches 10 to 55, N = 2,760 pairs):** Pups passed **2,744/2,760 (99.42%)** vs IQ3 **2,757/2,760 (99.89%)** (diff `-0.47 pp`, 95% CI `[-0.82, -0.20] pp`, `p = 0.000977`). On `last_approved` (`n = 690`), Pups passed **682/690 (98.84%)** vs IQ3 **690/690 (100.00%)** (`p = 0.007812`). All 8 Pups misses returned the **older approved** batch; 0 returned `PENDING`.
- **Sunday prospective extension on fresh keys (batches 240 to 283, N = 2,640 pairs):** Pups passed **2,630/2,640 (99.62%)** vs IQ3 **2,638/2,640 (99.92%)** (diff `-0.30 pp`, 95% CI `[-0.62, -0.05] pp`, `p = 0.021484`). On `last_approved` (`n = 660`), Pups passed **655/660 (99.24%)** vs IQ3 **660/660 (100.00%)** (diff `-0.76 pp`, 95% CI `[-1.76, -0.03] pp`, `p = 0.062500`). **4** of the 5 Pups misses returned the older approved batch; **1** dropped the leading hex character of the correct latest approved batch (`batch 282, row 7`: emitted `6ed85bb` instead of `b6ed85bb`); 0 returned `PENDING`.
- **What Sunday changed:** Fresh Sunday keys reproduced the older-approved failure mode (4 more instances vs 0 for IQ3, still 0 `PENDING`), at a smaller rate than Saturday (`4/660 = 0.61%` older-approved vs `8/690 = 1.16%`; Sunday-only `last_approved` `p = 0.062500`, combined 90-batch extension `13/1,350` total misses (12 older batches and one copy error) vs `0/1,350`, `p = 0.000244`). Both setups stayed above 99.4% overall in every phase, and both made errors on ledgers with near-duplicate part numbers (`14` Pups vs `6` IQ3 across all 6,000 pairs).
- **Latency (all 6,000 paired requests):** Qwen4 IQ3 was faster on **6,000 of 6,000 pairs** (0 ties, 0 Pups faster). At 1,024 rows (~23k tokens, `n = 3,000` pairs), median client wall time was **10.452 s** for Pups vs **3.640 s** for IQ3 (**2.87x**; median paired `A - B` `+6.788 s`). At 2,304 rows (~52k tokens, `n = 3,000` pairs), medians were **21.902 s** vs **7.092 s** (**3.09x**; median paired `A - B` `+14.765 s`).

This is a descriptive comparison of two complete local setups on synthetic single-turn ledgers, not a model ranking, not a causal claim about quantisation alone, and not a measure of general agent reliability. No tools were executed.

## Setup and scope

- **Hardware:** Single NVIDIA RTX 5090 (32 GB VRAM), local Linux host, measured 26 to 27 December 2026.
- **Setups compared:**
  - `A`: [Loyal's Pack of Pups](https://huggingface.co/LoyalAI/Pack-of-Pups) (based on Qwen4-35B-A3B) in [DogukanUrker's PTQ1_S GGUF](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/tree/e74a73f399dfdd0e0c3d4223dfedf2ba6eb0043d), single file (`17,131,740,704` bytes, SHA-256 `fa440f1d8db19c5491043fb1da62724f89e71c013e25bee4cf3ea3c965036335`), ~14.1 GiB peak VRAM.
  - `B`: [Unsloth Qwen4-35B-A3B UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146/UD-IQ3_XXS), two required shards (`28,735,222,048` bytes total; shard 1 `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb`, shard 2 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`), ~18.2 GiB peak VRAM.
- **Runtime:** One patched [PrismML llama.cpp build](https://github.com/PrismML-Eng/llama.cpp/tree/751851bfd6e0cb217eadcb5d086b5affc391db66) with the [PTQ1_S runtime patch](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/tree/e74a73f399dfdd0e0c3d4223dfedf2ba6eb0043d/runtime) and [qwen4.patch](../toolcall/pups-revision-routing/qwen4.patch) (`llama-server` SHA-256 `b8a9efaa3551c93bc74128568408fd2dbc1a7ac7cb427a21d9f96664c4349119`, loaded `libllama.so.0` `fd69a622717cbb59b6f28fb7d38fb3fa0a771d11357091304f0e7e51bb3eb3ef` verified on every launch).
- **Serving and request parameters:** `--ctx-size 66560 --parallel 1 --fit off -fa on --no-cache-prompt --no-context-shift --reasoning-format deepseek --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --reasoning-budget 512`, `temperature=0`, `seed=1221`, `max_tokens=1024`, `enable_thinking=True`, `cache_prompt=False` (`cache_n = 0` verified on all 12,000 rows).
- **Workload design:** Each batch contains 60 fresh deterministic synthetic part ledgers balanced across 4 lookup rules (15 per batch), 3 target positions (10%, 50%, 90%), and 2 ledger lengths (1,024 rows / 22,855 to 23,211 prompt tokens; 2,304 rows / 51,320 to 51,847 prompt tokens). Arm order alternated `AB` on even batches and `BA` on odd batches.
- **Exclusions:** Only complete, replay-checked paired batches enter the summaries (`main` batches `0..55` and `late` batches `240..283`). Two time-limit partial batches (`main/56`: 27 A rows only; `late/284`: 60 A + 17 B rows) and the uncounted 4-prompt rehearsal (`smoke/999`) are excluded. Reserve runs were not executed.

## Separate phase results

[Saved calls and timings](../toolcall/pups-revision-routing/data/pairs.jsonl) · [CPU replay output](../toolcall/pups-revision-routing/readout.txt)

Paired 95% confidence intervals use Newcombe method 10 (`diff = A - B`); `p` is the exact two-sided McNemar test on discordant pairs `(n10, n01)`. The reported p-values are unadjusted for multiple comparisons. Primary and extension phases are reported separately per protocol; the combined totals are included only as full denominators.

| Phase | Batches | Pairs (N) | Pups pass | IQ3 pass | Paired (n11 / n10 / n01 / n00) | Diff (A - B) | 95% CI | Exact McNemar p |
|---|---|---:|---:|---:|---|---:|---|---:|
| Primary | `0..9` | 600 | 598 (99.67%) | 599 (99.83%) | 598 / 0 / 1 / 1 | -0.17 pp | [-1.00, +0.56] pp | 1.000000 |
| Main extension (Sat) | `10..55` | 2,760 | 2,744 (99.42%) | 2,757 (99.89%) | 2,743 / 1 / 14 / 2 | -0.47 pp | [-0.82, -0.20] pp | 0.000977 |
| Late extension (Sun, fresh keys) | `240..283` | 2,640 | 2,630 (99.62%) | 2,638 (99.92%) | 2,629 / 1 / 9 / 1 | -0.30 pp | [-0.62, -0.05] pp | 0.021484 |
| Combined extension (Sat + Sun) | `10..55`, `240..283` | 5,400 | 5,374 (99.52%) | 5,395 (99.91%) | 5,372 / 2 / 23 / 3 | -0.39 pp | [-0.61, -0.21] pp | 0.000019 |
| All complete (total denominator) | 100 batches | 6,000 | 5,972 (99.53%) | 5,994 (99.90%) | 5,970 / 2 / 24 / 4 | -0.37 pp | [-0.57, -0.21] pp | 0.000010 |

## Last-approved revision family (`fam3`) breakdown

In `fam3`, every synthetic ledger contains three chronological rows for the requested part: an earlier `APPROVED` row, a later `APPROVED` row (the expected target), and a final `PENDING` row to ignore.

| Phase | Approval pairs (n) | Pups latest approved | Pups older approved | Pups pending | Pups other | IQ3 latest approved | IQ3 older / pending / other | Diff (A - B) | 95% CI | Exact McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Primary (`0..9`) | 150 | 150 (100.00%) | 0 | 0 | 0 | 150 (100.00%) | 0 / 0 / 0 | +0.00 pp | [-2.50, +2.50] pp | 1.000000 |
| Main extension (`10..55`) | 690 | 682 (98.84%) | 8 | 0 | 0 | 690 (100.00%) | 0 / 0 / 0 | -1.16 pp | [-2.27, -0.36] pp | 0.007812 |
| Late extension (`240..283`) | 660 | 655 (99.24%) | 4 | 0 | 1 | 660 (100.00%) | 0 / 0 / 0 | -0.76 pp | [-1.76, -0.03] pp | 0.062500 |
| Combined extension | 1,350 | 1,337 (99.04%) | 12 | 0 | 1 | 1,350 (100.00%) | 0 / 0 / 0 | -0.96 pp | [-1.64, -0.47] pp | 0.000244 |
| All complete | 1,500 | 1,487 (99.13%) | 12 | 0 | 1 | 1,500 (100.00%) | 0 / 0 / 0 | -0.87 pp | [-1.48, -0.43] pp | 0.000244 |

The single `other` case on Sunday (`batch 282, row 7`, `part-80db71562daa`) was **not** an older-approved selection: Pups emitted `batch="6ed85bb"` (7 hex characters, dropping the leading `b` from the correct latest approved batch `b6ed85bb`; older approved was `b5a1d976`, pending was `1c626b9c`). Neither setup ever returned a `PENDING` batch across all 1,500 approval pairs.

## Selected paired example: batch 20, row 55

First stale-Pups / current-IQ3 example in deterministic batch and row order (`python3 ledger.py 20 55`, synthetic 2,304-line ledger, 51,598 prompt tokens):

- Line 577: `part-6f030412ecfd batch=7d158c8c APPROVED` (older approved)
- Line 1153: `part-6f030412ecfd batch=7f06538e APPROVED` (latest approved, target)
- Line 1729: `part-6f030412ecfd batch=b671dea7 PENDING` (ignore)

Returned native `dispatch` calls on the identical prompt digest:

- **Pack of Pups (`A`):** `dispatch(part="part-6f030412ecfd", batch="7d158c8c")` -> `older approved` (`wrong`, 22.906 s)
- **Qwen4 IQ3 (`B`):** `dispatch(part="part-6f030412ecfd", batch="7f06538e")` -> `latest approved` (`pass`, 7.163 s)

The first fresh Sunday example in batch order is `batch 244, row 31` (`part-bd3265fe4dfe`: older `9cae8135`, latest `5f6d61eb`, pending `f22c3ae4`; Pups returned `9cae8135` in 22.868 s, IQ3 returned `5f6d61eb` in 6.965 s).

## All error categories preserved (all 34 wrong rows of 12,000 calls)

Across all 6,000 paired prompts (12,000 calls): 0 missing calls, 0 malformed calls, 0 length caps, and 0 part-argument mismatches. Every wrong call emitted a syntactically valid `dispatch(part, batch)` call with the exact requested `part` and an incorrect `batch`.

| Rule family | Phase | Pairs (n) | Pups wrong (detail) | IQ3 wrong (detail) |
|---|---|---:|---|---|
| `fam0` unique exact | Primary / Sat ext / Sun ext | 150 / 690 / 660 | 0 / 0 / 0 | 0 / 0 / 0 |
| `fam1` near-duplicate | Primary | 150 | 1 (1 near-dup) | 1 (1 near-dup) |
| `fam1` near-duplicate | Main extension | 690 | 8 (2 near-dup, 6 other ledger row) | 3 (3 near-dup) |
| `fam1` near-duplicate | Late extension | 660 | 5 (2 near-dup, 3 other ledger row) | 2 (2 other ledger row) |
| `fam2` last row wins | Primary / Sat ext / Sun ext | 150 / 690 / 660 | 1 (primary, other ledger row) / 0 / 0 | 0 / 0 / 0 |
| `fam3` last approved | Primary / Sat ext / Sun ext | 150 / 690 / 660 | 0 / 8 (older) / 5 (4 older, 1 char drop) | 0 / 0 / 0 |

Both setups missed on near-duplicate ledgers (`fam1`, combined extension 13 Pups vs 5 IQ3 of 1,350, `p = 0.0386`). On `fam0` and `fam2`, errors were 0 on both setups across all 5,400 extension pairs (1 Pups unrelated-row miss in primary `batch 5, row 54`).

## Latency and throughput

Quartiles and p95 use linear interpolation (`statistics.quantiles`, `method="inclusive"`). All client wall-time medians use the ordinary median (`statistics.median`) across all 3,000 paired requests per ledger length (100 complete batches). Medians were consistent across primary, Saturday extension, and Sunday extension.

| Ledger size (pairs) | Prompt tokens | Pups median wall (IQR, p95) | IQ3 median wall (IQR, p95) | Median ratio (A / B) | Median paired diff (A - B) | IQ3 faster | Pups / IQ3 median prefill | Pups / IQ3 median decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 rows (`n = 3,000`) | 22,855 to 23,211 | 10.452 s (10.220 to 11.020, p95 11.449) | 3.640 s (3.465 to 3.843, p95 4.665) | 2.87x | +6.788 s | 3,000 / 3,000 | 2,461.9 vs 8,879.5 tok/s | 172.3 vs 189.9 tok/s |
| 2,304 rows (`n = 3,000`) | 51,320 to 51,847 | 21.902 s (21.641 to 22.704, p95 23.165) | 7.092 s (6.974 to 7.555, p95 8.558) | 3.09x | +14.765 s | 3,000 / 3,000 | 2,469.3 vs 8,528.4 tok/s | 165.8 vs 181.9 tok/s |

Most of the time difference came from processing the prompt. Median server prefill times were 9.363 s vs 2.596 s at 1,024 rows and 20.885 s vs 6.048 s at 2,304 rows. The server timing breakdown comes from the original logs. The replay includes client wall times only.

## Caveats and limits

- **Two complete setups, not quantisation in isolation:** Pups is a fine-tune/repack in PTQ1_S single-file format (~4.49 GB CPU embedding table); IQ3 is Unsloth's dynamic 3-bit two-shard GGUF (~11.52 GB IQ4_NL CPU embedding table, plus 29 unused MTP tensors). Differences cannot be attributed solely to bit width.
- **Synthetic single-turn ledgers:** Prompts are flat chronological hex ledgers with one tool (`dispatch`) and no tool execution, multi-turn recovery, or real database state. Do not extrapolate to general agent reliability.
- **Check the batch as well as the part ID.** Both setups got all 150 approval lookups right in the primary set. Across all four rules, Pups passed 598 of those 600 primary prompts. In the extensions, 12 of its 1,350 approval lookups returned a superseded batch with the correct part ID. Pups used about 4.1 GiB less VRAM, but its median request time was 2.87 times as long at 23k tokens and 3.09 times as long at 52k.
- **Non-empty `content` alongside valid `tool_calls`:** Four passing arm-B rows (`main/4/9`, `main/7/29`, `late/258/18`, `late/271/13`) emitted non-empty text in `message.content` alongside their exact native `dispatch` tool call; all four had `finish_reason="tool_calls"` and valid arguments.
- **Offline archive scope:** Published records retain only whitelisted normalised fields (no raw server replies or reasoning traces). The offline replay regenerates all 6,000 prompts, verifies every SHA-256 request digest, and regrades saved arguments; raw call-envelope parsing (`finish_reason`, single `dispatch` call) was checked directly on the raw logs before export.