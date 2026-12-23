# Pack of Pups vs Qwen4 IQ3: 40% less disk space, two fewer passes

[CPU replay](https://github.com/notwitcheer/llm-bench-rig/tree/main/toolcall/pack-of-pups) · [899 pairs on Hugging Face](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/tree/main/pack-of-pups) · [Printable figure](https://github.com/notwitcheer/llm-bench-rig/blob/main/toolcall/pack-of-pups/figure.pdf)

On one RTX 5090, Pack of Pups used 4,160 MiB less peak GPU memory than Qwen4 IQ3. It passed 782 of the same 899 single-turn tool-use tests, compared with 784 for IQ3. The larger download was quicker on 822 requests. If both fit and response time matters, I would use IQ3 for this workload. If memory is tight, I would test Pups with the tools I use most.

## Which prompts changed the result?

| Outcome | Tests |
|---|---:|
| Both passed | 755 |
| Only Pups passed | 27 |
| Only IQ3 passed | 29 |
| Neither passed | 88 |

In `simple_python_89` the user asked for Science students at Bluebird High School. Both returned `db_fetch_records`. Both filtered by school. Only Pups added `department: "Science"`. On `irrelevance_206` the correct action was to abstain. Pups returned `game_find_best_weapon` and IQ3 made no call. These are selected examples, one in each direction. No tool ran.

Across the 100 prompts where no tool applied, Pups returned unnecessary calls 28 times and IQ3 did so 22 times. On the 200 parallel-call prompts Pups passed 186 and IQ3 passed 182. These are descriptive breakdowns, not separate claims of superiority.

## Memory and time

| Measured on 22 December 2026 | Pack of Pups PTQ1_S | Qwen4-35B-A3B UD-IQ3_XXS |
|---|---:|---:|
| Total GGUF bytes | 17,131,740,704 | 28,735,222,048 |
| Peak sampled GPU memory | 13,022 MiB | 17,182 MiB |
| Passed | 782/899 (86.99%) | 784/899 (87.21%) |
| Median request time | 1.213 s | 0.906 s |
| Sum of request times | 1,323.293 s | 989.237 s |
| Median prefill, tokens/s | 1,067.68 | 3,681.65 |
| Median decode, tokens/s | 175.02 | 193.69 |

The IQ3 download needs **both** shards. Its first file is 17.21 GB, close to the entire Pups download, but the second adds 11.52 GB. The Pups file includes its embedding table. Both runs placed that table on the CPU. The disk saving was 40.38% and the sampled VRAM saving was 24.21%. VRAM is the maximum device reading during each server run at roughly one-second intervals, not a minimum card specification or total system RAM. Only a 32 GB RTX 5090 was tested.

Request time is client wall time, excluding model loading and warm-ups. Across matched prompts the median of Pups time minus IQ3 time was +0.309 s. Pups was quicker on 77; there were no ties. These times include answers of different lengths. The median input had 354 tokens and the largest had 6,001. Do not extrapolate the prefill numbers to long context.

## What the score supports

The primary measure was the difference in pass rates, Pups minus IQ3. It was **−0.22 percentage points**. The paired Wald 95% interval was **−1.85 to +1.41 points**, above the prespecified non-inferiority margin of −5 points at its lower end. Pups met that criterion. This does not establish equal accuracy. The exact two-sided McNemar test on 56 discordant pairs gave p = 0.893853. The interval describes item-level variation under this method, not variation across hardware, seeds or users.

These are 899 distinct single-turn BFCL cases from the frozen toolcall-v1 selection, not an official leaderboard score. A correct decision to make no call can pass. The checker assessed native calls and their arguments, not the execution of a workflow. There were no missing records, malformed completions or output caps. No multi-turn tests contributed. See the [protocol](https://github.com/notwitcheer/llm-bench-rig/blob/main/toolcall/pack-of-pups/PREREG.md) and [per-prompt table](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/tree/main/pack-of-pups).

## Reproducing the comparison

- [Loyal's Pack of Pups](https://huggingface.co/LoyalAI/Pack-of-Pups), based on Qwen4-35B-A3B, in [DogukanUrker's PTQ1_S GGUF](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/tree/e74a73f399dfdd0e0c3d4223dfedf2ba6eb0043d), compared with [Unsloth's Qwen4 UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146/UD-IQ3_XXS). The links identify matching weights. The first IQ3 shard on the default branch on 23 December had a different hash despite the same size. Use the pinned revision and check the hashes.
- One [PrismML llama.cpp build](https://github.com/PrismML-Eng/llama.cpp/tree/751851bfd6e0cb217eadcb5d086b5affc391db66) with the repacker's PTQ1_S patch and the [Qwen4 vocabulary change](https://github.com/notwitcheer/llm-bench-rig/blob/main/toolcall/pack-of-pups/qwen4.patch). The GGUF patch alone did not recognise the control’s Qwen4 pre-tokenizer. After the fix the same server executable and loaded library served both files. Neither GGUF was edited.
- Identical request hashes and prompt token counts for each pair. Greedy, one slot, thinking on, 3,072 reasoning tokens requested, 4,096 output cap, 24,576 context, prompt reuse off. Check the [replay instructions](https://github.com/notwitcheer/llm-bench-rig/tree/main/toolcall/pack-of-pups) for flags and hashes.
- Pups ran first. File format, embedding table and tensor inventory differ. IQ3 contains 29 unused prediction tensors. Speculative decoding was off. Run order and file caching may affect timing. This compares two complete setups, not an isolated change to quantisation.
