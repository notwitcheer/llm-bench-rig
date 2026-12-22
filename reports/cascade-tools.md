# Cascade 3 found all 150 batches. Why did only 134 tool calls count?

22 December 2026 · one RTX 5090 (32 GB) · [offline replay and request builder](https://github.com/notwitcheer/llm-bench-rig/tree/main/toolcall/cascade9e2) · [data on Hugging Face](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/tree/main/cascade-tools)

In the longest test, both models returned the requested part and batch on all 150 prompts. The difference was where the values appeared. With the tested Cascade 3 file, llama.cpp returned 16 answers as ordinary text with no structured tool call. With the Qwen4 file, all 150 were valid calls. Cascade had lower median latency. For a client that depends on `message.tool_calls`, I would pick Qwen4 for this task.

## Inspect one pair

Case `2304_71`, selected to illustrate the difference, not as a typical latency. Row 2,074 in a synthetic list of 2,304 parts says `part-609a0854e0dc batch=5d1d0740`. Both requests have the same payload hash. Here is Cascade's `message.content`:

```text
dispatch(part="part-609a0854e0dc", batch="5d1d0740")
```

No entry in `message.tool_calls`. Qwen4 returned `dispatch` in `message.tool_calls[0].function.name` with this arguments string:

```json
{"part":"part-609a0854e0dc","batch":"5d1d0740"}
```

That distinction matters when debugging an apparent retrieval failure. Inspect both fields, then validate the arguments. Do not execute text that looks like a function call. This test never dispatched anything. It grades the API response, and cannot isolate the model, template or parser as the cause.

## How often did it happen?

Each row below has 150 matched requests per file. For a pass the API had to return exactly one `dispatch` call with both arguments correct and no extras. Times are median client wall seconds per request, including prompt processing and generation, excluding model loading.

| Parts | Cascade 3 correct | Qwen4 correct | Cascade 3 seconds | Qwen4 seconds |
|---:|---:|---:|---:|---:|
| 64 | 150 | 150 | 0.752 | 1.008 |
| 1,024 | 148 | 150 | 2.421 | 2.996 |
| 2,304 | 134 | 150 | 4.868 | 6.195 |

The [predeclared primary comparison](https://github.com/notwitcheer/llm-bench-rig/blob/main/toolcall/cascade9e2/long/PREREG.md) was the longest list. Median input lengths were 52,039.5 and 51,556 tokens respectively. Both passed 134 cases. Only Qwen4 passed the remaining 16. Difference 10.67 percentage points, exact two-sided McNemar p = 0.0000305. Across the three sizes the same 150 case numbers recur with different batch values. Do not treat them as 450 independent pairs. Targets were placed near 10%, 50% or 90% of each list, 50 per position. The other sizes are descriptive.

A post-run check found both correct strings exactly once in the text of all 18 misses across sizes. All had `finish_reason=stop`. Examples include Python-like calls, XML fragments and a bare pair of values. These remain misses under the original rule. A passing pair for comparison: `2304_74`, 4.811 s and 6.128 s.

## Does a longer reasoning budget help?

A [question about lengthy reasoning before a tool call](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/10) prompted a separate experiment. That report used a different quant and a coding workflow. We tested a single turn on 899 unique BFCL v4 items (toolcall-v1 sets S1 to S4, including 100 irrelevance items). This is not an official BFCL score or a replication of that session. We requested 512 or 3,072 reasoning tokens with thinking enabled, 4,096 total output tokens and a 16,384-token context. The same items ran in both decoding modes.

| Decode | File | Correct at 512 | Correct at 3,072 | Request seconds, 512 / 3,072 | Forced endings, 512 / 3,072 |
|---|---|---:|---:|---:|---:|
| Greedy | Cascade | 592 | 595 | 926.20 / 968.63 | 39 / 1 |
| Greedy | Qwen4 | 780 | 780 | 900.64 / 915.88 | 1 / 0 |
| Sampled | Cascade | 576 | 574 | 1,199.38 / 1,368.60 | 72 / 11 |
| Sampled | Qwen4 | 765 | 765 | 1,167.64 / 1,160.44 | 9 / 0 |

[Primary budget comparison](https://github.com/notwitcheer/llm-bench-rig/blob/main/toolcall/cascade9e2/PREREG.md): greedy Cascade, 1 item correct only at 512 and 4 only at 3,072 (exact two-sided p = 0.375). No clear gain and no proof of equivalence. With sampling the corresponding counts were 8 and 6 (p = 0.791). The shorter setting cut summed Cascade request time by 4.4% greedy and 12.4% sampled. These timings are for the BFCL subset, not the inventory test. One sampled seed, no retries. Forced endings count the configured end-of-thinking message in the reasoning field, not output truncations.

## Reproduction notes

- C: [0xref Nemotron Labs Cascade 3 30B A3B FiskQ](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF), Q5_0, revision `d08ccfad63207e0d19780e9dbce4535efb816114`. Q: [Unsloth Qwen4 35B A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), UD-Q4_K_M with per-layer token embeddings on CPU. Different quants, templates, tokenisers and placement. These are two local setups, not an architecture comparison or an agent ranking.
- [llama.cpp 72a780e6a](https://github.com/ggml-org/llama.cpp/commit/72a780e6a), native chat completions, one slot, no draft or prompt reuse. Ledger: greedy, thinking on, 512 reasoning tokens requested, 1,024 total output tokens, 66,560 context. BFCL greedy order C0 C1 Q1 Q0, sampled Q0 Q1 C1 C0. Seed 1221, sampled temperature 1, top_p 0.95, top_k 0, min_p 0. No real tools executed.
- The release contains 900 ledger responses with projected function data and text, plus 7,192 BFCL outcomes and timings. No reasoning traces, model weights, BFCL prompt copies or machine-specific launch scripts. Both sets were regraded from the saved responses before export. The offline replay independently grades the ledger and aggregates the recorded BFCL grades. The optional BFCL adapter rebuilds requests and grades new responses.
- Medians use the midpoint for even samples. Replay p95 is nearest rank. Correct per hour divides successes by summed request seconds and multiplies by 3,600. It is not a sustained serving measurement. See the [replay guide](https://github.com/notwitcheer/llm-bench-rig/tree/main/toolcall/cascade9e2) for inputs, controls and checksums.
