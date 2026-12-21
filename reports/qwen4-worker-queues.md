# why a CSV took longer to process but finished 39 seconds earlier

Qwen4-35B-A3B UD-Q4_K_M on one RTX 5090, 21 December 2026. [code, protocol and offline replay](https://github.com/notwitcheer/llm-bench-rig/tree/main/agent-capacity-followup) · [download the tables](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/tree/main/qwen4-workers)

Job 121 in the last batch asked the model to add up a column of 12 amounts and save the sum. The file and answer (`6240`) were identical. The two runs started their own clocks when the queue opened.

| Workers | Waiting | Processing | Answer ready |
|---:|---:|---:|---:|
| 1 | 110.50 s | 0.88 s | 111.38 s |
| 2 | 93.65 s | 1.43 s | 95.08 s |
| 4 | 69.37 s | 2.66 s | 72.03 s |

With four workers the job started 41.13 seconds sooner. Processing took an extra 1.78 seconds, leaving a net saving of 39.35 seconds. That's one example (`rep=9`, `r9-j120`, seed `9120`), not the average saving. The video is a log replay.

## did that happen on the other files?

Of the 1,269 jobs correct in both the one- and four-worker runs, **1,241 took longer to process but finished earlier** with four. This is a post-run check on matched jobs. Including failures, the same timing pattern held for 1,400 of 1,440 jobs. The one-worker run alone got 56 right, the four-worker run alone got 46 right, and both missed 69. The extra throughput didn't mean more correct answers.

## six batches, 240 jobs each

The planned comparison was correct outputs per elapsed batch second, including time spent on failures. Four workers delivered a median **1.543x** as many per second as one. Two versus one was 1.337x; four versus two was 1.166x. These are medians of six paired rate ratios, not ratios of medians.

| Batch | Worker order | Correct out of 240 (1 / 2 / 4) | Seconds (1 / 2 / 4) | Rate ratio, 4 vs 1 |
|---:|:---|:---|:---|---:|
| 2 | 1, 2, 4 | 220 / 214 / 210 | 243.9 / 184.2 / 155.0 | 1.502 |
| 4 | 1, 4, 2 | 220 / 221 / 222 | 233.4 / 168.4 / 152.8 | 1.542 |
| 5 | 2, 1, 4 | 216 / 216 / 220 | 248.6 / 190.9 / 139.8 | 1.812 |
| 7 | 2, 4, 1 | 219 / 215 / 212 | 234.5 / 162.9 / 148.4 | 1.530 |
| 8 | 4, 1, 2 | 224 / 224 / 225 | 232.4 / 169.5 / 146.1 | 1.597 |
| 9 | 4, 2, 1 | 226 / 224 / 226 | 225.7 / 179.9 / 146.2 | 1.544 |

| Metric | 1 worker | 2 workers | 4 workers |
|:---|---:|---:|---:|
| Correct / 1,440 | 1,325 | 1,314 | 1,315 |
| First correct result (s) | 0.90 | 1.33 | 2.21 |
| 120th correct result (s) | 123.66 | 97.11 | 78.93 |
| Whole batch (s) | 233.98 | 174.69 | 147.29 |
| Median wait (s) | 115.36 | 87.91 | 70.99 |
| Median processing (s) | 0.82 | 1.25 | 2.06 |
| GPU J per correct output | 323.5 | 226.3 | 175.8 |
| Peak GPU memory (MiB) | 24,614 | 25,316 | 26,680 |

Except for counts and peaks, these are ordinary medians across six batches (average the two middle values). For wait and processing we take the ordinary median within each batch first. The original diagnostic readout also has nearest-rank percentiles; these differ slightly. Processing includes inference, tools and verification. First and 120th refer to completion order, not input positions. Board energy uses 1 Hz samples over the batch, not wall power or server startup.

## what happened to chat?

While the file queue ran, a separate client sent short requests roughly every two seconds, one at a time, with a 16-token output limit. The metric is time to first visible token, not time to complete a reply.

| Workers | Valid probes | Excluded outside window | Median batch p95 (ms) | Worst batch p95 (ms) |
|---|---:|---:|---:|---:|
| Chat only | 180 | 0 | 86 | 87.1 |
| 1 | 708 | 6 | 144 | 146.8 |
| 2 | 526 | 7 | 189 | 209.4 |
| 4 | 443 | 6 | 243 | 290.8 |

All 24 windows met the stated target: nearest-rank p95 at most one second, zero errors and at least 20 valid samples. The 60-second chat-only reference always ran first with two server slots. It is not a matched control for every slot count.

## limits and sources

One card, one model, six batches of short synthetic tasks. A scripted client ran model-selected tools with thinking off. Each configuration got one more server slot than worker count and 32,768 tokens per slot, so total context and slot count changed too. There was no reserved physical chat slot. No significance test or general coding-agent claim. The earlier 24-job pilot is excluded.

[Protocol](https://github.com/notwitcheer/llm-bench-rig/blob/main/agent-capacity-followup/PREREG.md) · [attempts](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/resolve/main/qwen4-workers/attempts.csv) · [windows](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/resolve/main/qwen4-workers/windows.csv). Run `python3 replay.py` from the linked harness directory to check the paired counts, first results and rates without a GPU.
