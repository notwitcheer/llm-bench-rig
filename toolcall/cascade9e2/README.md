# When the right batch is in the wrong field

[Report](https://github.com/notwitcheer/llm-bench-rig/blob/main/reports/cascade-tools.md) · [Hugging Face tables](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/tree/main/cascade-tools) · [ledger protocol](long/PREREG.md) · [budget protocol](PREREG.md)

At about 52k input tokens, Cascade 3 returned 134 correct structured calls out of 150. Qwen4 returned 150. Inspect the 16 text-only answers or try the same synthetic inventory on another setup.

## Replay on CPU

From a checkout, Python 3.10+ with no dependencies:

```sh
cd toolcall/cascade9e2
sha256sum -c SHA256SUMS
python3 replay.py --show 2304_71
python3 replay.py --request 2304_71 > request.json
```

The first Python command checks 900 ledger records, shows one selected pair and summarises 7,192 BFCL scores. Look for `5d1d0740` in the text on one side and in the parsed arguments on the other. Try `2304_74` for two valid calls. The second command writes a genuine request, not a response. The replay makes no network requests and runs no tools. Use `--data DIR` for a local copy of the two CSVs downloaded from Hugging Face.

## Run a matched example

Serve one file at a time, under alias `local`. For the ledger we used these llama-server flags with the model path supplied via `-m`:

```text
--alias local -ngl 99 --jinja --ctx-size 66560 --parallel 1 --fit off -fa on
--no-cache-prompt --no-context-shift --metrics --reasoning-format deepseek
--reasoning-budget 512 --reasoning-budget-message "Time to finish thinking and answer."
```

For Qwen4 add `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`. Submit the JSON to your local `/v1/chat/completions`. A matching response has exactly one `dispatch` in `choices[0].message.tool_calls`, with `part` and `batch` matching the generated answer. No actions are needed. Don't count a string in `content` as a call. For the whole set use case IDs 0 through 149, with each case visiting `(64,1024,2304)[(case+j)%3]` for j=0,1,2. Use `payload(id, None, None)` from `replay.py` for the request and expected values. Report your build, quantisation, template and token counts alongside results. A single case is a diagnostic, not a score.

## Optional BFCL request adapter

In a full checkout, the adjacent `bfcl_items.py` and `toolcall-v1/manifest.json` supply the checker and frozen IDs. Use a separate Python 3.12 environment with `bfcl-eval==2026.3.23`. `python budget.py --verify` regenerates all 7,192 request hashes. `python budget.py --id parallel_multiple_70 --arm C1 --mode greedy` prints one request. Supply `--response FILE` to grade a **raw llama-server chat response** including timings, not a log wrapper. For this test use the flags above with context 16384 and server reasoning budget 3072; the request sets its own budget. See the report for order, limits and sampling. The budget CSV contains saved grades, not BFCL answers. The portable adapters exclude the original host-specific service management.

## Data dictionary

- `ledger.csv`: join on `id` across C and Q. `depth` is list length, `case_id` repeats across lengths and `target_row` starts at 1. `functions` is JSON containing only the function objects from the native calls. `text` is the returned content (empty if absent). No reasoning field. `prefill_s` is server prompt time. See `2304_71` for the worked example.
- `budget.csv`: join on `mode,id` across C0, C1, Q0, Q1. 0 requests 512 reasoning tokens, 1 requests 3,072. `n_calls` counts returned calls. A correct abstention can pass. `sample` uses the same IDs as `greedy`.
- Both: C = Cascade 3, Q = Qwen4. `result` is the frozen grade, `finish` the API finish reason, `forced` the reasoning stop message indicator, `wall_s` observed client seconds, `prompt_tokens` and `output_tokens` server usage, `decode_tps` server generation rate, `budget` requested reasoning tokens, `request_sha256` SHA-256 of Python `json.dumps(payload, sort_keys=True).encode()`. No prompt reuse or tool execution. Data are evaluation records.
