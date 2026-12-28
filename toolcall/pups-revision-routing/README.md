# Pack of Pups vs Qwen4 IQ3: replay 6,000 paired revision lookups

- [Full report](../../reports/pups-revision-routing.md)
- [Protocol](PREREG.md)
- [Printable figure](figure.pdf)
- Prior 899-prompt short-context replay: [toolcall/pack-of-pups](https://github.com/notwitcheer/llm-bench-rig/tree/main/toolcall/pack-of-pups)

This folder reproduces the offline verification for 100 complete paired batches (6,000 synthetic prompts, 12,000 native `dispatch(part, batch)` calls) run on one RTX 5090 on 26 to 27 December 2026. No network access, model weights, or GPU are needed to verify the archive.

## Verify the saved calls on CPU

Python 3.10 or newer, standard library only:

```sh
sha256sum -c SHA256SUMS
python3 replay.py
```

`replay.py` enforces the exact frozen batch manifest (`0..9` primary, `10..55` Saturday main extension, `240..283` Sunday late extension on fresh keys; partial tails `56` and `284` excluded), regenerates all 6,000 prompts from `ledger.py`, checks every canonical SHA-256 request digest across both setups, regrades all 12,000 saved argument pairs, prints separate phase summaries with Newcombe 95% intervals and exact McNemar p-values, and displays the selected examples (`batch 20, row 55`, `batch 244, row 31`, and the single 1-character copy drop `batch 282, row 7`). Compare its output against `readout.txt`.

## Export a prompt or grade a new response

```sh
python3 ledger.py 20 55 > request.json
python3 ledger.py 20 55 --response response.json
```

Submit `request.json` unchanged to a compatible `/v1/chat/completions` endpoint (model alias `local`, non-streaming) and pass the saved JSON response to `--response`. `evaluate()` reads native `choices[0].message.tool_calls` only (it never counts text matches as API calls). No tools are executed.

## Matching the runtime and weights

Both setups ran on the same patched [PrismML llama.cpp build](https://github.com/PrismML-Eng/llama.cpp/tree/751851bfd6e0cb217eadcb5d086b5affc391db66) with the [PTQ1_S runtime patch](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/tree/e74a73f399dfdd0e0c3d4223dfedf2ba6eb0043d/runtime) and [qwen4.patch](qwen4.patch):

- As-run `llama-server` SHA-256: `b8a9efaa3551c93bc74128568408fd2dbc1a7ac7cb427a21d9f96664c4349119`
- Loaded `libllama.so.0` SHA-256 (verified on every launch): `fd69a622717cbb59b6f28fb7d38fb3fa0a771d11357091304f0e7e51bb3eb3ef`

Shared server flags (apart from model path and loopback port):

```text
--alias local -ngl 99 --jinja --ctx-size 66560 --parallel 1 --fit off -fa on
--no-cache-prompt --no-context-shift --metrics --reasoning-format deepseek
--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
--reasoning-budget 512 --reasoning-budget-message "Time to finish thinking and answer."
```

Pinned GGUF downloads (SHA-256 in file order):

- [Pack of Pups PTQ1_S](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/tree/e74a73f399dfdd0e0c3d4223dfedf2ba6eb0043d): `fa440f1d8db19c5491043fb1da62724f89e71c013e25bee4cf3ea3c965036335` (`17,131,740,704` bytes)
- [Qwen4-35B-A3B UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146/UD-IQ3_XXS): shard 1 `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb`, shard 2 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (`28,735,222,048` bytes total)

## Data schema (`data/pairs.jsonl`)

Each line is a 9-element JSON array:

`[batch, row, setup, request_sha256, returned_part, returned_batch, grade, wall_s, prompt_tokens]`

- `batch`: integer in `0..55` (`main`: `0..9` primary, `10..55` Saturday extension) or `240..283` (`late`: Sunday extension on fresh keys)
- `row`: integer `0..59` within each batch
- `setup`: `"A"` (Pack of Pups PTQ1_S) or `"B"` (Qwen4-35B-A3B UD-IQ3_XXS)
- `request_sha256`: canonical SHA-256 of `json.dumps(request, sort_keys=True).encode()`
- `returned_part`, `returned_batch`: normalised string arguments extracted from the single verified native `dispatch` tool call
- `grade`: `"pass"` or `"wrong"` (all 12,000 rows had `finish_reason="tool_calls"` and 1 valid native `dispatch` call; 0 `miss`, 0 `malformed`, 0 `capped`)
- `wall_s`: client request wall time in seconds (rounded to 6 decimal places)
- `prompt_tokens`: prompt token count reported by the server (matched across `A` and `B` on all 6,000 pairs)

No raw server responses or reasoning traces are distributed. The offline replay cannot independently verify original raw envelope parsing; that check ran directly against the raw response logs before export.