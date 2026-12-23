# Pack of Pups and Qwen4 IQ3: replay 899 paired tests

[Results and limitations](https://github.com/notwitcheer/llm-bench-rig/blob/main/reports/pack-of-pups.md) · [Data on Hugging Face](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/tree/main/pack-of-pups) · [Figure](figure.pdf) · [Protocol and amendments](PREREG.md)

The smaller download passed two fewer cases overall. On **56** prompts the two setups got different grades. Find those prompts without downloading either model.

## Recount the saved grades on CPU

From the repository root, Python 3.10 or newer, standard library only:

```sh
cd toolcall/pack-of-pups
sha256sum -c SHA256SUMS
python3 replay.py --show simple_python_89
python3 replay.py --changes
```

Expect 755 both correct, 27 Pups only, 29 IQ3 only and 88 neither. In `simple_python_89`, Pups supplied both school and department; IQ3 supplied only the school. `irrelevance_206` went the other way. `--changes` lists discordant IDs after the summary. Use `--csv /path/to/pairs.csv` for the original Hugging Face download. The replay checks the file digest, recomputes the statistics and makes no model calls. It does not regrade hidden answers.

## Rebuild the inputs or grade a new response

Use a full checkout in a separate Python 3.12 environment with `bfcl-eval==2026.3.23` and the adjacent `toolcall/bfcl_items.py`. From this directory:

```sh
python3 request.py --verify
python3 request.py --id simple_python_89 > request.json
```

The first command checks all 899 request digests. Submit `request.json` unchanged to your own server's `/v1/chat/completions` endpoint, alias `local`. Save the complete non-streaming JSON response as `response.json`. Run `python3 request.py --id simple_python_89 --response response.json` to grade it. No tool execution is required. The checker reads native `tool_calls`, not prose. We verified the adapter against both sets of 899 saved responses before export. The published rows omit raw responses, tool arguments, prompts and reasoning traces.

## Matching the runtime

Use [PrismML's fork at 751851bf](https://github.com/PrismML-Eng/llama.cpp/tree/751851bfd6e0cb217eadcb5d086b5affc391db66) with [the repacker's runtime patch](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/tree/e74a73f399dfdd0e0c3d4223dfedf2ba6eb0043d/runtime) first, then apply [qwen4.patch](qwen4.patch) to the same source tree and rebuild. The second patch adds the `qwen4` pre-tokenizer with `ignore_merges` so both files can run on one build. Check your local source and build before inference. The as-run executable SHA-256 was `b8a9efaa3551c93bc74128568408fd2dbc1a7ac7cb427a21d9f96664c4349119`; the loaded libllama hash was `fd69a622717cbb59b6f28fb7d38fb3fa0a771d11357091304f0e7e51bb3eb3ef` on both arms. Recompiled binaries can differ.

Shared server options apart from the model path and local listening address:

```text
--alias local -ngl 99 --jinja --ctx-size 24576 --parallel 1 --fit off -fa on
--no-cache-prompt --no-context-shift --metrics --reasoning-format deepseek
--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
--reasoning-budget 3072 --reasoning-budget-message "Time to finish thinking and answer."
```

Matching downloads, SHA-256 in file order:

- [Pack of Pups PTQ1_S](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/tree/e74a73f399dfdd0e0c3d4223dfedf2ba6eb0043d): `fa440f1d8db19c5491043fb1da62724f89e71c013e25bee4cf3ea3c965036335`
- [Qwen4 UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146/UD-IQ3_XXS): first `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb`, second `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`. Keep both files together. The default branch is not a pin.

## Data dictionary

Each row in `data/pairs.csv` contains one `id`, BFCL `category`, `request_sha256` (SHA-256 of Python `json.dumps(payload, sort_keys=True).encode()`) and matched `prompt_tokens`. For each prefix (`pups_`, `iq3_`): `result` is the grade, `finish` the API finish reason, `calls` the number of native calls, `output_tokens` the completion token count, `prefill_tps` and `decode_tps` the server's prompt and generation rates in tokens/s, `wall_s` the measured client seconds. Correct abstentions count as passes. The ordering is the fixed input order. These are evaluation measurements, not training data or an official BFCL score.
