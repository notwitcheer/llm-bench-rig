# PREREG: Qwen4-35B-A3B-EXL3-16GB replication (pre-registered before any GPU run, rev 4, item 9d7)

Rev 4 supersedes the 9d6 rev 3 PREREG (predecessor runs: 9d4 HARNESS at startup on exllamav3 1a572759; 9d6 HARNESS at short_text generate on missing transformers in venv-exl3-dev, after startup passed at 78.55 s and 17850 MiB peak; see below). Written before the first 9d7 GPU run. This document, `runner.py`, `analysis.py`, `test_analysis.py` and `test_runner_api.py` are frozen by `FROZEN.sha256`. The queue item is not in that frozen set: it pins the hashes of those four files and checks `FROZEN.sha256` in its preflight. The item's own hash is recorded with the staging record, not here.

## Question

Does the checkpoint `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` at revision `7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5` start and complete real text and tool-call requests on one RTX 5090 when loaded with a requested 16 GiB per-device VRAM budget, using ExLlamaV3 at `7664d484e0f44d15c65bf1b89259649b185ebd4c` (turboderp-org/exllamav3 `dev`, 40-char SHA pinned in runner.py and in the queue item)? Whether the 16 GiB budget actually holds is a measured question, answered by the readout, not assumed.

## Predecessor and reason for rev 4

9d6 (rev 3, pinned `turboderp-org/exllamav3` dev `7664d484`) passed startup (load 78.55 s, measured peak 17,850 MiB with `--cache_size 266240 --cache_quant 4 --mtp --gpu_split 16`, resolving the 9d4 EXL3 hyper-connection tensor fault), then failed `short_text` at phase `generate` with failure class `harness`: `ModuleNotFoundError: No module named 'transformers'` at `exllamav3/tokenizer/tokenizer.py:947` (`hf_chat_template` imports `transformers` lazily; upstream lists `transformers>=4.50.0` only under the optional `eval` extra, and 9d6's CPU API tests mocked `hf_chat_template`). No text, tool-call or context leg ran on 9d6. 9d7 does not reuse 9d4 or 9d6 measurements.

9d7 changes, and only these: (1) `transformers==5.27.0` is installed and pinned in `venv-exl3-dev` (`logs/reqs-dev-9d7.txt`, 0 existing packages changed); (2) an unmocked CPU chat-template preflight (`runner.py --chat-template`) runs on the real checkpoint over `SHORT_PROMPT`, `TOOL_PROMPT + TOOLS`, and all five `ctx_*` targets (`8192` to `262144`) before any GPU work; (3) `long_prompt` measures the marginal tokens per repeated `FILLER` sentence (handling BPE cross-boundary merging that caused the 9d6 formula to undershoot `8192` at `7840`, caught live by `--chat-template` on CPU before any GPU load); (4) the fresh runner dir `runner-9d7/`, run dir `run-9d7/`, and `FROZEN.sha256` are generated. The legs, budgets, verdict rules and cap rules are unchanged from rev 2 and rev 3.

### Earlier predecessor (rev 3 / 9d6)

9d4 (rev 2, pinned `turboderp-org/exllamav3` master `1a572759`) stopped at the startup load with failure class `harness`: `ValueError: Required tensor mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight not found`. The checkpoint stores every hyper-connection projection as EXL3 tensors (`.trellis`, `.suh`, `.svh`, `.mcg`) and the master loader only reads the dense `.weight`. No GPU leg of 9d4 ran past startup, so 9d4 produced no model result. 9d6 does not reuse 9d4 measurements.

9d6 changes, and only these: (1) the pinned loader is `dev` `7664d484`, whose `GatedResidual._load_proj_weight` falls back to the EXL3 projection; (2) a CPU tensor-key preflight (`runner.py --tensor-keys`) runs before any GPU work, so a missing tensor is reported as a CPU check, not as a startup ValueError on the card; (3) the item's own tests and frozen hashes are regenerated. The legs, budgets, verdict rules and cap rules are unchanged from rev 2.

## Tensor-key preflight (CPU, before the GPU leg)

`runner.py --tensor-keys` reads the index `model.safetensors.index.json` and the shard headers (JSON only, no tensor bytes). It instantiates the two components that `init()` builds (text: `Model.from_config(config)`; MTP draft: `Model.from_config(config, component="mtp")`) and applies a rule per module class, taken from the pinned dev source. A module class without a rule fails the check (fail closed). It requires: every `GatedResidual` site (text attn/mlp for layers 0 to 39, the top-level mixer, and the MTP attn/mlp/mixer) to resolve `input_mix_weight_{down,up}` through the real branch (`.weight`, or the EXL3 group `[[sv,svh],[su,suh],trellis]` plus `.mcg`), with the EXL3 trellis dimensions consistent between down and up; `hc_norm.weight`; `block_inject_weight.weight` for the combine sites; every linear (`.weight`, or EXL3 `.trellis`, `.mcg`, su/sv group with trellis dims equal to the module's in/out features); embeddings; RMSNorm (including stacked alt keys); the GatedDeltaNet `A_log` and `dt_bias`; the PLE `conv1d.weight`; the NGram tables and their parent head tables; the MTP `pre_fc_norm_hidden.weight`; and the index integrity against the shard headers. The vision tower (`model.visual.*`) is not built by the text or MTP components of `init()`, so it is reported as not instantiated and is not a startup requirement. Exit 0 is PASS, 2 is FAIL. The item treats FAIL as a CPU failure before any Donald drain.

Verification of the check itself: a copy of the index with one MTP EXL3 tensor removed fails with the exact 9d4 key (see the status note).

## Configuration under test

- `--gpu_split 16`: the load-time VRAM budget per device, as ExLlamaV3's own `model_init` help describes it. This is a request (`cap_requested_by_budget: true`). Enforcement is the measured outcome: the peak whole-card VRAM from nvidia-smi (1 Hz samples) must stay at or below 16 GiB (16384 MiB) for the 16 GB claim to hold.
- `--cache_size 266240` tokens, `--cache_quant 4` (INT4 KV), `--mtp` (the checkpoint's own MTP head as the draft model), greedy sampling (`ArgmaxSampler`), `max_new_tokens` 256.
- n-gram drafting is off (`ngram_match_min` 0, the default). No hybrid drafting.
- No other GPU process runs during the GPU leg. The queue item stops the local inference service only if it is active at launch, and restarts it only in that case.
- The run starts no earlier than its NOT_BEFORE block start (Tue 2026-12-08 14:10 Europe/Paris). Before that the item exits 3 without touching the card.

## Legs (in order)

| leg | content | pass condition |
|---|---|---|
| startup | load with the configuration above | load returns without error |
| short_text | fixed prompt asking for the literal `ALPHA-9D4` | the completion contains `ALPHA-9D4` |
| tool_call | one `get_weather` tool schema, user asks for the weather in Lyon, tools passed to the chat template | the completion contains `get_weather` and `Lyon` |
| ctx_8192, ctx_32768, ctx_65536, ctx_131072, ctx_262144 | a chat prompt with a 4-digit code near the start and filler text sized to the target rendered length; the question asks for the code | the completion contains the code |

Legs stop on the first failure of `short_text` or `tool_call`. Each record stores the requested and completed prompt tokens, time to first token, time to last token, the stop reason, the accepted and rejected draft counts, nvidia-smi peak VRAM and the process peak RSS.

Deadline rules, both conservative:

- Earliest-deadline guard, before any model load: the remaining time must cover the startup budget plus the smallest pending leg budget (or just the smallest pending leg budget if startup is done). Otherwise the runner exits 3 without loading.
- Per-leg guard: a leg starts only if its full budget fits before the deadline. Otherwise the runner exits 3 and that leg stays pending.

A leg is skipped when its own JSON exists (resumable). A failed startup is terminal.

## Budgets (estimates, not measurements)

Per-leg budget in card minutes: startup 12, short_text 4, tool_call 6, ctx_8192 10, ctx_32768 15, ctx_65536 20, ctx_131072 30, ctx_262144 40. Sum 137 (expected). Worst case for the first block is 179.

## Failure classes

- `model`: any exception while loading or generating that is not in the harness list, and generator error stages.
- `harness`: our code or API drift: ImportError, AttributeError, NotImplementedError, KeyError, TypeError, ValueError (including a long prompt short of its target), AssertionError.
- `oom`: the message contains "out of memory".

## Verdict rule (unchanged from rev 2)

- REPRODUCED: startup, short_text and tool_call pass, every ctx leg passes, and the measured peak VRAM is at or below 16 GiB.
- REPRODUCED ON 32 GB, NOT UNDER 16 GB: the same full pass, but the measured peak exceeds 16 GiB. A full pass over the cap is never reported as a plain REPRODUCED.
- REPRODUCED, CAP NOT MEASURED: the same full pass with no VRAM samples. The 16 GiB outcome is unknown.
- PARTIAL: startup, short_text and tool_call pass, and a ctx leg is missing or failed. Over the cap the verdict reads PARTIAL ON 32 GB, NOT UNDER 16 GB. No claim beyond the completed legs.
- NOT REPRODUCED HERE: startup, short_text or tool_call fails with failure class `model` or `oom`. The failing phase is reported.
- HARNESS: a failure with failure class `harness`. Reported as HARNESS and never counted as a model failure.
- INCOMPLETE: the run stopped before the short_text and tool_call legs, or there is no startup record.

Under the cap, the verdict is unchanged. Speed fields keep time to first token, time to last token and the engine's own timings separate. Results are specific to this engine and configuration: there is no cross-engine comparison and no quality-parity claim from short probes.

## Tests that run before the GPU leg

- `test_analysis.py`: 13 synthetic readout tests (every fixture is flagged `synthetic`).
- `test_runner_api.py`: 57 CPU-only tests: 39 against the pinned ExLlamaV3 call surface (signatures, build_args, prompt tensor handling, Job and ArgmaxSampler construction, stream parsing, classification, and run_legs control flow with an injected fake generator) and 18 synthetic tests of the tensor-key rules (the 9d4 signature, EXL3 and dense proj resolution, shape checks, fail-closed unknown class, NGram and MTP hidden norm). They do not load the checkpoint and do not run the Qwen4 parity tests shipped with ExLlamaV3.
- `runner.py --tensor-keys` on the real checkpoint (CPU): PASS required, see the status note for the exact counts.

## Not in scope for this item

- No quality evaluation of the checkpoint against the card's perplexity numbers.
- No 256K claim unless the 262144-token leg completes with its real encoded prompt.
- No generic llama.cpp or other-engine fit or speed claim.
