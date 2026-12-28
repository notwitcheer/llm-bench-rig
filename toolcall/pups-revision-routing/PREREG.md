# Protocol: synthetic long-context revision lookups (26 to 27 December 2026)

Sanitised public copy of the study protocol frozen prior to data collection.

- **Question:** When does a local native tool call pick the wrong record in a long chronological ledger?
- **Scope:** Standalone new workload comparing two complete local setups on one NVIDIA RTX 5090 (not a causal quantisation claim, not a model ranking, not a continuation of earlier short-context tests).
- **Setups:**
  - `A`: Pack of Pups `PTQ1_S` (single GGUF, CPU `per_layer_token_embd`)
  - `B`: Qwen4-35B-A3B `UD-IQ3_XXS` (two-shard GGUF, CPU `per_layer_token_embd`)
- **Runtime:** Same patched `llama-server` executable and loaded `libllama.so.0`, 66,560 context, prompt cache off (`cache_n = 0`), greedy (`temperature = 0`, `seed = 1221`), 512 reasoning token budget, 1,024 max output tokens. All tool calls synthetic; no tools executed.
- **Balanced design:** Equal rotation of four lookup rules (`fam0` unique exact lookup, `fam1` 16 near-duplicate part IDs, `fam2` latest revision / last row wins, `fam3` selective update / last `APPROVED` row ignoring `PENDING`). Two ledger lengths (1,024 and 2,304 rows) and three target positions (10%, 50%, 90%), balanced across every two consecutive batches (15 prompts per rule per batch of 60). Fresh deterministic keys in every batch; alternating setup order (`AB` even batches, `BA` odd batches).
- **Rehearsal & stops:** Distinct uncounted 4-prompt rehearsal covering all four rules on both setups prior to counted batches. Regrade every saved response from the regenerated request digest and exact target. Stop a batch arm if 10 malformed or capped responses occur. Never rerun a scored row or backfill a missing score. Stop by schedule deadline, never by score.
- **Analysis split:**
  - **Primary:** First 10 complete ordered batches (`0..9`, 600 pairs), reporting paired difference, discordances, and paired 95% confidence interval (no winner claim).
  - **Prospective extensions:** Subsequent complete ordered batches (`main` `10..55`, `late` `240..283` on fresh Sunday keys), reported separately by phase and rule family.
  - **Exclusions:** Only complete, replay-checked matching batches enter descriptive summaries. Interrupted time-limit partials (`56`, `284`) are excluded.
