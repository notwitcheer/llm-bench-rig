> Public copy of the pre-run protocol. A local directory has been removed. Revisions 2 and 3 at the end supersede earlier settings. The raw protocol SHA-256 is `a65bd35e7e4861ef9e562d76952aeb7a7a2e84953a1d1b433015806cdf0a2281`.

# PREREG: Pack of Pups (PTQ1_S, arm A) vs stock Qwen4-35B-A3B UD-IQ3_XXS (arm B), 5090 harness

Status: pre-registration for the harness in `harness/`. Written before any counted GPU output exists. Changing any item below after a counted run starts requires a dated amendment section, not an edit.

## 1. Question

On one RTX 5090 (sm_120), with identical request input, identical server flags, identical budgets and identical grading:
1. Does arm A keep tool-call accuracy against arm B on the frozen single-turn set?
2. What are prefill tok/s, decode tok/s, wall time and peak VRAM for each arm on that same workload?

## 2. Arms and stack

- A: `Pack-of-Pups-PTQ1_S` (`pack-of-pups-PTQ1_S.gguf`, 17,131,740,704 B, sha256 `fa440f1d…036335`, DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF rev e74a73f) on the PrismML 751851bf build with `pack-of-pups-ptq1s-prism.patch`.
- B: stock Qwen4-35B-A3B `UD-IQ3_XXS`, shard 1 `5dd9d1b3…ecb` (17,214,963,808 B) plus shard 2 (11,520,258,240 B).
- Binary: the same binary for both arms when feasible (`stack_label = same-binary`, a sha256 match on `PUPS_BIN` and `STOCK_BIN`). If the two binaries differ, the label is `stack-comparison` and both binary hashes go in `plan.json`. The arm B binary is never assumed to be the same build; the label records what ran.
- Arms run sequentially, one `llama-server` alive at a time, on `127.0.0.1:$PORT`. No speculative decoding (no MTP), no PLE/Engram offload flags beyond what the GGUF needs by default. Identical flags for both arms (`INTERFACE.md`, `server_flags`).

## 3. Input and budgets (identical across arms)

- Items: 899 counted single-turn ids, `data/ids-899.txt`, from manifest sets S1..S4 of the frozen toolcall-v1 list (manifest sha `eccb1bb4…54e5`), ordered as in cascade9e2 `getids` so the first-N prefix matches the 9e2 screen.
- Smoke: 10 ids from bfcl simple_python outside the counted set (`data/smoke-10.txt`), uncounted.
- Request: native `/v1/chat/completions` with the BFCL-built `tools` and `messages`; `temperature 0, top_p 1, top_k 0, min_p 0, seed 1221`; `enable_thinking true`; `reasoning_budget_tokens 3072`; `max_tokens 4096`; `cache_prompt false`; `stream false`.
- Server: `--ctx-size 24576 --parallel 1 -ngl 99 --jinja -fa on --no-cache-prompt --reasoning-format deepseek --reasoning-budget 3072 --reasoning-budget-message "Time to finish thinking and answer."`.
- These are the 9e2 "Q1" settings. The 9d5 ladder used a longer think-on protocol (about 81 min single-turn per row), which does not fit the window; the choice is a deliberate deviation, recorded here.

## 4. Grading

Mirrors `cascade9e2/study.py` (`score.py`): BFCL checker `check_single` via the pinned `bfcl_items` (`TOOLCALL_CODE`). Classes: `pass`, `wrong` (parsed call rejected: a wrong answer), `miss` (no call where one was expected), `capped` (finish=length, a budget fault), `malformed` (genuine tool-protocol fault: raw markup in content, unparseable or non-object arguments, or tool_calls finish with no calls).

## 5. Primary analysis (counted, 899 paired)

- Endpoint: pass rate of A minus pass rate of B, in percentage points, over all 899 ids. Invalid replies (capped, malformed, infrastructure error) are failures (intention-to-treat). The denominator is always 899; nothing is dropped.
- Paired table `n11, n10 (A only), n01 (B only), n00`. Exact two-sided McNemar p on the discordant pairs.
- 95% CI on the difference: Wald paired-proportion interval (`d ± 1.96·sqrt((p10+p01−d²)/n)`).
- Non-inferiority margin: **−5.0 pp** (A is non-inferior if the CI lower bound ≥ −5.0 pp). Verdict vocabulary is fixed in `analysis.py`: `A-SUPERIOR-PAIRED` (lower > 0), `NON-INFERIOR` (lower ≥ −5), with `; A significantly below B` appended if upper < 0 and p < 0.05, `INFERIOR` (upper < 0, p < 0.05, lower < −5), or `INCONCLUSIVE`.
- Power note (not a claim): with about 15% discordant pairs, the half-width of the CI is about ±2.7 pp at n=899, so a 5 pp margin is resolvable for discordance up to roughly 0.3. Discordance is unknown until run.

## 6. Secondary (descriptive only, no inference)

- Per-arm tallies of all five classes, plus `wrong` split by BFCL error type.
- Speed, from the counted-workload `timings` returned by the server: median decode tok/s (`predicted_per_second`), median prefill tok/s (`prompt_per_second`), total request wall. Ratios A/B are descriptive.
- Fixed speed probe (`speed_probe.json`): a ~3k-token prompt, thinking off, `max_tokens 64`, 2 warm-ups discarded, 3 timed runs; median prefill and decode tok/s. Workload-specific, not a 64k claim.
- Peak VRAM: max of 1 s `nvidia-smi memory.used` samples while the arm's owned child is alive (includes the non-weight allocations of that server). The pre-launch GPU baseline must be under 1024 MiB or the run refuses.
- Wall per arm: server start to child stop.

## 7. Gates

- Smoke (per arm, 10 uncounted items): any `malformed` (1/10 = 10% > 5%) fails the arm: exit 4. Wrong answers do not fail smoke.
- Counted: after at least 20 processed items, a `malformed` rate above 5% stops the arm (exit 4), and the arm is reported as a protocol failure, not a model result.
- Unsupported runtime (exit 5): server exits before `/health`, health timeout 900 s, three consecutive infrastructure errors (non-200 or transport), or a non-completion reply body. Recorded with the server log tail.
- Hard stop: `NL_HARD_STOP_EPOCH` is required. No new request starts within 60 s of it (the request timeout is also capped at hard stop minus 30 s). A partial arm exits 3; rerunning the same directory with `PUPS_RESUME=1` continues from the last id (resume is by id; counts are recomputed from disk).

## 8. Scope limits (stated before running)

- Counted set is single-turn only (899). The multi-turn S5 (100 items) is NOT counted in this harness; it would need its own driver for state-dependent multi-step calls. Honest denominator: 899 single-turn.
- Greedy decoding only. Sampling is not in this run.
- No MTP, no speculative decoding, no 64k depth sweep, no BFCL leaderboard claim. Results are about this stack and this file pair.
- Comparison to the 9e2 Qwen4 UD-Q4_K_M row (780/899 on the Q1 protocol) is advisory only and is not part of the verdict.
- Offline tests (`tests/test_offline.py`, 22 cases) use a fake server and a fixture scorer. They prove plumbing, gates, exit codes, owned-child termination and the analysis arithmetic. They do not prove BFCL scores or real speed.

## 9. Provenance

Every run writes `plan.json` (resolved paths, sha256 of binaries, sizes of weights, the ids sha, flags, stack label), `launch.json` per arm (argv, pid, pgid, stop reason, exit code), `server.log`, `vram.csv`, raw per-request JSONL with `timings`, `tool_calls` and `content`, and `analysis.json`/`analysis.md` when complete.

## 10. Amendments

Revision 2, before any GPU output, supersedes conflicting details above. Keep the first draft untouched in the original package. Both arms use the same patched binary, explicit --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU, and 24576 context (9e2 had 16384; only its greedy Q1 request payload is identical). Single attempt, no automatic resume. Stop on any transport, scorer or completion integrity error and withhold a comparison; no infrastructure errors count as model failures. Match canonical request hashes. Require all ten smoke responses and at least one graded correct native call per arm. Empty non-capped replies and bare <function= markup without a call are malformed even for irrelevance. No advisory score from another experiment enters the result. Ignore the short OK probe for decode comparisons, use actual on-task token timings. Label the fixed-order and page cache limitations. Report non-inferiority against the lower bound only, not a meaningful loss of five points unless even the upper bound is below that threshold. Withhold directional claims on fewer than 20 discordant pairs. Separate numeric p and CI. No vendor score or official leaderboard claim.


Revision 3, fresh root 9e5r before any counted requests. Rebuild the vocabulary object only, adding the qwen4 pre-tokenizer from 72a780e6a, including ignore_merges. Both arms must map the identical repaired libllama, with separate CPU tokenizer checks on the 1,998 prompts and four boundaries per file. Discard earlier compatibility attempts. All gates and scoring of revision 2 remain; only a fresh paired uncounted smoke may qualify the run. No auto-resume.
