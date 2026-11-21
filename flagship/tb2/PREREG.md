# PREREG: 9b0 Terminal-Bench 2.0 anchor pass (flagship pilot, screening)

frozen 2026-11-14 before any counted take. Hashes in FROZEN.sha256; the item PLAN refuses on any mismatch.

- question: does the Q6_K anchor (Qwen3.8-27B UD-Q6_K, one RTX 5090, llama.cpp cf34d3113) run Terminal-Bench 2.0 tasks through Hermes Agent with enough success to be a usable base rate, and which tasks does it solve (ladder subset)?
- population: the TB2 tasks that build (image_status.json, BUILT) at the pinned dataset sha f2e8c75e23add71613117eecc9498f53bcd7e04e. Unbuilt tasks are EXCLUDED and listed, never scored as fails.
- order: pass 1 = every built task once, ascending agent timeout (order_pass1.tsv); passes 2 and 3 are extension legs. A task built later joins pass 1 in the same ascending order.
- regime (every take, the same): anchor UD-Q6_K, llama.cpp cf34d3113 llama-server, ctx 131072, KV q8_0 both, parallel 1, flash-attn on, jinja, metrics, no speculative drafting, temp 1.0, top-p 0.95, top-k 20, min-p 0.0, reasoning-budget 16384 with the series message, ngl 99. Harbor 0.25.0, hermes v0.22.7 via tb2_hermes_agent (the stock prompt, the version-probe fix only). Task timeouts: each task's own agent and verifier timeouts, multiplier 1.0.
- take outcome classes: PASS (verifier reward 1); FAIL (verifier ran, reward 0); TIMEOUT (agent hit its own timeout: a FAIL, labelled); HARNESS (any other exception, install or agent error, no verifier reward: never a fail, a harness note). A take with zero tool calls is flagged as a harness note first.
- screening rule (the ladder subset): a task enters the ladder if the anchor PASSES it at least once in three screening takes. Screening takes are never counted in the ladder; every later rung is measured on fresh takes.
- viability: the suite is VIABLE for the ladder if at least 20 tasks qualify; otherwise NOT VIABLE and the study falls back to a second frozen toolcall-v1 S5 slice.
- HARNESS verdict: if the harness-null rate is over 10 % of takes, the pilot reads HARNESS and nothing else is read until the fix is in.
- FP2: the subject of any low number is the file on one card under this regime, never Hermes Agent. A flat zero after real tool calls points to the harness first.
- this item reports, it does not compare. No public output without a read by mercury.

## amendments at review (mercury, 2026-11-14 ~09:15 cet, before any counted take; no model output existed for any task)

- order is scheduling only. ascending agent timeout while 600 minutes or more remain before the hard stop, otherwise the longest pending take that fits, so long tasks are not starved in short weekday blocks. takes are independent: order enters no result. `order_pass1.tsv` is informational; `tb2_next.py` decides.
- screening is adaptive. a task that has PASSED in an earlier pass is not retaken; pass N+1 of a task waits for its pass N. the rule "at least once in three screening takes" is unchanged, it only stops spending takes on tasks that already qualify.
- a HARNESS take is archived (`<task>.harness-<ts>`, still counted in the harness-null share) and the task is retried once in the same pass. after two harness attempts the task has no take for that pass. three harness-null takes in a row stop the leg.
- frozen set, replacing the first FROZEN.sha256: PREREG.md, tb2_take.py, tb2_next.py, task_table.json, harness/tb2_hermes_agent.py. the queue item, the smoke script, the build script and the summary are plumbing and stay editable for harness fixes. the llama-server command line in the item must match the regime line above; a change to it is a regime change and needs a new pre-registration.

