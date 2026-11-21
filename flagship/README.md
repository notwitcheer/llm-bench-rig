# flagship 1: the quant tax on agent work

Question: does a local Qwen3.8-27B keep its Terminal-Bench 2.0 pass rate, run by Hermes Agent on one RTX 5090, as the GGUF gets smaller from 22.0 GB to 6.7 GB?

Six rungs from one quantiser on one engine (`unsloth/Qwen3.8-27B-GGUF`, mainline llama.cpp): UD-Q6_K (anchor), UD-Q4_K_M, UD-Q3_K_XL, UD-IQ3_XXS, UD-IQ2_S, UD-IQ1_M. The subject of every number is the file on one card under the stated regime.

This folder is published before any counted ladder take, so the rules can be checked against the result when it comes. No results are in here yet.

## two stages

1. `tb2/`: the screening pilot (item 9b0), frozen 2026-11-14 before its first take. The Q6_K anchor takes every Terminal-Bench 2.0 task up to three times; a task enters the ladder if the anchor passes it at least once. Screening takes are never counted in the ladder. `PREREG.md` holds the rules and the amendments made at review (before any model output), `FROZEN.sha256` the hashes the item checks before every leg.
2. `tb2-ladder/`: the ladder (item 9b1). Every rung, the anchor included, runs fresh takes over the screening subset in a balanced block design, scored as paired takes against the anchor (exact McNemar, Holm across the five rungs, verdict words HOLDS / FALLS BEHIND / INCONCLUSIVE). `PREREG.tmpl.md` is the pre-registration as written on 2026-11-19; `ladder-gate.sh` fills its four placeholders (subset size, planned takes, status-file time, freeze time) when screening ends, writes `PREREG.md` and `FROZEN.sha256`, and only then queues the ladder. The filled `PREREG.md`, `FROZEN.sha256` and `plan.json` were added on 2026-11-21 at 13:38 Paris time, after screening ended and before the first counted ladder take.

## files

- `tb2/`: `9b0-tb2-anchor-pass.sh` (queued item), `tb2_take.py` (take classifier), `tb2_next.py` (adaptive scheduler), `task_table.json` / `task_list.tsv` / `order_pass1.tsv` (task set at the pinned dataset sha), `harness/tb2_hermes_agent.py` (the Harbor Hermes adapter with the version-probe fix), smoke + summary scripts.
- `tb2-ladder/`: `9b1-tb2-ladder.sh` (queued item), `ladder_next.py` (chunked rung rotation), `ladder_take.py` (classifier), `ladder_analyse.py` (McNemar + Holm + Newcombe bound), `make_plan.py`, `ladder-gate.sh`, `bake/` (task images with Hermes Agent v0.22.7 pre-installed, same installer flags as the pilot's take-time install), `harness/` (ladder adapter, task copier, CPU proof mock), `proof.sh`, `chain.sh`.

Dataset: `harborframework/terminal-bench-2.0` at sha f2e8c75e23add71613117eecc9498f53bcd7e04e (Apache-2.0), run through Harbor 0.25.0.
