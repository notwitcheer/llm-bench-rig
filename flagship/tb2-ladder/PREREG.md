# PREREG: the quant tax on agent work, a six-rung ladder over the Terminal-Bench 2.0 anchor-solvable subset (item 9b1)

frozen 2026-11-21 13:34 CET, before any counted ladder take. hashes in FROZEN.sha256; the item's PLAN phase refuses on any mismatch. the screening numbers below come from the pilot's final status file (9b0-status.json, written 2026-11-21T11:04:06Z) and from the Harbor result.json phase timings of the pilot takes.

## 1. question

does a local Qwen3.8-27B keep its Terminal-Bench 2.0 pass rate, under Hermes Agent, as the GGUF gets smaller from 22.0 GB to 6.7 GB? the subject of every number is the file on one RTX 5090 under the regime below.

## 2. population

- the tasks the anchor passed at least once in three screening takes (pilot 9b0, rule frozen 2026-11-14), minus the exclusion below: 52 tasks, listed in plan.json.
- excluded before any ladder take: mteb-retrieve. its verifier installs mteb at verify time; its one valid screening take used 29.8 of its 30-minute verifier cap and its other take hit the cap. on the ladder it would yield mostly harness-null takes on one task. the reason is known from the harness before any ladder outcome.
- tasks without a valid screening take, outside the population by construction and listed with their cause: pytorch-model-recovery and torch-tensor-parallelism (verifier timeout while installing torch at verify time), qemu-startup and qemu-alpine-ssh (the image's bullseye-security apt sources return 404 on deb.debian.org; the packages moved to archive.debian.org), caffe-cifar-10 (the agent session ended with a gateway disconnect on both harness takes; not diagnosed).
- the screening summary reads HARNESS under its own 10% line (harness-null share over all screening takes). nearly all of those takes sit on the five tasks above; on the qualifying tasks the share was 1 of 55 takes at the 2026-11-19 read. the ladder measures and gates on its own harness-null share (section 6).

## 3. rungs

one quantiser, one engine: `unsloth/Qwen3.8-27B-GGUF` on mainline llama.cpp. byte counts from the Hugging Face listing (read 2026-11-14), checked against every file before each leg:

- UD-Q6_K, 21,980,441,504 bytes (anchor)
- UD-Q4_K_M, 16,564,259,744
- UD-Q3_K_XL, 13,146,393,504
- UD-IQ3_XXS, 10,934,860,704
- UD-IQ2_S, 8,422,719,488
- UD-IQ1_M, 6,729,166,848

## 4. regime (every rung, every take)

llama.cpp llama-server at cf34d3113, ctx 131072, KV cache q8_0 (K and V), parallel 1, flash-attn on, jinja, metrics, no speculative decoding, temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, reasoning budget 16384 with a fixed budget message, all layers on the GPU. Harbor 0.25.0, Hermes Agent v0.22.7 (commit b200f5bc60) through the stock Harbor hermes adapter with a version-probe fix, each task's own agent and verifier timeouts (multiplier 1.0), the pilot's network allowlists.

one difference from the pilot, stated in full: Hermes Agent is pre-installed in each task image. each image is the task's own pinned image plus the agent's system packages (curl, git, ripgrep, xz; only when missing) plus Hermes Agent v0.22.7, installed with the same installer flags and HERMES_HOME as the pilot's take-time install, from the v0.22.7 installer. the installed commit equals the pilot's. Harbor's agent timeout wraps agent execution, not agent setup, so the change removes about 6 minutes of idle time per take and changes no outcome rule. a take that finds no pre-installed agent of that version installs it at take time and is a harness note.

## 5. design

- passes: max(3, ceil(85 / 52)) = 3. 936 planned takes.
- unit of analysis: the pair (task, pass), the anchor's take against the rung's take on the same task in the same pass.
- order: in each pass the tasks are shuffled with a fixed seed (1119 x 1000 + pass) and cut into chunks of 7. inside a chunk every rung runs the chunk's tasks; the rung order rotates by one position per chunk. a study cut short is balanced to within one chunk, and the model loads six times per chunk. order is scheduling only; takes are independent.
- every rung, the anchor included, is measured on fresh takes. screening takes are never counted.
- one uncounted smoke take on the smallest rung precedes the first counted take.

## 6. take outcomes

- PASS: verifier reward 1. FAIL: verifier ran, reward 0.
- a take that reaches the agent timeout is scored by its verifier reward and labelled TIMEOUT-PASS or TIMEOUT-FAIL. this is how Harbor 0.25.0 itself scores such a trial (a reward after an agent timeout is valid). the pilot counted a timeout as a fail; the screening subset is not re-read under this rule.
- HARNESS-NULL: any other exception (container, install, network, proxy, verifier timeout), no reward, or the take-time install fallback. excluded and counted, never a fail. retried once in the same pass; a pair still missing a scored side is dropped and counted.
- tool calls are counted from Harbor's trajectory file. a scored take with zero tool calls is a harness note first.
- three harness-null takes in a row stop the leg. a harness-null share over 10% of takes, overall, on the anchor, or on a rung, reads HARNESS for that scope and nothing in it is read until the fix is in.

## 7. test and verdict words

- primary, per rung against the anchor: exact two-sided McNemar test on the discordant pairs, Holm-corrected across the five rungs.
- drop = anchor pass rate minus rung pass rate on the rung's pairs. its one-sided 95% upper bound uses Newcombe's hybrid score interval for paired proportions.
- power at 52 tasks x 3 passes (Connor approximation, 80% power, two-sided alpha 0.05): about 11.5 points at 25% discordance, about 9 points at 15%.
- HOLDS: the upper bound of the drop is under 10 points. FALLS BEHIND: Holm-adjusted p under 0.05 and a drop of 10 points or more. INCONCLUSIVE: otherwise.
- secondary, reported, not tested: pass rate per rung with a Wilson interval, timeouts per rung, agent minutes per rung, output tokens per rung.
- the anchor's screening pass rate is never compared with a ladder number (it was used to select the tasks).

## 8. outputs

per-rung verdicts, the curve, the harness-null ledger, the excluded tasks with causes, and the take-level data. partial reads while the ladder runs are internal and carry no verdict.
