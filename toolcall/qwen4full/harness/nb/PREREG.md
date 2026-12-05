# PREREG: Qwen4-35B-A3B UD-Q4_K_M full pass on one RTX 5090 (item 9e0)

Written 2026-12-04 before any counted output of this item exists (no counted run has started; the only runs so far are proofs and a CPU parser/tokenizer check). Frozen with FROZEN.sha256 next to this file. Times Europe/Paris (CET).

## 1. Question (pre-registered in these words)

"Qwen4-35B-A3B UD-Q4_K_M against Qwen3.8-27B Q6_K, the file this box serves today, on the same harnesses, one RTX 5090: is the new file a step up for agent work, and does it earn the served slot?"

Subject of every number: the model file UD-Q4_K_M, on one RTX 5090, under the qwen4 engine build named below. Never Hermes Agent. A null or a loss is a valid result.

## 2. Subject, engine, file

- file 1 `~/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, 23,664,328,800 B, sha256 e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76 (weights + MTP head).
- file 2 `...-00002-of-00002.gguf`, 11,520,258,240 B, sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 (the n-gram embedding table, read from disk on demand).
- source: HF unsloth/Qwen4-35B-A3B-GGUF, repo sha 85a51187d937d87d799be9a10fa30732ee31432c (api, fetched 2026-12-04 08:08 CET). Both sha256 values equal the HF LFS oids in the same tree API response. Checked by sha256sum on capsule (proof/sha256-gguf.txt) and by stat.
- engine: `~/llama.cpp-qwen4/build/bin/llama-server`, llama.cpp master 72a780e6a, version 1.1.0-dev build 12974, carries ggml-org/llama.cpp#33626 "model: qwen4". No rebuild. llama-bench is NOT in that tree (only llama-server, llama-cli, llama-quantize are built), so the speed leg is served (see deviations).
- comparator engines: Qwen rows ran on llama.cpp b10371 (board, toolcall, gpqa, aime) and b11668 cd0a5b6a1 (agenttest). The engine build differs; every regime string says so.
- layout flags on every server (maker guide https://unsloth.ai/docs/models/qwen4, fetched 2026-12-04): `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`. `--help` of the build (fetched 2026-12-04 on capsule): `--load-mode` = mmap; `--lazy-mode on` = read the rows of tensors such as per-layer embeddings from disk on demand instead of keeping them resident (requires mmap); `-ot` = override tensor buffer type. Only file 1 goes to the card.
- file list: one entry today (q4). A second file (UD-Q6_K, 29.19 + 21.76 GB, not on disk) is a later one-line addition; all legs of this file run before any leg of the next.

## 3. Arms and comparator rows

Qwen3.8-27B Q6_K is the comparator (the file this box serves today; `~/llama-swap/config.yaml` points at `~/models/qwen38-27b/Qwen3.8-27B-Q6_K.gguf`). Qwen3.8-27B UD-IQ3_XXS and Q4_K_M-class rows are read where the item-77 table has them. Re-read from the files on capsule 2026-12-04 07:5x-08:1x CET (`proof/comparator_numbers.py`):

| harness | Qwen Q4_K_M class | Qwen Q6_K (comparator) | Qwen UD-IQ3_XXS | file |
|---|---|---|---|---|
| board q_avg (5 tasks, sample 0.5, think-off, greedy) | 93.17 | 93.66 | | `results/qwen3-8-27b-{q4-k-m,q6-k}/quality.json` |
| tg128 (llama-bench, board build) | 78.94 | 63.08 | | `.../speed.json` |
| toolcall single-turn, 899 unique ids (set-weighted 906) | none on file | 794/899 (799/906) | 810/899 | `results/toolcall-v1/<row>-st-on/items.jsonl` |
| toolcall S5 multi-turn, 100 entries | none on file | 81/100 | 80/100 | `results/toolcall-v1/<row>-s5-on/multi_turn.jsonl` |
| agenttest v2, 30 frozen tasks, -c 65536 | UD-Q4_K_M row (c1) | 30/30 (Hermes 9bda188, build cd0a5b6a1) | | `~/agenttest-v2/results/c1/qwen38-27b-{ud-q4km,q6k,ud-iq3xxs}/summary.json` |
| GPQA-diamond think-on, 16,384 cap, greedy | none | 79.29 (157/198) | 78.79 | `results/qwen3-8-27b-q6-k-thinkon-rerun/gpqa.json` |
| AIME 2026, 32,768 cap, think-on, greedy | none | 83.33 (25/30), capped 0.2333 | 86.67 | `results/qwen3-8-27b-q6-k-matharena-32k/ma_aime_2026_detail.json` |

The served-64k speed comparator (Qwen3.8-27B Q6_K, f16 KV, depths 0 and 65,536, same served harness, same engine build) is MEASURED inside this item (speed leg `cmp_q6k_f16`), because no Q6_K served 64k number exists on file. Its file is `~/models/qwen38-27b/Qwen3.8-27B-Q6_K.gguf`, 22,884,408,288 B.

## 4. Setting

- reasoning: think-on legs (tc_st, tc_s5, gpqa, aime, agent) at reasoning effort HIGH (the maker default). The template accepts low, high, xhigh and off; medium, minimal and max return HTTP 400 (probe.log 2026-12-04 07:45 CET). board5 runs think-off = effort off (the server renders `<think></think>`; a probe must show zero reasoning on a think-off reply, checked in the smoke).
- token caps: 16,384 for toolcall and gpqa, 32,768 for aime (the comparator caps). The caps are ours; the maker suggests far larger budgets. capped_rate is reported per leg.
- ctx: board 8,192; toolcall single-turn 24,576; S5 40,960; gpqa 24,576; aime 40,960; agenttest 65,536. KV: f16 when the planned ctx fits the measured f16 ceiling, else q8_0 (labelled as a deviation from the Qwen rows), else NOFIT (a result, not a retry). The fit leg measures the ceilings.
- sampling. Scored board, toolcall, gpqa and aime legs are GREEDY (temperature 0), as every Qwen comparator row. The Qwen4 card samples (thinking mode: temp 1.0, top_p 0.95, top_k 20, min_p 0.0; https://huggingface.co/Qwen/Qwen4-35B-A3B, fetched 2026-12-04) and evaluates at an unlimited budget; a gap to the card is a budget and sampling difference first. The agent leg uses the card's thinking set as explicit flags (`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`), checked against /props before the first task.
- profile preflight: before each agent row, one real request through THAT row's Hermes profile (`hermes -p <profile> chat`, effort high set in the profile); an HTTP 400 refuses the row.
- first-50 gate: more than 5 harness failures (checker errors or transport errors, in the first 50 records of tc_st or tc_s5) stops the item with exit 4 and a HARNESS-STOP file. Model-side failures (wrong answers, caps, runaway) are never counted as harness failures.
- drafting: no `--spec-type` on any scored leg. The speed leg reports MTP draft-mtp at n-max 1, 2, 3 beside the no-draft numbers, with acceptance from the server timings.
- toolcall-v1 is raw mode: prompts are rendered client-side with the Qwen4 HF chat template (`Qwen/Qwen4-35B-A3B`, tokenizer-compat/chat_template.jinja, sha256 33d8fe1c..., repo sha 849378c8...) and sent as token-id arrays (HF tokenizer encode, add_special false). The parser is the frozen `toolcall-v1-parser-2` (`qwen38_xml.py`, unchanged). See section 6 for the proofs.

## 5. Id lists and the statistic

- toolcall: the frozen manifest `~/toolcall-v1/frozen/toolcall-v1/manifest.json` (its FROZEN.sha256 checked at PLAN). single-turn: 899 unique ids (S1..S4); S5: 100 multi_turn_base entries.
- agenttest: the 30 frozen tasks of agenttest v2 (`~/agenttest-v2/code/FROZEN.sha256`, checked at PLAN).
- gpqa: dataset Idavidrein/gpqa gpqa_diamond, 198 items, shuffle seed 42-<idx>. aime: MathArena/aime_2026, 30 problems, exact-number veto.
- board: config sample 0.5, seed 42 (mmlu 7,010, hellaswag 5,021, arc 1,172, gsm8k 1,319, humaneval 164 items, from the rig's own sample knob, rig code unedited).
- statistic: exact two-sided McNemar per item (`q4_readout.py`, the same test as the item-77 readout), on paired ids only; the board has no per-item pairing (aggregate and tie band only).
- tie margins (the item-77 margins, unchanged): board q_avg +-1.2 points; toolcall single-turn +-2.5 points (unique-id basis, 899); S5 and every item-level test: a win or loss needs exact p < 0.05, else TIE; agenttest: a lead under 3 of 30 tasks is a TIE; GPQA +-3 points (198 items); AIME +-2 problems (30 items).
- smallest effect the legs can detect: S5 needs a split of at least 6 of 6 discordant pairs (p 0.031) to call a win or loss at all, 8 of 8 (p 0.008) is the usual reading; single-turn 2.5 points; board 1.2 points; agent 3 tasks; GPQA 3 points; AIME 2 problems. One run per leg: a difference inside these bands is not a finding.

## 6. Proofs (CPU, done before any card time; the parity proof is re-run after q4auto is gone, see section 9)

- GGUF template vs HF template: the embedded template (file 1) is 11,373 chars, sha256 50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78; the HF template is 11,897 bytes with CRLF (11,670 chars after CRLF to LF), sha256 33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0. The byte diff is one hunk: the HF template emits `<think>` then `</think>` in a conditional (`effort == 'off' and not reasoning` -> `</think>`); the GGUF emits `<think>` + reasoning + `</think>` unconditionally. The output strings are identical for every (effort, reasoning) case. Proof of equality: all 1,998 frozen prompts rendered with both templates: `alt_template_differs 0` (proof/render/prompt_stats.json).
- frozen prompts render: 1,998 prompts (think on and off, S1..S5 first turns), max single-turn prompt 6,002 tokens, so 6,002 + 16,384 fits ctx 24,576 (proof/render/prompt_stats.json).
- server /tokenize parity (qwen4 build, CPU server): 1,998 prompts, 0 mismatches against the HF tokenizer ids, and 4 boundary strings equal (proof/tok-parity.json). This ran at about 08:00 CET on a CPU server that was stopped at about 08:25 CET (its pid recorded, the card-free rule of section 9 came after it). It is a valid CPU result but it is re-run with the item's own preflight once q4auto is gone, before any card time.
- no tokenizer trap: the GGUF has no `tokenizer.ggml.add_space_prefix` key and `add_bos_token` false (proof/gguf-meta.json). The Nanbeige traps (BOS and space prefix) do not apply; the parity result is the proof, not the key absence.
- parser round trip: 799/799 S1..S3 ground-truth call sets rendered through the Qwen4 template's own assistant tool_calls branch, parsed by the frozen parser, lossless and BFCL-valid; negative controls pass (proof/roundtrip-q4.json). Grammar taught by the template: `<tool_call>\n<function=NAME>\n<parameter=K>\nVALUE\n</parameter>\n</function>\n</tool_call>`, the same as the Qwen3.8 grammar. Only the think wrapper differs (empty-reasoning turn renders `<think></think>`), so the round-trip harness uses the marker `<|im_start|>assistant\n<think>`; the parser file is not edited.
- reasoning_effort probe (probe.log, 2026-12-04 07:45 CET): xhigh, high, low, off and none accepted; medium, minimal rejected (400). `/props` lists `reasoning_effort_levels` low, high, xhigh.

## 7. Verdict words and rules (applied by `q4_readout.py`, never by hand)

LINE 1 (rule A, the S5 pair): Qwen4 UD-Q4_K_M vs Qwen3.8-27B Q6_K, 100 entries, exact McNemar. The sentence reads "Qwen4-35B-A3B UD-Q4_K_M claims to beat Qwen3.8-27B; on Hermes Agent tool calls on one 5090 it wins | ties | loses N vs M", then the single-turn count and the agenttest pass count in the same sentence. Win or loss needs exact p < 0.05 with a count lead; otherwise ties. If the three legs (S5, single-turn, agenttest) disagree beyond their margins (a win in one and a loss in another), the line is prefixed `MIXED:`.
- rule B (which-file): not run in this item (one file). Stated, not skipped silently.
- rule C (64k line): the Qwen4 f16 and q8_0 ceilings, served decode at 64k (section 8), the agent row results (f16 NOFIT or q8_0 row), peak MiB.

SERVED-SLOT rule (the operator's "if it is a progress jump, we wire it in"). The readout prints exactly one of three words:
- SWAP = no loss beyond the margins on tc_s5, tc_st and agent, AND at least one of: (a) a win on one of those three, or (b) all three TIE and served decode at 64k at least 1.5x the Qwen3.8-27B Q6_K served number at equal scores; AND the q8_0 ceiling is at least 131,072 with 1.5 GiB free at peak (card 32,607 MiB minus the peak of the q8_0 point at its ceiling, >= 1,536 MiB).
- KEEP = a loss beyond the margin on any of the three.
- UNDECIDED = every leg is present and the word is neither SWAP nor KEEP; the readout says which leg is inside the margin.
- incomplete, no verdict = a served-slot leg or the S5 pair is missing. The readout prints this string and no verdict word (brief rule 12).
- "at equal scores" is read as: all three legs TIE (branch b needs ties, not wins). "served decode at 64k" is Qwen4 at the KV type of its agent row (f16 when f16 runs at 65,536, else q8_0) against the Q6_K served f16 at 65,536 measured in this item (`cmp_q6k_f16`).
- The readout never swaps anything. The word is an input to the operator's decision. The served-model migration follows `served-model-and-reruns.md` and waits for a yes; capsule `~/.hermes/config.yaml` must carry `agent.reasoning_effort: high` before any swap (the template rejects medium).

## 8. Measurements that are not decisions

- served decode, depth 0 / 8k / 32k / 64k, f16 and q8_0 KV (speed leg); MTP n-max 1, 2, 3 at depth 0 and 8k, acceptance from the server timings; VRAM peak per server pid; RSS and page-cache growth per fit point and per speed server.
- fit: context ceiling f16 and q8_0 by ladder 8,192..262,144 with ~6k prefill and a point counted only if the reply came back (the native window is 1,048,576; the ladder stops at the first fail or at 262,144).
- GPQA and AIME are second-tier reports, never folded into q_avg.

## 9. Not measured, and the card rule

- not measured: the card's own harnesses (Terminal-Bench, DeepSWE, SWE-Bench Pro, Toolathlon, Tau3), more than one run per leg, the UD-Q6_K file, vision input, q8_0-KV accuracy beyond the rows that run at q8_0.
- Card rule. Until the tmux session q4auto is gone (the release-day voxel run, ~09:15 CET) no llama-server of any kind runs on capsule and the real GGUF is not loaded. The /tokenize parity re-run and the smoke wait for that.

## 10. Deviations and named confounds (said in every readout that depends on them)

1. llama-bench is not built in the qwen4 tree; the speed leg is served (llama-server + timings), not llama-bench. The item-77 speed numbers (llama-bench tg128) are not comparable to the served numbers here; the readout quotes served numbers for both files it compares, the Qwen Q6_K served number is measured in this item.
2. Hermes build: the agenttest comparator rows ran on Hermes 9bda188 (v0.22.2+2756, agenttest row-meta). The installed build on capsule is caafe5389ae5 (v0.22.5+17312, 2026.9.24). This item runs the installed build (HERMES_PIN=caafe53) rather than installing the old one; a lead or loss on the agent leg is read with this confound named. A re-run at 9bda188 is a separate decision for the operator.
3. engine build differs from every Qwen row (72a780e6a vs b10371 / cd0a5b6a1).
4. layout flags are on every server here and absent from the Qwen rows (the Qwen3.8 GGUFs are single-file and do not carry the n-gram table).
5. KV and ctx follow the fit leg; a q8_0 KV row is a labelled deviation from the f16 Qwen rows.
6. the GGUF's embedded template differs from the HF template in one refactored hunk; the render is equal on all 1,998 frozen prompts, so the prompts are the HF template's.
7. the card's own sampling and unlimited budgets are not used (section 4); our gpqa and aime are capped.


## amendment A1, 2026-12-04 08:41 CET (time of writing; the 08:31 smoke and 08:34-08:35 diagnostics are the trigger) (before any counted output)

Trigger: the smoke run of 08:31 CET (folder ~/benchmark-rig/results/qwen4-35b-a3b-ud-q4-k-m-smoke and ~/voxel-stage/q4full/smoke/; smoke only, nothing counted) and the diagnostics of 08:34 and 08:35 CET (~/voxel-stage/q4full/diag and diag2). Findings:

1. think-off board request. the rig client (lib/evals/base.py) sends chat_template_kwargs.reasoning_effort "none". this template raises "Unexpected reasoning effort none" (HTTP 500). change: the think-off board arm maps "none" to "off" in the request payload (q4_cell.py, counted per cell in think_off_mapping.json). enable_thinking false is sent as before.
2. agent smoke subset. run_agent writes summary.json only for the full 30-task set. change: smoke only (SMOKE=1) accepts a subset marker (smoke-subset.json). the full row is unchanged.
3. tool-call shape. WITHDRAWN BY A2 (2026-12-04 09:02 CET): this claim was wrong, see A2 for the probe evidence; the text is kept for the record. on the frozen toolcall prompts the file leaves the think block open and writes <function=...> groups without the <tool_call> wrapper (greedy and card sampling, diag 08:34 CET). the server's own render of the frozen item is byte-equal to the frozen prompt (/apply-template, diag2 08:35 CET, 1179 chars), so the prompts are right and the shape is the file's output. the server's chat endpoint parses the same calls. change: the driver scores with toolcall-v1-parser-2-q4 = the frozen parser-2 behind one normalisation step (tc/q4/qwen4_xml.py: insert '</think>' before the first tool marker when it is missing; wrap each bare function block in its own tool_call). the frozen parser file is not edited.
   evidence (tc/q4/proof_q4_parser.py, output proof/proof-q4-parser.json): round trip 799/799 wrapped and 799/799 bare; negative controls pass (one frozen control, missing wrapper, now accepts by design; five new bare-shape controls); the stored single-turn Qwen3.8-27B Q6_K and UD-IQ3_XXS st-on outputs parse identically under both parsers (899/899 each, 0 changed), so the comparator rows are unchanged. not proven: multi-turn (s5) identity, because the stored multi_turn.jsonl does not hold per-turn generated text (UNVERIFIED).
4. served template. the GGUF embedded template is kept for the server (apply-template byte-equal to the frozen prompts, see 3).

the amendment does not change the id list, the template, the verdict rules, the margins or the regime, except the think-off mapping in 1. the PREREG sha is recorded in FROZEN.sha256 after this amendment.


## amendment A2, 2026-12-04 09:02 CET (before any counted output; rev 2 of the item)

### withdrawal of A1 item 3
A1 item 3 is WITHDRAWN BY A2. the claim that the file leaves the think block open and writes bare <function=...> groups was wrong. it was a rendering artefact of our raw-mode harness, not the model's output.
evidence: review probe at 08:51 CET on capsule, ~/qwen4-day0/special-probe/ (special-probe.sh, special_req.py, probe.log). same frozen prompt live_parallel_0-0-0, greedy, return_tokens true, 224 generated ids. decoded with the HF tokenizer (skip_special_tokens False) the ids contain </think>, <tool_call>, </tool_call> and end with <|im_end|>. the model closes think and wraps every call as the template teaches. llama-server's default /completion text drops those tokens because they are control tokens in this GGUF (ids 248069, 248058, 248059). with the server flag --special the text contains them, and equals the HF decode of the ids on that item.
the same drop explains the earlier run-1 result: the tc_st items came back malformed_structure because the parser saw no </think> and no wrapper. that was this artefact. nothing in any note or regime string may say the model leaves think open or writes bare function groups.
A1 items 1, 2 and 4 stand.

### what replaces it (change 1)
a. every toolcall server (tc_st, tc_s5) starts with --special. the driver strips exactly one trailing end token (<|im_end|>, or <|endoftext|> if that ended the reply) before parsing and records it per item and per step as eos_stripped. nothing else is altered. no other server gets --special (board, gpqa, aime and the agent rows use the chat endpoint and score content only, untouched).
b. scoring uses the FROZEN parser-2 (qwen38_xml.parse_reply) directly, PARSER label toolcall-v1-parser-2. tc/q4/qwen4_xml.py is superseded, out of the scoring path and out of FROZEN; the file is kept for the record.
c. proof on the card (in the tc_st leg, before the driver, and in the smoke): tc/q4/special_parity.py sends 20 frozen think-on items (5 each from S1 to S4) with return_tokens true, asserts the server text equals the HF decode of the returned ids (skip_special_tokens False), and counts frozen-parser acceptance on the well-formed items (text has </think>, ends with an end token, stop eos). output proof/special-parity.json. decision rule: byte-equality on every item keeps server-text scoring. any mismatch stops the leg with HARNESS-STOP before any count; the fallback (score the HF decode of the returned ids, same frozen parser) must be proven before use, and this amendment would then be revised.
d. S5 history: the driver builds each next prompt from structured history (parsed reasoning, parsed calls, tool results) rendered by the HF template (qwen38_xml.render_prompt), not from raw generated text. so no raw special token is re-fed. proof: tc/q4/s5_history_parity.py on the step prompts dumped in the smoke (--dump-prompts): re-render of the saved messages equals the sent prompt bytes, ids equal a fresh encode, and the sha equals the prompt_sha256 recorded in the scored run. output proof/s5-history-parity.json. if that cannot be proven, the item stops.

### change 2: cmp_agent (fresh comparator agent row)
- leg cmp_agent runs right after q4_agent. Qwen3.8-27B Q6_K (~/models/qwen38-27b/Qwen3.8-27B-Q6_K.gguf), the same 30 frozen agenttest tasks in the same order, the SAME installed Hermes build as the Qwen4 row (caafe5389a, see the item header), -c 65536, the engine build of the c1 row (~/llama.cpp-bolt/build/bin/llama-server, version 0.6.0-dev build 11668, commit cd0a5b6a1), sampling flags of the c1 row (temp 1.0, top_p 0.95, top_k 20, min_p 0.0; row-meta.json of ~/agenttest-v2/results/c1/qwen38-27b-q6k), no layout flags (single-file GGUF). results: ~/agenttest-v2/results/q4full/qwen38-27b-q6k-fresh (smoke: -smoke folder). the effort setting is decided by the same effort probe as the Qwen4 row (the c1 row ran effort unset).
- readout: the agent pair for LINE 1 and the SERVED-SLOT rule is Qwen4 (f16 row) against this fresh row, paired exact McNemar on the 30 tasks. the c1 row (30/30 on Hermes 9bda188) is printed beside it as context and is in no verdict. if cmp_agent is missing or incomplete, the agent clause is UNDECIDED (the served-slot word is UNDECIDED unless a loss gives KEEP), and never a comparison against the c1 row.

### change 3: the speed clause compares like with like
- q4_speed adds, for BOTH files, the as-served configuration: --spec-type draft-mtp --spec-draft-n-max 2, f16 KV, at depth 0 and at 65536 (config names served_q4_mtp2_f16 and served_q6_mtp2_f16). the Q6_K flags are those Donald serves (~/llama-swap/config.yaml). draft acceptance is recorded per record.
- the SERVED-SLOT speed clause reads the as-served pair at 64k (Qwen4 at least 1.5x Qwen3.8 Q6_K). the no-draft pair at 64k is printed beside it and is not the clause.
- the comparator configs in q4_speed (no-draft cmp_q6k_f16 and the served pair) no longer carry the layout flags (single-file GGUF). the no-draft Qwen4 rows keep them. no counted speed output existed before this change.
- note: Donald serves the Q6_K with q8_0 KV (~/llama-swap/config.yaml); the as-served pair here uses f16 KV, per this amendment. the q8_0 KV speed rows are kept in the no-draft family.

### rename, estimates, windows
- the item is renamed 9d2z-qwen4-35b-fullpass.sh (queue order: 9d2z runs before 9d3-inkling2mini-board.sh). result and manifest paths keep their names (slugs qwen4-35b-a3b-ud-q4km-f16 and -q8kv; results ~/benchmark-rig/results/qwen4-35b-a3b-ud-q4-k-m; manifest ~/q4full-smoke-status.json for smoke).
- EST values are no longer hardcoded: nb/est_rev2.py derives them from files (tok/s from the smoke speed file, prefill from the smoke server timings, token volumes and wall times from the comparator results). the basis per leg is in nb/est-rev2.json. the item reads nb/est-rev2.env. PROVISIONAL where the basis says so.
- resume granularity: fit per KV point (fit-f16.json, fit-q8_0.json); speed per configuration (speed.json configs done flag); tc_st per item and tc_s5 per entry (driver load_done); agent per task (run_agent.py skips existing task results) and cmp_agent the same; board5, gpqa and aime per benchmark item through the rig progress files (comparator folders carry them; UNVERIFIED for the Qwen4 cells until a run shows it).
- no leg needs more than 170 min without a resume point (longest: q4_gpqa, see est-rev2.json).
- the item never refuses on idleq. the line "if tmux has-session -t q4auto" stays as it was.

### readout line-1 and smoke
- the readout prints the three served-slot words on fake data (fake2 trees, make_fake_rev2.py): swap -> SWAP; keep -> KEEP; cmp_agent missing (undecided) -> UNDECIDED; missing tc leg -> incomplete, no verdict; branch2 (64k branch, all tied) -> SWAP; ceilfail -> UNDECIDED.
- the rev-2 smoke runs under -smoke slugs, never counted. the rev-1 smoke folders are renamed -run2, not deleted.

the amendment does not change the id list, the template, the verdict rules or the margins. PREREG sha is in FROZEN.sha256 after this amendment.


## amendment A2 addendum (rev 2, pass 2), 2026-12-04 CET (written before any counted output; pass 1 scored nothing)
1. parity gate rule. pass 1 of the rev-2 smoke gave special-parity 20/20 byte-equal (0 mismatches) and 16/20 parser-accepted. the 4 misses were parser bucket no_call: three S4 irrelevance items (irrelevance_0, irrelevance_103, irrelevance_110) and multiple_10 (S3). no_call is the correct structured shape for an irrelevance item, so the acceptance rule is now: the frozen parser returns bucket ok or no_call; any malformed bucket fails. all buckets are printed in special-parity.json. (the gate, not the parser, was wrong; the parser is unchanged.)
2. speed depth filler. the rev-1 filler (2000 repetitions of a 20-token sentence) gave 38,001 tokens; the harness sliced ids[:depth] with no length check, so every depth above ~38k was silently truncated. pass 1 showed prompt_n 38001 at depth 65536 on both files, and the served Q6_K point returned one token then EOS (empty reply, a failed measurement). the filler is now 4000 repetitions (~76k tokens) with a guard: a filler shorter than the depth writes an error record. the rev-1 and pass-1 points at 65536 (and the 32768 points) are not valid and are not reported.
3. q4_speed.py and tc/q4/special_parity.py are re-frozen with these two changes. the frozen set changed ONLY by these two files and by PREREG.md (sha256 in FROZEN.sha256). the rev-2 smoke pass-1 artefacts are renamed (speed.pass1-filler38k.json, *-pass1 folders, q4full-smoke-status.pass1.json) and tombstones are moved to nb/tomb-pass1, not deleted.
