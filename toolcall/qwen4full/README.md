# toolcall/qwen4full: Qwen4-35B-A3B UD-Q4_K_M full pass

Full pass of `Qwen4-35B-A3B` UD-Q4_K_M against Qwen3.8-27B Q6_K (the file served today) on one RTX 5090. The result is KEEP: on the S5 multi-turn toolcall set the Qwen4 file loses 65 vs 81 of 100 (exact McNemar p = 0.0015), so it does not earn the served slot. Everything else is a tie or a loss inside its margin.

Read `reports/qwen4-35b-a3b-fullpass.md` for the TL;DR, the per-leg table, the caveats and the source paths.

## Layout

- `queue/9d2z-qwen4-35b-fullpass.sh`: the as-run queue item with only its initial internal scheduling comments rewritten for publication. The capsule original has md5 `073a45971fefd46ee4ceaa973802b79a`; the public copy has md5 `e2451abe273c48f9169ba146044a7323`. Their executable bodies are byte-identical.
- `harness/nb/`: the frozen run code and its pre-registration. `PREREG.md` (sha256 `6555ad43...`, rev 2 after amendments A1 and A2), `FROZEN.sha256` (the freeze record as written on capsule), `q4_fit.py`, `q4_speed.py`, `q4_cell.py`, `q4_plan.py`, `q4_readout.py`, `rows-q4.json`, `rows-cmp.json`, `est_rev2.py` with `est-rev2.json` and `est-rev2.env`, `make_frozen.sh`.
- `harness/tc/`: the toolcall driver and proofs. `driver.py`, `qwen38_xml.py` (frozen parser-2, unchanged), `bfcl_items.py`, `roundtrip_test.py`, `q4/roundtrip_q4.py`, `q4/special_parity.py`, `q4/s5_history_parity.py`.
- `harness/at/`: the agenttest v2 code the agent legs ran (`run_agent.py`, `row_info.py`, `aggregate.py`, `parse_server_log.py`, `common.py`, `tasks/`, `tasks.json`, `rows.json`, and the agenttest freeze record `FROZEN.sha256`). The agenttest README, PREREG and the CPU and mock helpers are not staged; the agent legs do not use them.
- `harness/proof/`: `gguf-meta.json`, `sha256-gguf.txt` (GGUF metadata and the sha256 of both shards).
- `run/`: small summary files only, no raw per-item stores.
  - `summary.json`: the headline numbers, every leg, source paths relative to capsule home.
  - `fit.json`, `speed.json`, `readout.json`, `readout.md`, `board5-qwen4-quality.json`, `board5-q6k-quality.json`.
  - `paired/`: per-item outcome tables (`tc-single-turn-paired.csv` 899 rows, `tc-s5-paired.csv` 100, `agent-paired.csv` 30, `gpqa-paired.csv` 198, `aime-paired.csv` 30). The exact tests are recomputed from these.
  - `proof/`: `special-parity.json` (20 of 20 byte-equal), `s5-history-parity.json` (32 of 32), `tok-parity.json` (1,998 prompts, 0 mismatches), `gguf-meta.json`.

## Not staged, on purpose

- Tokenizer files (`tok/`: tokenizer.json, tokenizer_config.json, chat_template.jinja, vocab.json, merges.txt, config.json, generation_config.json), the rendered prompt store (`proof/render/`, three files) and the embedded GGUF chat template (`proof/gguf-embedded-template.jinja`). Their hashes stay in `harness/nb/FROZEN.sha256`, so the freeze record is complete even though the files are not here.
- The superseded A1 normaliser (`tc/q4/qwen4_xml.py`, out of FROZEN since A2) and its round-trip proof.
- Diagnostics (`diag*.sh`, `diag*.py`), the smoke folders, tombstones, scratch, `__pycache__`, the model shards, and the raw logs.
- The toolcall manifest `toolcall-v1/frozen/toolcall-v1/manifest.json` is tracked in this repo at `toolcall/toolcall-v1/manifest.json`. It has the same hash as the FROZEN entry.

## Verification

- Queue md5 `073a45971fefd46ee4ceaa973802b79a` identifies the capsule original. Public-copy md5 is `e2451abe273c48f9169ba146044a7323`; `bash -n` passes and a byte comparison confirms that only the initial comment block differs. The frozen run code and result files are unchanged.
- `cd harness/nb && sha256sum -c FROZEN.sha256`: 21 OK, 0 hash mismatches. The 12 entries not staged (listed above, plus the toolcall manifest, which sits at `toolcall/toolcall-v1/manifest.json` and matches its entry) report as unreadable by design.
- `cd harness/at && sha256sum -c FROZEN.sha256`: 9 OK, 0 failures.
- The result tables are recomputed from the per-item and per-entry result files, not from the status note. Every number matches `readout.json`.

- `cardfit.py` and `render_slot_card.py`: the deterministic post-media renderer. Run `python render_slot_card.py` from this directory to write `slot-card.png`; the shipped copy is `reports/qwen4-35b-a3b-fullpass-card.png`, md5 `73262216cc71049cd3653c89c84e32ad`. It recomputes both S5 totals from `run/paired/tc-s5-paired.csv`.

## Publication scope

This is a full-pass investigation report, not a canonical board treatment. It deliberately does not add rows to the quality, llama-bench speed, depth or card-fit tables. Its speed records use served `/completion` timings rather than llama-bench, and its split-file GGUF keeps the n-gram table outside VRAM, so the usual whole-file card-fit rule would be false. The five-task diagnostic stays in this report with its comparator and limitations.

## Known limits (full list in the report)

One run per leg on one card. Quant (4-bit dynamic against Q6_K) and engine build (72a780e6a against b10371 and bolt cd0a5b6a1 on the comparator side) are confounds. The as-served 64k speed rests on a repetitive reply. GPQA and AIME are capped and the caps are ours.
