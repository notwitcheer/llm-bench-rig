#!/bin/bash
# 9d5-rung-body.sh: per-rung runner derived from 9d2z rev 2 (amendment A2). Public copy differs from the as-run script only in these header comments.
#   rev 2 (A2): tc servers run with --special (the model closes think and wraps calls; the default text drops control tokens), scoring on the frozen
#   parser-2, cmp_agent = Qwen3.8-27B Q6_K fresh agent row on the same Hermes build, speed adds the as-served pair (MTP n-max 2, f16 KV, 0 and 64k).
# SERVES: day-0 verdict + served-model decision
#
# WHAT: Qwen4-35B-A3B UD-Q4_K_M (unsloth, file 1 of 2, weights + MTP head) on ONE RTX 5090 under the qwen4 engine build
#   (~/llama.cpp-qwen4, llama.cpp master 72a780e6a, version 1.1.0-dev build 12974, carries ggml-org/llama.cpp#33626 "model: qwen4").
#   The subject of every number is that model file on that card under that engine build. Never Hermes Agent.
# QUESTION (pre-registered in these words): "Qwen4-35B-A3B UD-Q4_K_M against Qwen3.8-27B Q6_K, the file this box serves today, on the same
#   harnesses, one RTX 5090: is the new file a step up for agent work, and does it earn the served slot?"
# COMPARATOR: the Qwen3.8-27B Q6_K row set of item 77 (paths in PREREG.md); the engine build differs and every regime string says so.
# FILE LIST (one entry today; the UD-Q6_K file is a later one-line addition, all legs of a file before any leg of the next):
#   q4 = ~/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (23,664,328,800 B) + ...-00002-of-00002.gguf (11,520,258,240 B)
#   sha256 and HF LFS oids (repo unsloth/Qwen4-35B-A3B-GGUF, api sha 85a51187d937d87d799be9a10fa30732ee31432c, fetched 2026-12-04 08:08 CET) are in PREREG.md.
#   Layout flags on every server (maker guide https://unsloth.ai/docs/models/qwen4, fetched 2026-12-04):
#   --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU  (the n-gram table stays on disk; only file 1 goes to the card).
#
# TRIALS AND SMALLEST DETECTABLE EFFECT (per arm, one run each):
#   toolcall single-turn: 899 unique frozen ids (906 set-weighted); tie band +-2.5 pts.
#   toolcall S5 multi-turn: 100 entries, paired McNemar exact p<0.05 needs a lopsided split of 6 of 6 discordant pairs at the least (about 8 of 10 at the least for an n=10 split).
#   agenttest: 30 frozen tasks; a lead under 3 tasks is a tie.
#   board5: config sample 0.5 (mmlu 7,010, hellaswag 5,021, arc 1,172, gsm8k 1,319, humaneval 164); tie band +-1.2 q_avg points.
#   GPQA-diamond think-on: 198 items; tie band +-3 pts. AIME 2026: 30 items; tie band +-2 problems.
#
# REASONING REGIME (the trap of this model): think-on legs (tc_st, tc_s5, gpqa, aime, agent) run at reasoning effort HIGH (the maker default);
#   the chat template takes low / high / xhigh / off and rejects medium, minimal and max with HTTP 400 (probe.log 07:45 CET). board5 runs think-off
#   = effort off (enable_thinking false on the server, rendered as <think></think>). Every Hermes profile this item writes sets agent.reasoning_effort: "high".
#   Token caps: 16,384 for tc and gpqa, 32,768 for aime, the same caps as the comparator rows; the caps are ours, not the maker's.
# SAMPLING: scored board, toolcall, gpqa, aime legs are GREEDY (temperature 0) like every comparator row. The agent leg uses the card's thinking set as
#   explicit flags: --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0, verified against /props before the first task.
# DRAFTING: no --spec-type on any scored leg. Only the speed leg uses MTP drafting (n-max 1, 2, 3), reported beside the no-draft numbers.
#
# LEGS (in order; every leg resumable on exact-path artifacts; exit 3 while legs remain; a leg is not started with fewer minutes than MIN_MIN):
#   q4_fit     context ceiling, f16 and q8_0 KV, ladder 8192..262144 (nb_fit = q4_fit.py), per-pid VRAM peak, RSS and page cache per point
#   q4_speed   SERVED decode through llama-server (q4_speed.py): f16 and q8_0 KV at depth 0/8k/32k/64k; MTP n-max 1/2/3 at depth 0/8k;
#              comparator Qwen3.8-27B Q6_K served f16 at depth 0/64k (same harness). llama-bench is NOT built in the qwen4 tree and this item may not rebuild.
#   q4_tc_s5   toolcall-v1 S5 multi_turn_base, 100 entries, think-on high, planned ctx 40,960
#   q4_tc_st   toolcall-v1 single-turn S1..S4, 899 requests, think-on high, planned ctx 24,576
#   q4_agent   agenttest v2, the 30 frozen tasks, real Hermes (installed build, see HERMES_PIN), -c 65536; f16 row first, q8_0 row only where f16 is NOFIT
#   q4_board5  mmlu/arc/hellaswag/humaneval/gsm8k, sample 0.5, think-off (effort off), greedy, ctx 8192 (q4_cell.py)
#   q4_gpqa    GPQA-diamond think-on, 16,384 cap, greedy, second tier, never folded into q_avg
#   q4_aime    MathArena AIME 2026, 32,768 cap, think-on, greedy, exact-number veto
#   Card minutes: see PREREG.md (estimates from the smoke; the smoke rows are not counted).
#
# SERVED-SLOT RULE and LINE 1 RULE: see PREREG.md. The readout (q4_readout.py) prints SWAP, KEEP or UNDECIDED and never swaps anything.
#
# test knobs (all empty in production): NB_ONLY_LEGS, NB_FIT_F16_POINTS / NB_FIT_Q8_POINTS, NB_FIT_REFINE, NB_MIN_OVERRIDE, NB_MANIFEST, NB_RUNLOG,
#   SMOKE_IDS (driver --ids file for the tc legs), SMOKE_AGENT_TASKS, NL_HARD_STOP_EPOCH (night-lib).
set -uo pipefail
NL_TAG=9d5-${RUNG_SLUG:-rung}
Q=/home/witcheer/voxel-stage/q4ladder
MANIFEST=/home/witcheer/q4ladder-${RUNG_SLUG:?}-status.json
[ "${DRYRUN:-0}" = "1" ] && MANIFEST=/tmp/q4ladder-dryrun-${RUNG_SLUG}.json   # a DRYRUN never touches the real manifest
[ -n "${NB_MANIFEST:-}" ] && MANIFEST=$NB_MANIFEST
export MANIFEST
. /home/witcheer/night-lib.sh
RUNLOG=${NB_RUNLOG:-/home/witcheer/q4ladder-${RUNG_SLUG}-run.log}
RIG=/home/witcheer/benchmark-rig; PY=$RIG/.venv/bin/python
T=/home/witcheer/toolcall-v1; TPY=$T/.venv/bin/python
TC=$Q/tc; TOK=$Q/tok; PROMPTS=$Q/proof/render/prompts_toolcall-v1.jsonl.gz; TMAN=$T/frozen/toolcall-v1/manifest.json
NBD=$Q/nb; OUTR=$Q/readout; AT=$Q/at
AT_RES=/home/witcheer/agenttest-v2/results/q4ladder-${RUNG_SLUG}; AT_WORK=/home/witcheer/agenttest-v2/work/q4ladder-${RUNG_SLUG}
MD=${RUNG_DIR:?}
F1=${RUNG_F1:?}; F2=${RUNG_F2:?}; F2P=${RUNG_F2_PATH:?}
B1=${RUNG_B1:?}; B2=${RUNG_B2:?}
QW_Q6=/home/witcheer/models/qwen38-27b/Qwen3.8-27B-Q6_K.gguf; QW_Q6_BYTES=22884408288
MAIN=/home/witcheer/llama.cpp-qwen4/build/bin/llama-server; MAIN_PIN=72a780e6a
HERMES=/home/witcheer/.local/bin/hermes; HERMES_PIN=${Q4_HERMES_PIN:-caafe53}
S=${RUNG_SLUG:?}
ROWF=${RUNG_ROWS:?}
# SMOKE=1: the same code path on the same files, but every output goes under a -smoke slug and is never counted (see PREREG.md)
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then S=$S-smoke; MANIFEST=/home/witcheer/q4full-smoke-status.json; [ "${DRYRUN:-0}" = 1 ] && MANIFEST=/tmp/q4full-smoke-dryrun.json
  RUNLOG=/home/witcheer/q4full-smoke-run.log; AT_RES=/home/witcheer/agenttest-v2/results/q4full-smoke; AT_WORK=/home/witcheer/agenttest-v2/work/q4full-smoke; OUTR=$Q/readout-smoke; export MANIFEST
  mkdir -p "$RIG/results/$S" "$AT_RES" "$AT_WORK"; fi
LAYOUT=(--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU)
OVR=("${LAYOUT[@]}" --fit off)
CTX_AGENT=65536; PORT_TC=8097; PORT_AT=8177; PORT_FIT=8199; PORT_SPD=8211
declare -A MIN_MIN=([fit]=25 [speed]=20 [board5]=25 [tc_st]=20 [tc_s5]=20 [agent]=25 [cmpagent]=25 [gpqa]=30 [aime]=30)
declare -A EST=(); while read -r k v; do EST[$k]=$v; done < "$NBD/est-rev2.env"   # rev 2: derived from the rev-2 smoke tok/s x comparator token volume (nb/est_rev2.py, PREREG A2)
mkdir -p "$NBD/tomb" "$AT_RES" "$AT_WORK" "$RIG/results/$S"

LEGS=(q4_fit q4_speed q4_tc_s5 q4_tc_st q4_agent cmp_agent q4_board5 q4_gpqa q4_aime)
if [ -n "${NB_ONLY_LEGS:-}" ]; then L2=(); for x in "${LEGS[@]}"; do case " $NB_ONLY_LEGS " in *" $x "*) L2+=("$x");; esac; done; LEGS=("${L2[@]}"); fi

fl() { echo "${1%%_*}"; }; ll() { echo "${1#*_}"; }
agent_done_stamp() { echo "$AT_RES/$S.leg.done"; }
art_of() { local l; if [ "$1" = cmp_agent ]; then echo "$AT_RES/cmp-agent.leg.done"; return; fi; l=$(ll "$1"); case "$l" in
    fit) echo "$RIG/results/$S/fit/fit.json";;
    speed) echo "$RIG/results/$S/speed.json";;
    board5) echo "$RIG/results/$S/quality.json";;
    tc_st) echo "$RIG/results/toolcall-v1/$S-st-on/summary.json";;
    tc_s5) echo "$RIG/results/toolcall-v1/$S-s5-on/summary.json";;
    agent) agent_done_stamp "$1";;
    gpqa) echo "$RIG/results/$S-thinkon/gpqa.json";;
    aime) echo "$RIG/results/$S-matharena-32k/ma_aime_2026_detail.json";;
  esac; }
tomb_of() { echo "$NBD/tomb/$1"; }
# a leg is done only when its artifact exists AND, for the resumable JSON legs, says complete (a partial file must not count)
leg_done() { local l a; l=$(ll "$1"); a=$(art_of "$1")
  [ -f "$(tomb_of "$1")" ] && return 0
  case "$l" in
    fit|speed) [ -f "$a" ] && [ "$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('complete'))" "$a" 2>/dev/null)" = True ];;
    *) [ -f "$a" ];;
  esac; }
healthy() { local H; H=$(curl -s -m 3 "$1" || true); [[ ${H,,} == *ok* ]]; }   # never `cmd | grep -q` under pipefail (trap 3)

# ---------------------------------------------------------------- PLAN (no GPU; no server is started in PLAN except --version / --help of the qwen4 build)
nl_say "PLAN phase (DRYRUN=${DRYRUN:-0}, legs ${#LEGS[@]})"
nl_check_path "$NBD/est-rev2.env" "$NBD/rows-cmp.json" "$TC/q4/special_parity.py" "$TC/q4/s5_history_parity.py" "$HOME/llama.cpp-bolt/build/bin/llama-server" "$NBD/q4_speed.py"
nl_check_path "$PY" "$TPY" "$MAIN" "$HERMES" "$Q/nb/q4_fit.py" "$Q/nb/q4_speed.py" "$Q/nb/q4_cell.py" "$Q/nb/q4_plan.py" "$ROWF" \
  "$RIG/lib/quality.py" "$RIG/lib/evals/gpqa.py" "$RIG/lib/evals/matharena.py" "$TC/driver.py" "$TC/qwen38_xml.py" "$TC/bfcl_items.py" "$TC/q4/roundtrip_q4.py" \
  "$TOK/tokenizer.json" "$TOK/chat_template.jinja" "$TMAN" "$PROMPTS" "$AT/run_agent.py" "$AT/row_info.py" "$AT/aggregate.py" "$AT/parse_server_log.py" "$QW_Q6" "$MD/$F1" "$F2P"
# files: stat sizes and the stat stamp taken after the sha256 check (proof/sha256-gguf.txt)
for pair in "$F1 $B1" "$F2 $B2"; do set -- $pair; PP="$MD/$1"; [ "$1" = "$F2" ] && PP="$F2P"
  got=$(stat -c %s "$PP"); [ "$got" = "$2" ] && nl_ok "$1 $got B" || nl_fail "$1 is $got B, want $2"
  st="$got $(stat -c %Y "$PP")"; want=$(grep -F "$1" "$NBD/gguf.stat" 2>/dev/null | cut -d' ' -f2-3)
  [ "$st" = "$want" ] && nl_ok "$1 unchanged since the sha256 check (stat stamp)" || nl_fail "$1 size/mtime differs from $NBD/gguf.stat (re-verify sha256 and re-stamp)"
done
[ -z "$(ls "$MD"/.cache/huggingface/download/*.incomplete 2>/dev/null)" ] && nl_ok "no hf .incomplete in $MD" || nl_fail "hf .incomplete present in $MD"
( cd "$NBD" && sha256sum -c --quiet FROZEN.sha256 ) && nl_ok "frozen set (PREREG, helpers, rows, proofs, prompts, tokenizer, template, agenttest code) sha256 intact" || nl_fail "frozen set changed (see FROZEN.sha256)"
for pj in "$Q/proof/tok-parity.json:roundtrip" "$Q/proof/roundtrip-q4.json:roundtrip"; do :; done
TPAR=$(python3 -c "import json;d=json.load(open('$Q/proof/tok-parity.json'));print(d['prompts'],d['mismatches'])" 2>/dev/null || echo "? ?")
case "$TPAR" in "1998 0") nl_ok "tokenizer parity proof: 1998 frozen prompts, 0 mismatches (proof/tok-parity.json)";; *) nl_fail "tokenizer parity proof not green: $TPAR";; esac
RTF=$(python3 -c "import json;d=json.load(open('$Q/proof/roundtrip-q4.json'));print(d['items_tested'],d['roundtrip_failures'],d['negative_controls_pass'])" 2>/dev/null || echo "? ? ?")
case "$RTF" in "799 0 True") nl_ok "parser round trip: 799/799 lossless, negative controls pass (proof/roundtrip-q4.json)";; *) nl_fail "parser round trip not green: $RTF";; esac
GM=$(python3 "$Q/tools/gguf_hdr.py" --arch-tmpl "$MD/$F1" 2>/dev/null || echo "? ?")
if [ -n "${LLAMA_ARG_CHAT_TEMPLATE_FILE:-}" ]; then
  TFILE_SHA=$(sha256sum "$LLAMA_ARG_CHAT_TEMPLATE_FILE" 2>/dev/null | awk '{print $1}')
  case "$GM|$TFILE_SHA" in
    "qwen4exp "*\|"50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78")
      nl_ok "header: arch qwen4exp, embedded template overridden by frozen baseline template 50383841 via LLAMA_ARG_CHAT_TEMPLATE_FILE (A1)" ;;
    *)
      nl_fail "gguf header/template override check: gm=$GM tfile_sha=${TFILE_SHA:-none}" ;;
  esac
else
  case "$GM" in "qwen4exp 50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78") nl_ok "header: arch qwen4exp, embedded template sha 50383841 (the GGUF template differs from the HF template in one refactored hunk; render equal on 1998 prompts)";; *) nl_fail "gguf header check: $GM";; esac
fi
case "$($MAIN --version 2>&1)" in *"$MAIN_PIN"*) nl_ok "qwen4 build llama-server $MAIN_PIN (build 12974)";; *) nl_fail "qwen4 llama-server build changed (want $MAIN_PIN)";; esac
HELP=$(CUDA_VISIBLE_DEVICES= $MAIN --help 2>&1 || true)
for want in "--load-mode" "--lazy-mode" "--spec-type" "--spec-draft-n-max" "--jinja" "--fit" "--cache-type-k" "--flash-attn" "--log-timestamps" "-ot"; do
  case "$HELP" in *"$want"*) :;; *) nl_fail "llama-server lacks $want";; esac; done
nl_ok "llama-server lists the flags this item passes (load-mode, lazy-mode, spec-type, spec-draft-n-max, jinja, fit, cache-type-k, flash-attn, log-timestamps, -ot)"
( cd "$TC" && $TPY -c "import qwen38_xml as X; assert X.PARSER_VERSION == 'toolcall-v1-parser-2', X.PARSER_VERSION" 2>/dev/null ) && nl_ok "parser toolcall-v1-parser-2 (frozen, unchanged)" || nl_fail "parser version changed"
grep -q -- "--prompt-tokens" "$TC/driver.py" && nl_ok "driver has --prompt-tokens" || nl_fail "driver lacks --prompt-tokens"
( cd "$AT" && sha256sum -c --quiet FROZEN.sha256 ) && nl_ok "agenttest frozen task set sha256 intact" || nl_fail "agenttest frozen task set changed"
case "$($HERMES --version 2>&1)" in *"$HERMES_PIN"*) nl_ok "Hermes Agent installed build contains $HERMES_PIN (agent comparator ran on 9bda188: a named confound, PREREG.md)";; *) nl_fail "Hermes version changed (want $HERMES_PIN)";; esac
mapfile -t ROWS < <(python3 "$AT/row_info.py" --rows "$ROWF"); [ "${#ROWS[@]}" = 2 ] && nl_ok "rows-q4.json: 2 rows" || nl_fail "rows-q4.json gives ${#ROWS[@]} rows, want 2"
DFI=$(df -i /tmp | tail -1 | awk '{print $4}'); [ "${DFI:-0}" -ge 200000 ] && nl_ok "/tmp inodes free $DFI" || nl_fail "/tmp inodes free ${DFI:-?} < 200000 (tmpfs)"
nl_check_disk 40
free_g=$(free -g | awk '/^Mem:/{print $2}'); [ "$free_g" -ge 55 ] && nl_ok "RAM ${free_g}G" || nl_fail "RAM ${free_g}G < 55"
$PY -c "from datasets import load_dataset; assert len(load_dataset('Idavidrein/gpqa','gpqa_diamond',split='train'))==198" >/dev/null 2>&1 && nl_ok "gpqa_diamond loads (198)" || nl_fail "gpqa dataset probe FAILED (gated: the HF account must hold the grant)"
$PY -c "from datasets import load_dataset; assert len(load_dataset('MathArena/aime_2026',split='train'))==30" >/dev/null 2>&1 && nl_ok "MathArena/aime_2026 loads (30)" || nl_fail "aime_2026 dataset probe FAILED"
# plan: one RUN/SKIP line per leg with the literal artifact path
PH=""; RUNS=0; EST_MIN=0
for lg in "${LEGS[@]}"; do PH="$PH $lg"; a=$(art_of "$lg")
  if leg_done "$lg"; then nl_say "  $lg: SKIP, artifact or tombstone present ($a)"
  else nl_say "  $lg: RUN (est ${EST[$lg]:-60} min, needs ${MIN_MIN[$(ll "$lg")]:-30} min to start; artifact $a)"; RUNS=$((RUNS+1)); EST_MIN=$((EST_MIN+${EST[$lg]:-60})); fi; done
DL=$(nl_deadline_epoch); nl_say "  planned RUN: $RUNS legs (est $EST_MIN card min = $((EST_MIN/60)) h $((EST_MIN%60)) min, PROVISIONAL); hard stop $(date -d "@$DL" '+%a %H:%M') local, $(( (DL-$(date +%s))/60 )) min away"
[ -z "${EXPECT_RUN:-}" ] || [ "$RUNS" = "$EXPECT_RUN" ] || { nl_say "ABORT: planned RUN $RUNS != EXPECT_RUN $EXPECT_RUN"; exit 2; }
[ "$RUNS" -gt 0 ] || { nl_say "nothing to run, item complete"; exit 0; }
# manifest: initialise ONLY when missing (trap 5); a DRYRUN uses its own /tmp file
[ -f "$MANIFEST" ] || nl_manifest_init $PH readout
nl_gate

# ---------------------------------------------------------------- GPU phase
SP=""; GP=""; DRAINED=0
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
wait_vram_free() { local i v; for i in $(seq 1 60); do v=$(vram); [ "${v:-99999}" -lt 1100 ] && return 0; sleep 2; done; return 1; }
stop_server() { # own pid only (recorded in SP), never a pattern kill
  [ -n "$SP" ] && kill "$SP" 2>/dev/null; sleep 3; [ -n "$SP" ] && kill -0 "$SP" 2>/dev/null && { kill -9 "$SP" 2>/dev/null; sleep 2; }
  SP=""; wait_vram_free || nl_say "  WARN: VRAM still $(vram) MiB after server stop"; }
stop_sampler() { [ -n "$GP" ] && kill "$GP" 2>/dev/null; GP=""; }
restore() { stop_sampler; stop_server
  if [ "$DRAINED" = 1 ]; then nl_say "EXIT trap: restoring Donald"; systemctl is-active --quiet llama-server.service || sudo -n systemctl start llama-server.service || true
    for i in $(seq 1 30); do healthy http://127.0.0.1:8090/health && { nl_say "Donald health OK"; break; }; sleep 2; done; fi; }
trap restore EXIT
# the card: refuse to use it while the q4auto release-day run or any idleq session holds it, or while any non-Donald llama-server runs
if tmux has-session -t q4auto 2>/dev/null; then nl_say "q4auto session live: no card work, resumable"; exit 3; fi
if tmux has-session -t idleq 2>/dev/null; then nl_say "idleq live: the runner owns the card (this item still never refuses on idleq itself; the drain runs inside idleq)"; fi
nl_say "draining Donald"; sudo -n systemctl stop llama-server.service; DRAINED=1; sleep 3
for i in $(seq 1 120); do v=$(vram); [ "${v:-99999}" -lt 1100 ] && { nl_say "drain clear (${v}MiB)"; break; }; sleep 2; [ "$i" -eq 120 ] && { nl_say "FATAL drain timeout (a sibling holds the card?)"; exit 1; }; done
DEADLINE=$(nl_deadline_epoch)
left_s() { echo $(( DEADLINE - $(date +%s) )); }
cd "$RIG"; export PYTHONPATH="$RIG"

leg_fail() { local n; n=$(( $(cat "$NBD/tomb/$1.fails" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$NBD/tomb/$1.fails"
  nl_say "  $1: FAILED ($2), failure $n of 2"; nl_mark "$1" failed "$2"
  if [ "$n" -ge 2 ]; then printf '{"leg":"%s","tombstone":true,"reason":"%s twice in a row"}\n' "$1" "$2" > "$(tomb_of "$1")"; nl_say "  $1: tombstoned after two failures"; fi; }
leg_nofit() { printf '{"leg":"%s","nofit":true,"reason":"%s"}\n' "$1" "$2" > "$(tomb_of "$1")"; nl_say "  $1: NOFIT, $2"; nl_mark "$1" skipped "NOFIT: $2"; }
kvflags() { KVF=(); [ "$1" = q8_0 ] && KVF=(-fa on --cache-type-k q8_0 --cache-type-v q8_0); return 0; }
start_tc_server() { # <ctx> <kv> <log>: the qwen4 build, the layout flags, --fit off, the planned context
  local ctx=$1 kv=$2 log=$3; kvflags "$kv"
  "$MAIN" -m "$MD/$F1" --port $PORT_TC --n-gpu-layers 99 --host 127.0.0.1 --jinja --special --ctx-size "$ctx" "${OVR[@]}" "${KVF[@]}" >> "$log" 2>&1 &
  SP=$!; local i; for i in $(seq 1 180); do healthy http://127.0.0.1:$PORT_TC/health && return 0; kill -0 $SP 2>/dev/null || break; sleep 2; done; return 1; }
tok_guard() { # the server must tokenise the template boundaries exactly like the HF tokenizer (ids from proof/tok-parity.json)
  python3 - $PORT_TC <<'PYEOF'
import json, sys, urllib.request
G = [("<|im_start|>user\nhi<|im_end|>\n", [248045, 846, 198, 5834, 248046, 198]),
     ("<|im_start|>assistant\n<think>\nabc\n</think>\n\nhello", [248045, 74455, 198, 248068, 198, 13290, 198, 248069, 271, 14556])]
for t, w in G:
    r = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/tokenize", data=json.dumps({"content": t, "add_special": False, "parse_special": True}).encode(), headers={"Content-Type": "application/json"})
    got = json.loads(urllib.request.urlopen(r, timeout=30).read())["tokens"]
    if got[:len(w)] != w: print("GUARD-FAIL", got[:12], w); sys.exit(1)
print("guard ok")
PYEOF
}

# ---- fit (q4_fit.py = item 77 nb_fit + layout flags + RSS/page cache)
run_fit() { local fd="$RIG/results/$S/fit" kv rc=0; mkdir -p "$fd"
  for kv in f16 q8_0; do
    [ "$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('complete'))" "$fd/fit-$kv.json" 2>/dev/null)" = True ] && { nl_say "  fit $kv: complete on file"; continue; }
    local pts=() pv="NB_FIT_$([ "$kv" = f16 ] && echo F16 || echo Q8)_POINTS"; [ -n "${!pv:-}" ] && pts=(--points "${!pv}")
    timeout -k 30 $(( $(left_s) - 60 )) python3 -u "$NBD/q4_fit.py" --server-bin "$MAIN" --model "$MD/$F1" --kv "$kv" --out "$fd/fit-$kv.json" --port $PORT_FIT --deadline-epoch "$DEADLINE" --label "$S" --log-dir "$fd" --refine "${NB_FIT_REFINE:-2}" "${pts[@]}" >> "$RUNLOG" 2>&1; rc=$?
    [ "$rc" = 3 ] || [ "$rc" = 124 ] && { nl_say "  fit $kv: ladder paused at the hard stop (resumable)"; return 3; }
    [ "$rc" = 0 ] || return 1
  done
  python3 "$NBD/q4_plan.py" --fitdir "$fd" --merge >> "$RUNLOG" 2>&1
  [ "$(python3 -c "import json;print(json.load(open('$fd/fit.json'))['complete'])" 2>/dev/null)" = True ] && return 0; return 3; }

# ---- first-50 gate (trap 7): more than 5 harness failures (checker errors or transport errors) among the first 50 records of an arm stops the item, exit 4
gate50() { # <arm dir> <records file> <leg>
  local r n b
  r=$(python3 - "$1" "$2" <<'PYEOF'
import json, sys, os
d, f = sys.argv[1], sys.argv[2]
recs = [json.loads(x) for x in open(os.path.join(d, f)) if x.strip()][:50] if os.path.exists(os.path.join(d, f)) else []
sm = {}
for _n in ("summary.json", "progress.json"):
    if os.path.exists(os.path.join(d, _n)): sm = json.load(open(os.path.join(d, _n))); break
tids = {str(t.get("id")) for t in (sm.get("transport_errors_this_session") or []) if t.get("id") is not None}
bad = [x for x in recs if x.get("outcome") == "checker_error" or str(x.get("id")) in tids]
print(len(recs), len(bad))
for x in bad[:5]: print("EX", x.get("id"), x.get("outcome"), (x.get("check_error") or "")[:120])
PYEOF
)
  n=$(echo "$r" | head -1 | cut -d' ' -f1); b=$(echo "$r" | head -1 | cut -d' ' -f2)
  if [ "${b:-0}" -gt 5 ]; then { echo "HARNESS-STOP $(date -Iseconds): $3 $b harness failures among the first $n records (limit 5)"; echo "$r" | grep '^EX'; } > "$RIG/results/$S/HARNESS-STOP-$3.txt"; nl_say "HARNESS-STOP: $3 (see $RIG/results/$S/HARNESS-STOP-$3.txt)"; return 4; fi
  nl_say "  gate50 $3: ${b:-0} harness failures in the first ${n:-0} records (limit 5): pass"; return 0; }

# ---- speed (q4_speed.py: SERVED decode, its own servers, deadline-aware, resumable per configuration)
run_speed() { local nv spx=(); [ "$SMOKE" = 1 ] && spx=(--only served --depths 0)
  timeout -k 30 $(( $(left_s) - 60 )) env PYTHONPATH="$RIG" "$PY" -u "$NBD/q4_speed.py" --model "$MD/$F1" --bin "$MAIN" --out "$RIG/results/$S" --ctx 66560 --cmp-ctx 66560 --only kv,mtp,served --port $PORT_SPD --deadline-epoch "$DEADLINE" "${spx[@]}" >> "$RUNLOG" 2>&1; nv=$?
  [ "$nv" = 124 ] && nv=3; return "$nv"; }

# ---- board5 / gpqa / aime cells (q4_cell.py: rig eval classes, qwen4 binary, layout flags, the rig's own quality code path)
run_cell() { # <leg> <cell> <need ctx> <min ctx>
  local leg=$1 cell=$2 need=$3 min=$4 PREST _ kv ctx lim
  PREST=$(python3 "$NBD/q4_plan.py" --fitdir "$RIG/results/$S/fit" --need "$need" --min "$min"); nl_say "  plan $cell: $PREST"
  case "$PREST" in OK*) ;; "NOFIT fit leg not done"*) nl_say "  $leg: fit leg not complete, resumable"; return 3;; *) leg_nofit "$leg" "$PREST"; return 9;; esac
  read -r _ kv ctx lim <<< "$PREST"
  local cellx=(); [ "$cell" = board5 ] && [ -n "${SMOKE_BOARD_LIMIT:-}" ] && cellx=(--board-limit "$SMOKE_BOARD_LIMIT"); [ "$cell" = gpqa_on ] && [ -n "${SMOKE_GPQA_LIMIT:-}" ] && cellx=(--limit "$SMOKE_GPQA_LIMIT")
  timeout -k 30 $(( $(left_s) - 90 )) "$PY" -u "$NBD/q4_cell.py" --model "$MD/$F1" --slug "$S" --cell "$cell" --ctx "$ctx" --kv "$kv" --port 8090 "${cellx[@]}" --build-label "llama.cpp qwen4 72a780e6a (build 12974), layout flags, fit off" --file-label "${RUNG_SRC_LABEL} $F1 ($B1 B) + second shard $F2 ($B2 B)" >> "$RUNLOG" 2>&1
  local rc=$?; cp -f ~/bench-server.log "$RIG/results/$S/server-$cell.log" 2>/dev/null || true; return $rc; }

# ---- toolcall-v1 (driver.py raw mode, client-rendered Qwen4 HF template, token-id prompts, parser-2 frozen)
run_tc() { # <leg> <st|s5>
  local leg=$1 mode=$2 need min sets suffix
  if [ "$mode" = st ]; then need=24576; min=12288; sets=S1,S2,S3,S4; suffix=st-on; else need=40960; min=24576; sets=S5; suffix=s5-on; fi
  local PREST; PREST=$(python3 "$NBD/q4_plan.py" --fitdir "$RIG/results/$S/fit" --need "$need" --min "$min"); nl_say "  plan tc_$mode: $PREST"
  case "$PREST" in OK*) ;; "NOFIT fit leg not done"*) nl_say "  $leg: fit leg not complete, resumable"; return 3;; *) leg_nofit "$leg" "$PREST"; return 9;; esac
  local _ kv ctx lim; read -r _ kv ctx lim <<< "$PREST"
  local d="$RIG/results/toolcall-v1/$S-$suffix"; mkdir -p "$d"; echo "$PREST" > "$d/plan.txt"
  local left; left=$(( $(left_s) - 120 ))
  start_tc_server "$ctx" "$kv" "$d/server.log"; local up=$?
  if [ "$up" != 0 ]; then stop_server; leg_fail "$leg" "server did not come up at ctx $ctx kv $kv"; return 1; fi
  tok_guard >> "$RUNLOG" 2>&1 || { stop_server; leg_fail "$leg" "tokenizer guard failed"; return 1; }
  # rev 2 (A2): the server text with --special must equal the HF decode of the returned ids (20 frozen items, S1..S4); else HARNESS-STOP
  ( cd "$TC" && timeout 600 "$TPY" -u q4/special_parity.py http://127.0.0.1:$PORT_TC "$TOK" "$PROMPTS" "$TMAN" "$d/special-parity.json" 20 ) >> "$RUNLOG" 2>&1 || { stop_server; leg_fail "$leg" "special parity failed (see $d/special-parity.json; A2: switch to HF-decode scoring before any count)"; return 1; }
  local extra=() idsf="" dumpf=(); [ "$mode" = st ] && idsf=${SMOKE_IDS_ST:-}; [ "$mode" = s5 ] && idsf=${SMOKE_IDS_S5:-}; [ -n "$idsf" ] && extra=(--ids "$idsf")
  [ "$SMOKE" = 1 ] && [ "$mode" = s5 ] && dumpf=(--dump-prompts "$d/s5-prompts")
  ( cd "$TC" && timeout -k 30 $(( left + 60 )) "$TPY" -u driver.py --server http://127.0.0.1:$PORT_TC --label "$S-$suffix" --sets "$sets" "${extra[@]}" --manifest "$TMAN" --tokenizer "$TOK" --prompts "$PROMPTS" \
      --out "$d" "${dumpf[@]}" --think on --max-tokens 16384 --ctx "$ctx" --budget-s "$left" --tokenize-all --prompt-tokens \
      --template-label "Qwen4-35B-A3B ${RUNG_LABEL}, Hermes-free raw mode: Qwen4 HF chat template (== GGUF embedded up to one refactored hunk; render equal on 1998 prompts), reasoning effort high (think on), kv $kv" \
      --server-bin "llama.cpp qwen4 72a780e6a (build 12974), layout flags" >> "$RUNLOG" 2>&1 ); local rc=$?
  stop_server
  [ "$rc" = 0 ] || return $rc
  local gf=items.jsonl; [ "$mode" = s5 ] && gf=multi_turn.jsonl
  gate50 "$d" "$gf" "$leg" || return 4
  return 0; }

# ---- agenttest leg (functions from item 77 / agenttest 73; rows file, results dir and the layout flags are the only changes)
CTX=$CTX_AGENT; RES=$AT_RES; WORK=$AT_WORK; CODE=$AT; PORT=$PORT_AT; SRV=$MAIN; MODELS=/home/witcheer/models; LOADWAIT=${AT2_LOADWAIT:-900}; KVX=(); KVLABEL="f16 KV"
done_row() { [ -f "$RES/$1/summary.json" ] || [ -f "$RES/$1/load-failed.json" ] || { [ "$SMOKE" = 1 ] && [ -f "$RES/$1/smoke-subset.json" ]; }; }
row_fail() { local d="$RES/$1" n; n=$(( $(cat "$d/fails" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$d/fails"
  nl_say "  $1: FAILED ($2), failure $n of 2"; nl_mark "$1" failed "$2"
  if [ "$n" -ge 2 ]; then printf '{"label":"%s","load_failed":true,"reason":"%s twice in a row"}\n' "$1" "$2" > "$RES/$1/load-failed.json"; nl_say "  $1: recorded as NOFIT after two failures"; return 0; fi
  return 3; }
start_server() { # <path> <temp> <top_p> <top_k> <min_p> <log> -> 0 up, 1 failed, 4 OOM signature
  local path=$1 temp=$2 tp=$3 tk=$4 mp=$5 log=$6
  "$SRV" -m "$MODELS/$path" -ngl 99 -c $CTX --jinja --host 127.0.0.1 --port "$PORT" --log-timestamps \
     --temp "$temp" --top-p "$tp" --top-k "$tk" --min-p "$mp" "${OVR[@]}" "${KVX[@]}" >> "$log" 2>&1 &
  SP=$!
  local i; for i in $(seq 1 $((LOADWAIT/2))); do healthy http://127.0.0.1:$PORT/health && break; kill -0 $SP 2>/dev/null || break; sleep 2; done
  if healthy http://127.0.0.1:$PORT/health; then return 0; fi
  local oom=1 tl; tl=$(tail -300 "$log" 2>/dev/null || true)
  case "${tl,,}" in *"out of memory"*|*"failed to allocate"*|*"cudamalloc failed"*|*"unable to allocate"*|*"failed to create context"*) oom=4;; esac
  stop_server; return $oom; }
effort_probe() { local c
  c=$(curl -s -o /tmp/q4-probe.json -w '%{http_code}' -m 180 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"x","messages":[{"role":"user","content":"Say ok."}],"reasoning_effort":"medium","max_tokens":24}')
  if [ "$c" = 200 ]; then echo unset; return; fi
  c=$(curl -s -o /tmp/q4-probe.json -w '%{http_code}' -m 180 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"x","messages":[{"role":"user","content":"Say ok."}],"reasoning_effort":"high","max_tokens":24}')
  [ "$c" = 200 ] && echo high || echo fail; }
fit_ceiling() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2]) or 0)" "$RIG/results/$S/fit/fit.json" "$2" 2>/dev/null || echo -1; }
run_row() { # <line> -> 0 done/NOFIT, 3 resumable
  IFS='|' read -r slug path bytes arch est temp top_p top_k min_p moe prof label <<< "$1"
  local d="$RES/$slug" t0 left rc attempt effort
  left=$(left_s)
  [ "$left" -gt "${NB_ROW_MIN_S:-900}" ] || { nl_say "window exhausted before $slug ($left s left), resumable"; nl_mark "$slug" failed "window exhausted (resumable)"; return 3; }
  mkdir -p "$d" "$WORK/$slug"; t0=$(date +%s); nl_mark "$slug" running; nl_say "=== $slug ($label, est $est min, budget $((left/60)) min, $KVLABEL) ==="
  start_server "$path" "$temp" "$top_p" "$top_k" "$min_p" "$d/server.log"; rc=$?
  if [ "$rc" = 4 ]; then
    printf '{"label":"%s","load_failed":true,"reason":"out-of-memory signature in the server log at -c %s with %s","vram_mib_now":%s}\n' "$slug" "$CTX" "$KVLABEL" "$(vram)" > "$d/load-failed.json"
    nl_say "  $slug: DOES NOT FIT at ctx $CTX with $KVLABEL (out of memory at load), recorded as NOFIT"; nl_mark "$slug" skipped "NOFIT"; return 0
  elif [ "$rc" != 0 ]; then row_fail "$slug" "server did not come up (not an OOM signature)"; return $?; fi
  local vl; vl=$(vram); nl_say "  server up, VRAM $vl MiB"
  curl -s -m 10 http://127.0.0.1:$PORT/props > "$d/props.json" 2>/dev/null
  effort=$(effort_probe); nl_say "  reasoning_effort probe: $effort"
  if [ "$effort" = fail ]; then stop_server; row_fail "$slug" "both reasoning_effort medium and high rejected"; return $?; fi
  python3 - "$d/props.json" "$d/row-meta.json" "$slug" "$label" "$path" "$bytes" "$temp" "$top_p" "$top_k" "$min_p" "$effort" "$vl" "$HERMES_PIN" "$($SRV --version 2>&1 | grep -i version | head -1)" "$($HERMES --version 2>&1 | head -1)" "${ROW_REGIME:-layout flags (mmap, lazy, per_layer_token_embd on CPU), fit off}" <<'PY'
import json, sys
props, out, slug, label, path, nbytes, temp, tp, tk, mp, effort, vl, pin, build, hv, rowreg = sys.argv[1:17]
p = json.load(open(props)) if props else {}
g = (p.get("default_generation_settings") or {}).get("params") or {}
applied = {k: g.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty", "n_predict")}
want = {"temperature": float(temp), "top_p": float(tp), "top_k": int(tk), "min_p": float(mp)}
ok = all(applied.get(k) is not None and abs(float(applied[k]) - v) < 1e-5 for k, v in want.items() if not (k == "top_k" and int(tk) <= 0))
json.dump({"row": slug, "label": label, "path": path, "bytes": int(nbytes), "ctx": p.get("default_generation_settings", {}).get("n_ctx"), "total_slots": p.get("total_slots"),
           "sampling_flags": want, "sampling_applied": applied, "sampling_match": ok, "effort": effort, "vram_loaded_mib": int(vl),
           "llama_build": build, "hermes_version": hv, "hermes_pin": pin, "regime": "reasoning effort " + effort + ", " + rowreg + ", sampling flags as listed in sampling_flags"}, open(out, "w"), indent=1)
print("row-meta: sampling flags vs /props applied:", "MATCH" if ok else "MISMATCH", applied)
sys.exit(0 if ok else 5)
PY
  rc=$?
  if [ "$rc" != 0 ]; then stop_server; row_fail "$slug" "sampling flags do not match what /props reports"; return $?; fi
  # profile preflight: one real request through THIS row's Hermes profile (profile set up by a no-task run in its own dir); refuses on a 400 (PREREG section 4)
  python3 -u "$CODE/run_agent.py" --row "$slug" --profile "$prof" --model-id "$slug" --port "$PORT" --work-root "$WORK/$slug/preflight" --out "$WORK/$slug/preflight-out" --effort "$effort" --deadline-epoch "$DEADLINE" --hermes "$HERMES" --ctx $CTX --meta "$d/row-meta.json" --gpu-samples "$WORK/$slug/preflight-gpu.csv" --tasks none >> "$RUNLOG" 2>&1 || true
  local pf; pf=$(timeout 300 "$HERMES" -p "$prof" chat -q "Reply with the single word: ok" --format stream-json --source tool 2>&1 || true)
  case "$pf" in *"HTTP 400"*|*"400 Bad Request"*|*"not supported by the chat template"*) stop_server; row_fail "$slug" "profile preflight got a 400 (reasoning effort rejected)"; return $?;; esac
  [ -n "$pf" ] || { nl_say "  $slug: profile preflight returned nothing"; stop_server; row_fail "$slug" "profile preflight empty"; return $?; }
  nl_say "  $slug: profile preflight ok (reply bytes ${#pf})"
  nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_memory --format=csv,noheader,nounits -l 2 >> "$d/gpu-apps.csv" 2>/dev/null & GP=$!; echo "$SP" > "$d/server.pid"
  for attempt in 1 2 3; do
    python3 -u "$CODE/run_agent.py" --row "$slug" --profile "$prof" --model-id "$slug" --port "$PORT" --work-root "$WORK/$slug" --out "$d" --effort "$effort" --deadline-epoch "$DEADLINE" --tasks "${SMOKE_AGENT_TASKS:-all}" \
       --hermes "$HERMES" --ctx $CTX --meta "$d/row-meta.json" --gpu-samples "$d/gpu-apps.csv" >> "$RUNLOG" 2>&1
    rc=$?; [ "$rc" = 4 ] || break
    nl_say "  $slug: server unhealthy mid-row (attempt $attempt), restarting it"; stop_server
    start_server "$path" "$temp" "$top_p" "$top_k" "$min_p" "$d/server.log" || { nl_say "  restart failed"; break; }
  done
  stop_sampler; SKIP_FIRST=1 python3 "$CODE/parse_server_log.py" "$d/server.log" > "$d/server-timings.json" 2>/dev/null || true
  stop_server
  if [ "$rc" = 3 ]; then nl_say "  $slug: partial, resumable ($(ls "$d"/t*.result.json 2>/dev/null | wc -l) tasks done)"; nl_mark "$slug" failed "partial (resumable)"; return 3; fi
  if [ -f "$d/summary.json" ]; then nl_say "  $slug: done in $(( ($(date +%s)-t0)/60 )) min"; nl_mark "$slug" done "$d/summary.json"; return 0; fi
  if [ "$SMOKE" = 1 ] && [ "$rc" = 0 ]; then printf '{"smoke_subset": true, "tasks": "%s", "result_files": %s}\n' "${SMOKE_AGENT_TASKS:-all}" "$(ls "$d"/t*.result.json 2>/dev/null | wc -l)" > "$d/smoke-subset.json"
    nl_say "  $slug: smoke subset done ($(ls "$d"/t*.result.json 2>/dev/null | wc -l) task files), no full summary by design"; nl_mark "$slug" done "smoke subset"; return 0; fi
  nl_say "  $slug: FAILED rc=$rc, no summary"; return 3; }
run_agent_leg() {
  local r16 r8 line c16 c8
  r16=${S}-f16; r8=${S}-q8kv
  c16=$(fit_ceiling q4 ceiling_f16); c8=$(fit_ceiling q4 ceiling_q8_0)
  if ! done_row "$r16" && [ "$c16" -ge 0 ] && [ "$c16" -lt "$CTX" ]; then mkdir -p "$AT_RES/$r16"; printf '{"label":"%s","load_failed":true,"reason":"not tried: the fit leg measured an f16 KV ceiling of %s tokens, below the %s Hermes needs"}\n' "$r16" "$c16" "$CTX" > "$AT_RES/$r16/load-failed.json"; nl_say "  $r16: NOFIT from the fit leg ($c16 < $CTX), not tried"; fi
  if ! done_row "$r8" && [ ! -f "$AT_RES/$r16/summary.json" ] && [ "$c8" -ge 0 ] && [ "$c8" -lt "$CTX" ]; then mkdir -p "$AT_RES/$r8"; printf '{"label":"%s","load_failed":true,"reason":"not tried: the fit leg measured a q8_0 KV ceiling of %s tokens, below %s"}\n' "$r8" "$c8" "$CTX" > "$AT_RES/$r8/load-failed.json"; nl_say "  $r8: NOFIT from the fit leg ($c8 < $CTX), not tried"; fi
  if ! done_row "$r16"; then
    line=$(python3 "$AT/row_info.py" --rows "$ROWF" --only "$r16"); KVX=(); KVLABEL="f16 KV"
    run_row "$line" || return 3; done_row "$r16" || return 3
  fi
  if [ -f "$AT_RES/$r16/summary.json" ] || [ "$SMOKE" = 1 ]; then touch "$(agent_done_stamp)"; return 0; fi
  if ! done_row "$r8"; then
    line=$(python3 "$AT/row_info.py" --rows "$ROWF" --only "$r8"); KVX=(-fa on --cache-type-k q8_0 --cache-type-v q8_0); KVLABEL="q8_0 K+V KV"
    run_row "$line" || return 3; done_row "$r8" || return 3
  fi
  touch "$(agent_done_stamp)"; return 0; }

# ---- cmp_agent (rev 2 / A2): Qwen3.8-27B Q6_K fresh row, same 30 tasks, SAME installed Hermes build, the c1 engine build (bolt cd0a5b6a1), no layout flags
CMP_SRV=$HOME/llama.cpp-bolt/build/bin/llama-server; CMP_ROWF=$NBD/rows-cmp.json; CMP_ROW=qwen38-27b-q6k-fresh
run_cmp_agent() { # <- returns 0 done, 3 resumable, 1 failed
  local line sv ov kx kl rc
  sv=$SRV; ov=("${OVR[@]}"); kx=("${KVX[@]}"); kl=$KVLABEL
  SRV=$CMP_SRV; OVR=(); KVX=(); KVLABEL="no layout flags (single-file GGUF)"
  ROW_REGIME="no layout flags (single-file GGUF), engine llama.cpp-bolt cd0a5b6a1 (the c1 row's build), fresh comparator row on the installed Hermes build"   # review patch 2026-12-04
  if [ ! -x "$CMP_SRV" ]; then unset ROW_REGIME; nl_say "cmp_agent: comparator engine missing ($CMP_SRV)"; SRV=$sv; OVR=("${ov[@]}"); KVX=("${kx[@]}"); KVLABEL=$kl; return 1; fi
  line=$(python3 "$AT/row_info.py" --rows "$CMP_ROWF" --only "$CMP_ROW")
  run_row "$line"; rc=$?
  SRV=$sv; OVR=("${ov[@]}"); KVX=("${kx[@]}"); KVLABEL=$kl; unset ROW_REGIME
  if [ "$rc" = 0 ] && { [ -f "$AT_RES/$CMP_ROW/summary.json" ] || [ -f "$AT_RES/$CMP_ROW/smoke-subset.json" ] || [ -f "$AT_RES/$CMP_ROW/load-failed.json" ]; }; then touch "$AT_RES/cmp-agent.leg.done"; return 0; fi
  return ${rc:-3}; }

# ---------------------------------------------------------------- the leg loop
for lg in "${LEGS[@]}"; do
  l=$(ll "$lg"); [ "$lg" = cmp_agent ] && l=cmpagent
  if leg_done "$lg"; then nl_mark "$lg" skipped "artifact present"; continue; fi
  left=$(left_s); need_min=${NB_MIN_OVERRIDE:-${MIN_MIN[$l]:-30}}
  if [ "$left" -lt $(( need_min * 60 )) ]; then nl_say "window low before $lg ($((left/60)) min left, needs $need_min): block over, resumable"; nl_mark "$lg" failed "window low (resumable)"; break; fi
  t0=$(date +%s); nl_mark "$lg" running; nl_say "=== $lg (est ${EST[$lg]:-60} min, budget $((left/60)) min) ==="
  case "$l" in
    fit) run_fit; rc=$?;;
    speed) run_speed; rc=$?;;
    tc_st) run_tc "$lg" st; rc=$?;;
    tc_s5) run_tc "$lg" s5; rc=$?;;
    agent) run_agent_leg; rc=$?;;
    cmpagent) run_cmp_agent; rc=$?;;
    board5) run_cell "$lg" board5 8192 8192; rc=$?;;
    gpqa) run_cell "$lg" gpqa_on 24576 20480; rc=$?;;
    aime) run_cell "$lg" ma_aime_2026 40960 34816; rc=$?;;
  esac
  [ "$rc" = 9 ] && continue
  if [ "$rc" = 4 ]; then nl_say "HARNESS-STOP at $lg: exit 4, nothing further is counted"; nl_mark "$lg" failed "HARNESS-STOP (exit 4)"; exit 4; fi
  if [ "$l" = fit ] && [ "$rc" != 0 ]; then nl_say "  $lg: the ceilings decide every later leg, stopping here (resumable)"; nl_mark "$lg" failed "partial or failed (resumable)"; break; fi
  art=$(art_of "$lg")
  if [ "$rc" = 3 ] || [ "$rc" = 124 ]; then nl_say "  $lg: partial, resumable at the hard stop"; nl_mark "$lg" failed "partial (resumable)"; continue; fi
  if nl_judge_artifact "$lg" "$rc" "$art" "$t0" "$(( ($(date +%s)-t0)/60 )) min"; then nl_say "  $lg: done in $(( ($(date +%s)-t0)/60 )) min"; rm -f "$NBD/tomb/$lg.fails"
  else leg_fail "$lg" "rc=$rc, artifact missing or stale"; fi
done

# ---- CPU tail: aggregate the agenttest rows and the readout (cheap, idempotent, safe on a partial run)
python3 "$AT/aggregate.py" --res "$AT_RES" --out "$AT_RES" --rows "$ROWF" > "$AT_RES/aggregate.log" 2>&1 && nl_say "agenttest aggregate: $AT_RES/l1-readout.md" || nl_say "agenttest aggregate failed (see $AT_RES/aggregate.log)"
nl_say "ladder readout DEFERRED: q4_readout.py is baseline-bound; raw artifacts only (see PREREG s8)"
restore; trap - EXIT
ok=0; for _ in $(seq 1 60); do healthy http://127.0.0.1:8090/health && { ok=1; break; }; sleep 5; done
[ "$ok" = 1 ] && nl_say "Donald healthy at end" || nl_say "DONALD NOT HEALTHY: restore by hand (sudo -n systemctl start llama-server.service)"
for lg in "${LEGS[@]}"; do leg_done "$lg" || { nl_say "legs remain, resumable"; exit 3; }; done
nl_mark readout done "$OUTR/readout.md"
nl_say "all legs done"; exit 0
