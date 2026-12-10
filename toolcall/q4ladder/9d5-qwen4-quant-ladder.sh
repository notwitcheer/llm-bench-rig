#!/bin/bash
# 9d5-qwen4-quant-ladder.sh: idle-queue item (Gate B, operator yes 2026-12-07 09:10 CET). Wrapper over the per-rung body.
# Public copy differs from the as-run script only in these header comments above the executable body.
# SERVES: day-0 which-file verdict + the flagship quant-tax leg (sec 7 of the status note)
# WHAT: four rungs of Qwen4-35B-A3B on one RTX 5090 under the qwen4 build 72a780e6a (llama.cpp 12974):
#   r1 ISTA GSQ-RCO IQ3_XXS, table via --ple (LLAMA_ARG_SHARD = unsloth UD-IQ3_XXS shard 2, IQ4_NL table, PLE-only)
#   r2 unsloth UD-IQ3_XXS, r3 UD-Q3_K_XL, r4 UD-IQ2_XXS (both unsloth rungs use the hardlinked shard 2 in their own dir)
#   legs per rung (lean): fit, speed (no comparator), tc_s5, tc_st, agent, board5. gpqa and aime are NOT in this item.
# NOT_BEFORE: Tue 2026-12-08 01:10 Europe/Paris = epoch 1796688600. Before it: exit 3 after the CPU checks, no drain, no card use.
#   So it never competes with 9d4 (Mon 14:10, epoch 1796649000).
# Per-rung body: nb/9d5-rung-body.sh (9d2z staged harness, path/slug/ROWF/MANIFEST made per rung by make_body.py; see PREREG).
# DRYRUN=1: PLAN for every rung (body DRYRUN), no drain, no GPU, exit 0. Never touches the real manifests.
# Resumable: each body resumes per leg from artifacts/tombstones. exit 3 = partial or NOT_BEFORE, later HC block.
# Donald: drained by the body only for its GPU section, restored by the body's EXIT trap (never by this wrapper).
set -u
NL_TAG=9d5-qwen4-quant-ladder
. /home/witcheer/night-lib.sh

Q=/home/witcheer/voxel-stage/q4ladder
NBD=$Q/nb
L=/home/witcheer/models/qwen4-35b-a3b/ladder
BODY=$NBD/9d5-rung-body.sh
MAIN=/home/witcheer/llama.cpp-qwen4/build/bin/llama-server
MAIN_PIN=72a780e6a
NOT_BEFORE_HUMAN="2026-12-07 14:10"
NOT_BEFORE_EPOCH=1796649000
DISK_FLOOR_GB=122
export NB_ONLY_LEGS="q4_fit q4_speed q4_tc_s5 q4_tc_st q4_agent q4_board5"
MANIFEST=/home/witcheer/q4ladder-status.json
[ "${DRYRUN:-0}" = 1 ] && MANIFEST=/tmp/q4ladder-dryrun-wrapper.json
export MANIFEST
mkdir -p "$Q/logs" "$Q/tomb"

# rung table: id -> slug, dir, file 1, bytes, file 2 (name), file 2 path, bytes, table source, label
rung_env() {
  RUNG_ID=$1
  case "$1" in
    r1) RUNG_SLUG=q4ladder-r1-ista-iq3xxs; RUNG_DIR=$L/ista
        RUNG_F1=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf; RUNG_B1=15537914144
        RUNG_F2=Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf; RUNG_F2_PATH=$L/UD-IQ3_XXS/$RUNG_F2; RUNG_B2=11520258240
        RUNG_PLE=$RUNG_F2_PATH
        RUNG_SRC_LABEL="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
        RUNG_LABEL="GSQ-RCO IQ3_XXS (ISTA, unsloth IQ4_NL table via --ple)";;
    r2) RUNG_SLUG=q4ladder-r2-ud-iq3xxs; RUNG_DIR=$L/UD-IQ3_XXS
        RUNG_F1=Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf; RUNG_B1=17214963808
        RUNG_F2=Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf; RUNG_F2_PATH=$L/UD-IQ3_XXS/$RUNG_F2; RUNG_B2=11520258240
        RUNG_PLE=""
        RUNG_SRC_LABEL="unsloth/Qwen4-35B-A3B-GGUF"
        RUNG_LABEL="UD-IQ3_XXS (unsloth)";;
    r3) RUNG_SLUG=q4ladder-r3-ud-q3kxl; RUNG_DIR=$L/UD-Q3_K_XL
        RUNG_F1=Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf; RUNG_B1=19360743520
        RUNG_F2=Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf; RUNG_F2_PATH=$L/UD-Q3_K_XL/$RUNG_F2; RUNG_B2=11520258240
        RUNG_PLE=""
        RUNG_SRC_LABEL="unsloth/Qwen4-35B-A3B-GGUF"
        RUNG_LABEL="UD-Q3_K_XL (unsloth)";;
    r4) RUNG_SLUG=q4ladder-r4-ud-iq2xxs; RUNG_DIR=$L/UD-IQ2_XXS
        RUNG_F1=Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf; RUNG_B1=11876524128
        RUNG_F2=Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf; RUNG_F2_PATH=$L/UD-IQ2_XXS/$RUNG_F2; RUNG_B2=11520258240
        RUNG_PLE=""
        RUNG_SRC_LABEL="unsloth/Qwen4-35B-A3B-GGUF"
        RUNG_LABEL="UD-IQ2_XXS (unsloth)";;
    *) echo "unknown rung $1" >&2; return 1;;
  esac
  RUNG_ROWS=$NBD/rows-$RUNG_SLUG.json
  export RUNG_ID RUNG_SLUG RUNG_DIR RUNG_F1 RUNG_B1 RUNG_F2 RUNG_F2_PATH RUNG_B2 RUNG_PLE RUNG_SRC_LABEL RUNG_LABEL RUNG_ROWS
}
RUNGS="r1 r2 r3 r4"

# ---------------------------------------------------------------- PLAN (CPU only)
nl_say "PLAN (DRYRUN=${DRYRUN:-0}), rungs: $RUNGS"
nl_check_path "$BODY" "$NBD/FROZEN.sha256" "$NBD/gguf.stat" "$NBD/est-rev2.env" "$NBD/rows-cmp.json" "$NBD/q4_fit.py" "$NBD/q4_speed.py" "$NBD/q4_cell.py" "$NBD/q4_plan.py" \
  "$Q/tools/gguf_hdr.py" "$Q/tc/driver.py" "$Q/tok/tokenizer.json" "$Q/proof/tok-parity.json" "$MAIN" "$L/ista" "$L/UD-IQ3_XXS" "$L/UD-Q3_K_XL" "$L/UD-IQ2_XXS" \
  "$NBD/rows-q4ladder-r1-ista-iq3xxs.json" "$NBD/rows-q4ladder-r2-ud-iq3xxs.json" "$NBD/rows-q4ladder-r3-ud-q3kxl.json" "$NBD/rows-q4ladder-r4-ud-iq2xxs.json" "$NBD/chat-template-50383841.jinja"
nl_check_disk "$DISK_FLOOR_GB"
case "$(TZ=Europe/Paris date -d "$NOT_BEFORE_HUMAN" +%s)" in "$NOT_BEFORE_EPOCH") nl_ok "NOT_BEFORE $NOT_BEFORE_HUMAN Europe/Paris = $NOT_BEFORE_EPOCH";; *) nl_fail "NOT_BEFORE epoch mismatch";; esac
bash -n "$BODY" && nl_ok "body syntax" || nl_fail "body syntax"
( cd "$NBD" && sha256sum -c --quiet FROZEN.sha256 ) && nl_ok "frozen harness set intact (nb/FROZEN.sha256, no GGUF)" || nl_fail "frozen harness set changed"
case "$($MAIN --version 2>&1)" in *"$MAIN_PIN"*) nl_ok "qwen4 build $MAIN_PIN";; *) nl_fail "qwen4 build changed (want $MAIN_PIN)";; esac
HELP=$(CUDA_VISIBLE_DEVICES= $MAIN --help 2>&1 || true)
for want in "--ple" "--chat-template-file" "--load-mode" "--lazy-mode" "--spec-type" "--spec-draft-n-max" "--jinja" "--fit" "--cache-type-k" "--flash-attn" "--log-timestamps" "-ot"; do
  case "$HELP" in *"$want"*) :;; *) nl_fail "llama-server lacks $want";; esac
done
[ "$NL_FAIL" = 0 ] && nl_ok "llama-server lists every flag the item passes (incl. --ple)"
nl_mark plan done "PLAN checked"

# per-rung body DRYRUN (PLAN of every rung: paths, sizes, stamps, template, rows, manifest-free)
for r in $RUNGS; do
  rung_env "$r" || { nl_fail "rung table $r"; continue; }
  if [ "$r" = r1 ]; then export LLAMA_ARG_SHARD="$RUNG_PLE" LLAMA_ARG_CHAT_TEMPLATE_FILE="$NBD/chat-template-50383841.jinja"; else unset LLAMA_ARG_SHARD LLAMA_ARG_CHAT_TEMPLATE_FILE; fi
  DRYRUN=1 bash "$BODY" >> "$Q/logs/dryrun-$RUNG_SLUG.log" 2>&1
  rc=$?; unset LLAMA_ARG_SHARD LLAMA_ARG_CHAT_TEMPLATE_FILE
  if [ "$rc" = 0 ]; then nl_ok "rung $r body DRYRUN rc 0 ($(grep -o 'planned RUN: [0-9]* legs' "$Q/logs/dryrun-$RUNG_SLUG.log" | tail -1))"; else nl_fail "rung $r body DRYRUN rc=$rc (see $Q/logs/dryrun-$RUNG_SLUG.log)"; fi
done
nl_gate   # exits 0 under DRYRUN=1 before any GPU work; exits 2 on any FAIL above

# ---------------------------------------------------------------- NOT_BEFORE: no drain, no card use before the block
now_epoch=$(date +%s)
if [ "$now_epoch" -lt "$NOT_BEFORE_EPOCH" ]; then
  nl_mark gpu_load waiting "NOT_BEFORE $NOT_BEFORE_EPOCH not reached (now $now_epoch)"
  nl_say "NOT_BEFORE $NOT_BEFORE_EPOCH ($NOT_BEFORE_HUMAN Europe/Paris) not reached: exit 3 before any drain or card use"
  exit 3
fi

# ---------------------------------------------------------------- rung loop (sequential; body drains and restores Donald per rung)
trap 'h=$(curl -fsS -m 10 http://127.0.0.1:8090/health 2>/dev/null || true); nl_say "wrapper exit $?, donald health: ${h:-none}"' EXIT
rc_all=0
for r in $RUNGS; do
  rung_env "$r" || { rc_all=1; continue; }
  if [ "$r" = r1 ]; then export LLAMA_ARG_SHARD="$RUNG_PLE" LLAMA_ARG_CHAT_TEMPLATE_FILE="$NBD/chat-template-50383841.jinja"; else unset LLAMA_ARG_SHARD LLAMA_ARG_CHAT_TEMPLATE_FILE; fi
  nl_say "=== rung $r $RUNG_SLUG (ple: ${LLAMA_ARG_SHARD:-none}, tpl: ${LLAMA_ARG_CHAT_TEMPLATE_FILE:-embedded}) ==="
  nl_mark "rung-$r" running "$RUNG_SLUG"
  bash "$BODY" >> "$Q/logs/$RUNG_SLUG.log" 2>&1; rc=$?
  unset LLAMA_ARG_SHARD LLAMA_ARG_CHAT_TEMPLATE_FILE
  case "$rc" in
    0) nl_mark "rung-$r" done "legs complete"; nl_say "rung $r complete";;
    3) nl_mark "rung-$r" partial "resumable (exit 3)"; nl_say "rung $r partial: stopping here, resumable in a later block"; exit 3;;
    4) nl_mark "rung-$r" failed "HARNESS-STOP exit 4"; nl_say "HARNESS-STOP at rung $r: nothing further counted"; exit 4;;
    2) nl_mark "rung-$r" failed "preflight rc 2"; nl_say "ABORT rung $r preflight (nothing ran)"; exit 2;;
    *) nl_mark "rung-$r" failed "rc=$rc"; nl_say "rung $r FAILED rc=$rc, continuing with the next rung"; rc_all=1;;
  esac
done
[ "$rc_all" = 0 ] && nl_say "all rungs complete (readout deferred, see PREREG s8)"
exit "$rc_all"
