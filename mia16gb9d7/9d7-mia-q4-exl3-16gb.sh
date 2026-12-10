#!/bin/bash
# SERVES: replication
# 9d7: Mia-AiLab Qwen4-35B-A3B-EXL3-16GB replication on one RTX 5090, ExLlamaV3 dev 7664d484 + transformers 5.27.0 (predecessors: 9d4 HARNESS at startup on master 1a572759; 9d6 HARNESS at short_text on missing transformers after startup passed at 17850 MiB), direct runner (no server, no listening socket).
# NOT_BEFORE: 2026-12-08 14:10 Europe/Paris = epoch 1796735400 (block start). Computed live from the human date and checked against the pinned epoch.
# Before NOT_BEFORE the item exits 3 after the CPU checks (preflight, admission, plan, tests, tensor-key check, chat-template check), before any Donald drain or card use.
# Resumable: legs with a finished json are skipped; exit 3 = remaining legs run in a later HC block.
# DRYRUN=1: preflight + CPU checks, then exit 0 before any GPU work.
# Donald is drained only for the GPU leg and restored only if it was active before the drain.
# The deadline is night-lib's nl_deadline_epoch (NL_HARD_STOP_EPOCH from the queue runner).
# Frozen set (runner, analysis, tests, PREREG) is checked by FROZEN.sha256; this item is outside it and pins those hashes.
set -u
NL_TAG=9d7-mia-q4-exl3-16gb
. /home/witcheer/night-lib.sh

S=/home/witcheer/voxel-stage/mia16gb
MODEL=$S/models/Qwen4-35B-A3B-EXL3-16GB-7bcdef5
SRC=$S/src/exllamav3-dev
PY=$S/venv-exl3-dev/bin/python
RD=$S/runner-9d7
RUN=$S/run-9d7
MANIFEST=${MANIFEST_OVERRIDE:-$RUN/manifest.json}
EXL3_DEV_SHA=7664d484e0f44d15c65bf1b89259649b185ebd4c
TRANSFORMERS_VER=5.27.0
RUNNER_SHA=da23d49666e7f40fd216afe18fbdc08b6cc5a628981297cb8df3fdda1b1b5a87
ANALYSIS_SHA=c309e8d97b23430efe992fcd305765623b60909cca4eac622bb358d2037fbdbd
TESTS_SHA=6e941ff38312e2403f30c3eec939d06b59c54fc01834f54e6ac113b4284bce7d
API_TESTS_SHA=a6c8a014eec911add93bc0d0386cf3eb960d1d2709fbe379213af37b71cba9bf
EXPECT_SHARDS=13
DISK_FLOOR_GB=140
NOT_BEFORE_HUMAN="2026-12-08 14:10"
NOT_BEFORE_PIN=1796735400

mkdir -p "$RUN" "$RUN/tmp"
[ -f "$MANIFEST" ] || nl_manifest_init preflight admit plan analysis_tests api_tests tensor_keys chat_template gpu_load legs readout donald

# ---- preflight (CPU) ----
nl_check_path "$MODEL/config.json" "$MODEL/model.safetensors.index.json" "$PY" "$SRC/.git" "$RD/runner.py" "$RD/analysis.py" "$RD/test_analysis.py" "$RD/test_runner_api.py" "$RD/PREREG.md" "$RD/FROZEN.sha256"
nl_check_disk "$DISK_FLOOR_GB"
shards=$(ls "$MODEL"/model-*.safetensors 2>/dev/null | wc -l)
[ "$shards" = "$EXPECT_SHARDS" ] && nl_ok "shards $shards" || nl_fail "shards $shards, want $EXPECT_SHARDS"
got=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo none)
[ "$got" = "$EXL3_DEV_SHA" ] && nl_ok "exllamav3 dev checkout $got" || nl_fail "exllamav3 HEAD $got != pinned dev $EXL3_DEV_SHA"
got_tf=$(CUDA_VISIBLE_DEVICES= "$PY" -c "import transformers; print(transformers.__version__)" 2>/dev/null || echo missing)
[ "$got_tf" = "$TRANSFORMERS_VER" ] && nl_ok "transformers $got_tf" || nl_fail "transformers $got_tf != pinned $TRANSFORMERS_VER"
pin_now=$(TZ=Europe/Paris date -d "$NOT_BEFORE_HUMAN" +%s)
[ "$pin_now" = "$NOT_BEFORE_PIN" ] && nl_ok "NOT_BEFORE $pin_now = $NOT_BEFORE_HUMAN Europe/Paris" || nl_fail "NOT_BEFORE computed $pin_now != pinned $NOT_BEFORE_PIN"
got=$(sha256sum "$RD/runner.py" | cut -d' ' -f1)
[ "$got" = "$RUNNER_SHA" ] && nl_ok "runner.py pinned" || nl_fail "runner.py sha256 $got != pinned"
got=$(sha256sum "$RD/analysis.py" | cut -d' ' -f1)
[ "$got" = "$ANALYSIS_SHA" ] && nl_ok "analysis.py pinned" || nl_fail "analysis.py sha256 $got != pinned"
got=$(sha256sum "$RD/test_analysis.py" | cut -d' ' -f1)
[ "$got" = "$TESTS_SHA" ] && nl_ok "test_analysis.py pinned" || nl_fail "test_analysis.py sha256 $got != pinned"
got=$(sha256sum "$RD/test_runner_api.py" | cut -d' ' -f1)
[ "$got" = "$API_TESTS_SHA" ] && nl_ok "test_runner_api.py pinned" || nl_fail "test_runner_api.py sha256 $got != pinned"
(cd "$RD" && sha256sum -c FROZEN.sha256 >"$RUN/frozen-check.log" 2>&1) && nl_ok "frozen set (FROZEN.sha256) intact" || nl_fail "frozen set mismatch (see $RUN/frozen-check.log)"
if [ "$NL_FAIL" != 0 ]; then nl_mark preflight failed preflight; nl_say "ABORT: preflight failed, nothing will run"; exit 2; fi
nl_mark preflight done "shards=$shards disk_floor=${DISK_FLOOR_GB}G dev=$EXL3_DEV_SHA transformers=$got_tf"

# ---- CPU admission + plan + synthetic readout tests + API tests + tensor-key + chat-template check (no GPU, CUDA hidden) ----
if CUDA_VISIBLE_DEVICES= timeout 900 "$PY" "$RD/runner.py" --admit --model-dir "$MODEL" --out "$RUN" >>"$RUN/admit.log" 2>&1; then
  nl_mark admit done "config admission ok"; nl_ok "config admission"
else
  nl_mark admit failed "config admission failed"; nl_fail "config admission (see $RUN/admit.log)"
fi
if "$PY" "$RD/runner.py" --plan --model-dir "$MODEL" --out "$RUN" >>"$RUN/plan.log" 2>&1; then
  nl_mark plan done "plan written"; nl_ok "plan"
else
  nl_mark plan failed "plan"; nl_fail "plan"
fi
if (cd "$RD" && CUDA_VISIBLE_DEVICES= TMPDIR="$RUN/tmp" timeout 300 "$PY" test_analysis.py >"$RUN/analysis-tests.log" 2>&1); then
  nl_mark analysis_tests done "synthetic readout tests"; nl_ok "synthetic readout tests"
else
  nl_mark analysis_tests failed "synthetic readout tests"; nl_fail "synthetic readout tests (see $RUN/analysis-tests.log)"
fi
if (cd "$RD" && CUDA_VISIBLE_DEVICES= TMPDIR="$RUN/tmp" timeout 300 "$PY" test_runner_api.py >"$RUN/api-tests.log" 2>&1); then
  nl_mark api_tests done "CPU API + tensor-key rule tests"; nl_ok "CPU API + tensor-key rule tests"
else
  nl_mark api_tests failed "CPU API + tensor-key rule tests"; nl_fail "CPU API tests (see $RUN/api-tests.log)"
fi
if CUDA_VISIBLE_DEVICES= TMPDIR="$RUN/tmp" timeout 900 "$PY" "$RD/runner.py" --tensor-keys --model-dir "$MODEL" --out "$RUN" >>"$RUN/tensor-keys.log" 2>&1; then
  nl_mark tensor_keys done "tensor-key preflight PASS (tensor_keys.json)"; nl_ok "CPU tensor-key preflight"
else
  nl_mark tensor_keys failed "tensor-key preflight FAIL (tensor_keys.json)"; nl_fail "CPU tensor-key preflight (see $RUN/tensor-keys.log)"
fi
if CUDA_VISIBLE_DEVICES= TMPDIR="$RUN/tmp" timeout 300 "$PY" "$RD/runner.py" --chat-template --model-dir "$MODEL" --out "$RUN" >>"$RUN/chat-template.log" 2>&1; then
  nl_mark chat_template done "unmocked hf_chat_template PASS (chat_template.json)"; nl_ok "CPU chat-template preflight"
else
  nl_mark chat_template failed "unmocked hf_chat_template FAIL (chat_template.json)"; nl_fail "CPU chat-template preflight (see $RUN/chat-template.log)"
fi
if [ "$NL_FAIL" != 0 ]; then nl_say "ABORT: CPU checks failed"; exit 2; fi

nl_gate   # exits 0 under DRYRUN=1 before any GPU work

# ---- NOT_BEFORE gate: exit 3 before any Donald drain or card use until the block start ----
now_epoch=$(date +%s)
if [ "$now_epoch" -lt "$NOT_BEFORE_PIN" ]; then
  nl_mark gpu_load waiting "NOT_BEFORE $NOT_BEFORE_PIN ($NOT_BEFORE_HUMAN Europe/Paris) not reached, now $now_epoch"
  nl_say "NOT_BEFORE $NOT_BEFORE_PIN ($NOT_BEFORE_HUMAN Europe/Paris) not reached: exit 3 before Donald drain or card use"
  exit 3
fi

# ---- GPU leg: drain Donald ONLY if it is active now; restore only what we stopped ----
DONALD_WAS=$(systemctl is-active llama-server.service 2>/dev/null || echo unknown)
donald_restore() {
  if [ "$DONALD_WAS" = active ]; then
    nl_donald_restore
  else
    nl_say "Donald was $DONALD_WAS before this run: not started by this item"
  fi
  h=$(curl -fsS -m 10 http://127.0.0.1:8090/health 2>/dev/null || true)
  case "$h" in *ok*|*OK*) nl_mark donald done "health ok after run";; *) nl_mark donald note "no health ok on 8090 after run (state was $DONALD_WAS)";; esac
}
trap donald_restore EXIT
if [ "$DONALD_WAS" = active ]; then nl_donald_stop; fi

used=99999
for i in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  [ "${used:-99999}" -lt 1024 ] && break
  sleep 5
done
if [ "${used:-99999}" -ge 1024 ]; then
  nl_mark gpu_load failed "card not drained: ${used} MiB used"; nl_fail "card not drained"; exit 2
fi
nl_mark gpu_load started "card ${used} MiB used at start"

DEADLINE=$(nl_deadline_epoch)
"$PY" "$RD/runner.py" --run --model-dir "$MODEL" --out "$RUN" --deadline-epoch "$DEADLINE" >>"$RUN/run.log" 2>&1
rc=$?
if [ "$rc" = 0 ] || [ "$rc" = 3 ]; then
  "$PY" "$RD/analysis.py" --out "$RUN" >>"$RUN/readout.log" 2>&1 && nl_mark readout done "readout written" || nl_mark readout failed "analysis rc=$?"
fi
if [ "$rc" = 3 ]; then
  nl_mark legs partial "remaining legs for a later HC block"
  nl_say "PARTIAL: remaining legs run in a later block (exit 3)"
  exit 3
fi
[ "$rc" = 0 ] && nl_mark legs done "all legs recorded" || nl_mark legs failed "runner rc=$rc"
exit "$rc"
