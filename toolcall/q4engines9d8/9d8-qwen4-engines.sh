#!/bin/bash
# 9d8-qwen4-engines.sh — 3-engine Qwen4-35B-A3B showdown on one RTX 5090
# Engines: llama.cpp (72a780e6a UD-Q4_K_M) vs Strata v0.2.29 (UD-Q4_K_M trunk40 + MTP) vs Basalt v0.7.2 (NVFP4 + DFlash2/MTP)
# Legs: (1) 7-arm speed+prefill sweep, (2) 899 frozen BFCL v4 paired OpenAI toolcall, (3) 6-take Hermes Agent fix-shopcart filmed race + clips.
# Estimated card time: ~55-75 min (conservatively booked 110 min; resumable across HC windows).
# HC stops: NIGHT_STOP_HM=0610, DAY_STOP_HM=1710 (Europe/Paris).

set -euo pipefail
export TZ=Europe/Paris
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

BASE="$HOME/voxel-stage/q4engines"
H="$BASE/h"
RUN="$BASE/run-9d8"
OUT="$BASE/readout-9d8"
LOG="$HOME/idleq-9d8-qwen4-engines.log"

LLAMA_BIN="$HOME/llama.cpp-qwen4/build/bin/llama-server"
LLAMA_PIN="72a780e6a"
LLAMA_M1="$HOME/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LLAMA_M2="$HOME/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"

STRATA_ROOT="$BASE/strata-v0.2.29"
STRATA_PY="$STRATA_ROOT/control/python/bin/python3"
STRATA_EXE="$STRATA_ROOT/engine/strata"
STRATA_PACK="$HOME/models/qwen4-35b-a3b/strata-q4km/pack-trunk40"
STRATA_TRUNK="$HOME/models/qwen4-35b-a3b/strata-q4km/qwen4-35b-a3b-trunk40.gguf"
STRATA_MTP="$HOME/models/qwen4-35b-a3b/strata-q4km/mtp-rt-iq4nl"

BASALT_ROOT="$BASE/basalt-v0.7.2/basalt-v0.7.2-linux-x64"
BASALT_BIN="$BASALT_ROOT/bin/basalt"
BASALT_PY="$BASE/venv-basalt/bin/python"
BASALT_MODEL="$HOME/models/qwen4-35b-a3b/basalt/Qwen4-35B-A3B-NVFP4.basalt"

TC_PY="$HOME/toolcall-v1/.venv/bin/python"
FROZEN_IDS="$HOME/toolcall-v1/frozen/toolcall-v1/test_case_ids_to_generate.json"
RPY="$HOME/scratch/race/venv/bin/python"
GPY="$HOME/benchmark-rig/.venv/bin/python"
CHECKOUT="$HOME/.hermes/hermes-agent"
FFMPEG_BIN="$HOME/voxelbench/ffmpeg"

PORT=8288
NIGHT_STOP_HM=610
DAY_STOP_HM=1710
DRYRUN="${DRYRUN:-0}"

say() { echo "[$(date '+%F %T')] $*"; }

# One argv builder for preflight and serving: DRYRUN validates the exact flags used at run time.
set_llamacpp_args() {
  local arm="$1"
  LLAMACPP_ARGS=(
    -m "$LLAMA_M1" --host 127.0.0.1 --port "$PORT"
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
    -ngl 99 -c 65536 -ctk q8_0 -ctv q8_0 -fa on --jinja --fit off --log-timestamps
  )
  case "$arm" in
    llamacpp-base) ;;
    llamacpp-mtp) LLAMACPP_ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2) ;;
    *) say "FAIL unknown llama.cpp arm: $arm"; return 1 ;;
  esac
}

in_hc_window() {
  local hm=$((10#$(date +%H%M)))
  if [ "$hm" -ge 110 ] && [ "$hm" -lt "$NIGHT_STOP_HM" ]; then return 0; fi
  if [ "$hm" -ge 1410 ] && [ "$hm" -lt "$DAY_STOP_HM" ]; then return 0; fi
  return 1
}

check_hc_or_yield() {
  if ! in_hc_window; then
    say "OUTSIDE_HC ($(date +%H%M)) — pausing cleanly with exit 3 to resume next HC window"
    exit 3
  fi
}

# ---------------- DRYRUN / PREFLIGHT ----------------
preflight() {
  local fail=0
  for p in "$LLAMA_BIN" "$LLAMA_M1" "$LLAMA_M2" "$STRATA_PY" "$STRATA_EXE" "$STRATA_PACK/index.txt" \
           "$STRATA_TRUNK" "$STRATA_MTP/experts.bin" "$BASALT_BIN" "$BASALT_PY" "$BASALT_MODEL" \
           "$TC_PY" "$FROZEN_IDS" "$RPY" "$GPY" "$CHECKOUT/.hermes/bin/hermes" "$FFMPEG_BIN" \
           "$H/q4e_speed.py" "$H/q4e_toolcall.py" "$H/q4e_summary.py" \
           "$H/b93_take.sh" "$H/b93_gate.py" "$H/b93_recount.py" "$H/b93_render.py" "$H/PREREG.md" "$H/FROZEN.sha256"; do
    if [ ! -e "$p" ]; then
      say "FAIL missing: $p"
      fail=1
    fi
  done
  case "$($LLAMA_BIN --version 2>&1 || true)" in
    *"$LLAMA_PIN"*) say "OK llama-server $LLAMA_PIN" ;;
    *) say "FAIL llama-server version mismatch (want $LLAMA_PIN)"; fail=1 ;;
  esac
  local arm parse_out
  for arm in llamacpp-base llamacpp-mtp; do
    set_llamacpp_args "$arm"
    if parse_out=$("$LLAMA_BIN" "${LLAMACPP_ARGS[@]}" --version 2>&1); then
      say "OK llama.cpp argv parse: $arm"
    else
      say "FAIL llama.cpp argv parse: $arm: $parse_out"
      fail=1
    fi
  done
  if ! (cd "$H" && sha256sum -c FROZEN.sha256 >/dev/null 2>&1); then
    say "FAIL FROZEN.sha256 mismatch in $H"
    fail=1
  else
    say "OK FROZEN.sha256 verified"
  fi
  if ! python3 "$H/q4e_summary.py" --selftest >/dev/null; then
    say "FAIL q4e_summary.py --selftest"
    fail=1
  else
    say "OK q4e_summary.py --selftest"
  fi
  local gt g0
  gt=$(mktemp -d /tmp/q4e-gate.XXXXXX)
  cp -a "$H/seed/." "$gt/work"
  mkdir -p "$gt/o"
  g0=$("$GPY" "$H/b93_gate.py" "$gt/work" "$H/seed/tests" "$gt/o" --pytest-python "$GPY" --seed-pkg "$H/seed/shopcart" 2>&1 | head -1)
  rm -rf "$gt"
  case "$g0" in
    "GATE FAIL: 1 passed, 4 failed"*) say "OK seed gate ($g0)" ;;
    *) say "FAIL seed gate: $g0"; fail=1 ;;
  esac
  local free_gb
  free_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
  if [ "${free_gb:-0}" -lt 140 ]; then
    say "FAIL disk floor: ${free_gb} GB < 140 GB"
    fail=1
  else
    say "OK disk free: ${free_gb} GB (>= 140 GB)"
  fi
  if systemctl is-active --quiet llama-server.service; then
    say "OK Donald llama-server.service active"
  else
    say "WARN Donald llama-server.service not active"
  fi
  [ "$fail" = 0 ]
}

if [ "$DRYRUN" = "1" ]; then
  say "DRYRUN=1 preflight starting"
  preflight
  say "DRYRUN_OK"
  exit 0
fi

preflight || exit 1
check_hc_or_yield

mkdir -p "$RUN/speed" "$RUN/toolcall" "$RUN/race" "$RUN/logs" "$RUN/clips" "$OUT"

DRAINED=0
SRV_PID=""
stop_server() {
  if [ -n "${SRV_PID:-}" ]; then
    kill -TERM -- "-$SRV_PID" 2>/dev/null || kill -TERM "$SRV_PID" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$SRV_PID" 2>/dev/null || kill -KILL "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
  fi
  pkill -KILL -x basalt 2>/dev/null || true
  pkill -KILL -x strata 2>/dev/null || true
  sleep 2
}

cleanup() {
  local rc=$?
  stop_server
  if [ "$DRAINED" = 1 ]; then
    say "EXIT trap (rc=$rc): restoring Donald"
    sudo -n systemctl start llama-server.service || true
    for _ in $(seq 1 30); do
      curl -sf -m 3 http://127.0.0.1:8090/health >/dev/null && break
      sleep 2
    done
    say "Donald state: $(systemctl is-active llama-server.service || true)"
  fi
}
trap cleanup EXIT

say "draining Donald"
sudo -n systemctl stop llama-server.service
DRAINED=1
for _ in $(seq 1 30); do
  v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
  [ "${v:-99999}" -lt 1024 ] && break
  sleep 1
done
say "VRAM clear: ${v} MiB"

LAST_LOAD_S=0
start_server() {
  local kind="$1"
  local arm="$2"
  local slog="$RUN/logs/${arm}.log"
  stop_server
  local t0
  t0=$(date +%s)
  case "$kind:$arm" in
    llamacpp:llamacpp-base|llamacpp:llamacpp-mtp)
      set_llamacpp_args "$arm"
      setsid "$LLAMA_BIN" "${LLAMACPP_ARGS[@]}" >"$slog" 2>&1 </dev/null &
      SRV_PID=$!
      ;;
    strata:strata-base)
      cat > "$RUN/logs/${arm}.json" << EOF
{"exe": "$STRATA_EXE", "cwd": "$STRATA_ROOT/engine", "model_name": "qwen4-strata", "arch": "qwen4exp", "log": "$RUN/logs/${arm}-engine.log", "tokenizer": "$STRATA_PACK/tokenizer", "args": ["--pack", "$STRATA_PACK", "--native", "$STRATA_TRUNK", "--native-dense-gguf", "$STRATA_TRUNK", "--ple-gguf", "$LLAMA_M2", "--ple-io", "ram", "--kv", "int8", "--max-context", "65536", "--gpu", "0", "--spec", "2", "--suffix-draft", "0", "--prefill", "512", "--expert-cache", "auto"]}
EOF
      ( cd "$STRATA_ROOT/control" && LD_LIBRARY_PATH="$STRATA_ROOT/engine:${LD_LIBRARY_PATH:-}" PYTHONPATH="$STRATA_ROOT/control" \
        exec setsid "$STRATA_PY" -m serve.server --engine strata --config "$RUN/logs/${arm}.json" --host 127.0.0.1 --port "$PORT" --no-api-key ) \
        >"$slog" 2>&1 </dev/null &
      SRV_PID=$!
      ;;
    strata:strata-mtp)
      cat > "$RUN/logs/${arm}.json" << EOF
{"exe": "$STRATA_EXE", "cwd": "$STRATA_ROOT/engine", "model_name": "qwen4-strata", "arch": "qwen4exp", "log": "$RUN/logs/${arm}-engine.log", "tokenizer": "$STRATA_PACK/tokenizer", "args": ["--pack", "$STRATA_PACK", "--native", "$STRATA_TRUNK", "--native-dense-gguf", "$STRATA_TRUNK", "--ple-gguf", "$LLAMA_M2", "--ple-io", "ram", "--kv", "int8", "--max-context", "65536", "--gpu", "0", "--mtp", "$STRATA_MTP", "--spec", "5", "--prefill", "512", "--expert-cache", "auto"]}
EOF
      ( cd "$STRATA_ROOT/control" && LD_LIBRARY_PATH="$STRATA_ROOT/engine:${LD_LIBRARY_PATH:-}" PYTHONPATH="$STRATA_ROOT/control" \
        exec setsid "$STRATA_PY" -m serve.server --engine strata --config "$RUN/logs/${arm}.json" --host 127.0.0.1 --port "$PORT" --no-api-key ) \
        >"$slog" 2>&1 </dev/null &
      SRV_PID=$!
      ;;
    basalt:basalt-base)
      cat > "$RUN/logs/${arm}.json" << EOF
{"version": 2, "models": [{"alias": "qwen4", "model": "$BASALT_MODEL", "gpu": "0", "kv": "int8", "ple-io": "ram", "max-context": 65536, "spec": 0}], "engine": {"vram-reserve-mib": 700}, "server": {"host": "127.0.0.1", "port": $PORT}}
EOF
      ( cd "$BASALT_ROOT" && exec setsid "$BASALT_BIN" serve --config "$RUN/logs/${arm}.json" --python "$BASALT_PY" ) \
        >"$slog" 2>&1 </dev/null &
      SRV_PID=$!
      ;;
    basalt:basalt-mtp)
      cat > "$RUN/logs/${arm}.json" << EOF
{"version": 2, "models": [{"alias": "qwen4", "model": "$BASALT_MODEL", "gpu": "0", "kv": "int8", "ple-io": "ram", "max-context": 65536, "drafter": "mtp"}], "engine": {"vram-reserve-mib": 700}, "server": {"host": "127.0.0.1", "port": $PORT}}
EOF
      ( cd "$BASALT_ROOT" && exec setsid "$BASALT_BIN" serve --config "$RUN/logs/${arm}.json" --python "$BASALT_PY" ) \
        >"$slog" 2>&1 </dev/null &
      SRV_PID=$!
      ;;
    basalt:basalt-dflash2)
      cat > "$RUN/logs/${arm}.json" << EOF
{"version": 2, "models": [{"alias": "qwen4", "model": "$BASALT_MODEL", "gpu": "0", "kv": "int8", "ple-io": "ram", "max-context": 65536}], "engine": {"vram-reserve-mib": 700}, "server": {"host": "127.0.0.1", "port": $PORT}}
EOF
      ( cd "$BASALT_ROOT" && exec setsid "$BASALT_BIN" serve --config "$RUN/logs/${arm}.json" --python "$BASALT_PY" ) \
        >"$slog" 2>&1 </dev/null &
      SRV_PID=$!
      ;;
    *)
      say "FAIL unknown server $kind:$arm"; exit 1 ;;
  esac

  local ok=0
  for _ in $(seq 1 90); do
    if curl -sf -m 3 "http://127.0.0.1:$PORT/health" | grep -qE '"status": *"ok"'; then
      if [ "$kind" != "basalt" ] || curl -sf -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"loaded": *true'; then
        ok=1; break
      fi
    fi
    sleep 2
  done
  LAST_LOAD_S=$(( $(date +%s) - t0 ))
  if [ "$ok" != 1 ]; then
    say "FAIL server $arm did not become healthy in ${LAST_LOAD_S}s"
    tail -n 30 "$slog" || true
    exit 1
  fi
  say "READY $arm in ${LAST_LOAD_S}s (VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc '0-9') MiB)"
}

model_name_for() {
  case "$1" in
    llamacpp) echo "qwen4" ;;
    strata)   echo "qwen4-strata" ;;
    basalt)   echo "qwen4" ;;
  esac
}

proxy_kind_for() {
  case "$1" in
    llamacpp) echo "llama" ;;
    strata)   echo "basalt" ;;
    basalt)   echo "basalt" ;;
  esac
}

run_speed_arm() {
  local kind="$1" arm="$2"
  local outf="$RUN/speed/${arm}.json"
  if [ -f "$outf" ]; then say "SKIP speed $arm (done)"; return 0; fi
  check_hc_or_yield
  start_server "$kind" "$arm"
  python3 "$H/q4e_speed.py" --base-url "http://127.0.0.1:$PORT/v1" --model "$(model_name_for "$kind")" \
    --arm "$arm" --out "$outf" --reps 3 --max-tokens 700 --prefill-depths 16384,32768 --load-s "$LAST_LOAD_S"
  stop_server
}

run_tc_arm() {
  local kind="$1" arm="$2"
  local outf="$RUN/toolcall/${arm}.jsonl"
  local donef="$RUN/toolcall/${arm}.done"
  if [ -f "$donef" ]; then say "SKIP toolcall $arm (done)"; return 0; fi
  check_hc_or_yield
  start_server "$kind" "$arm"
  local stop_hm
  if [ "$((10#$(date +%H%M)))" -lt 1200 ]; then stop_hm="0610"; else stop_hm="1710"; fi
  "$TC_PY" "$H/q4e_toolcall.py" --base-url "http://127.0.0.1:$PORT/v1" --model "$(model_name_for "$kind")" \
    --arm "$arm" --out "$outf" --frozen-ids "$FROZEN_IDS" --max-tokens 2048 --stop-hm "$stop_hm"
  stop_server
  local nlines
  nlines=$(wc -l < "$outf" 2>/dev/null || echo 0)
  if [ "$nlines" -ge 899 ]; then
    touch "$donef"
    say "DONE toolcall $arm ($nlines/899)"
  else
    say "PARTIAL toolcall $arm ($nlines/899) — yielding for next HC window"
    exit 3
  fi
}

run_race_arm() {
  local kind="$1" arm="$2"
  local need=0
  for tk in 1 2; do
    [ -f "$RUN/race/${arm}-take${tk}/recount.json" ] || need=1
  done
  if [ "$need" = 0 ]; then say "SKIP race $arm (done)"; return 0; fi
  check_hc_or_yield
  start_server "$kind" "$arm"
  for tk in 1 2; do
    local tdir="$RUN/race/${arm}-take${tk}"
    if [ -f "$tdir/recount.json" ]; then say "SKIP race $arm take $tk"; continue; fi
    check_hc_or_yield
    rm -rf "$tdir"
    mkdir -p "$tdir/gate"
    say "RACE $arm take $tk starting"
    UPSTREAM="http://127.0.0.1:$PORT" ALIAS="$(model_name_for "$kind")" TAG="${arm}-${tk}" \
      PROMPT="$H/prompts/fix-shopcart.txt" SEEDDIR="$H/seed" WALL_S=600 CTXCFG=65536 \
      FR_PORT=8291 FR_PY="$RPY" FR_GPY="$GPY" FR_CHECKOUT="$CHECKOUT" FR_QUIET=20 \
      THINK=on ARENA=/tmp/arena9d8 bash "$H/b93_take.sh" "$tdir" >> "$RUN/logs/race-${arm}-take${tk}.log" 2>&1 || true
    if [ -d "$tdir/work" ]; then
      "$GPY" "$H/b93_gate.py" "$tdir/work" "$H/seed/tests" "$tdir/gate" \
        --pytest-python "$GPY" --seed-pkg "$H/seed/shopcart" >> "$RUN/logs/race-${arm}-take${tk}.log" 2>&1 || true
    fi
    if [ -f "$tdir/hud/hud.jsonl" ]; then
      python3 "$H/b93_recount.py" "$tdir" --json "$tdir/recount.json" >> "$RUN/logs/race-${arm}-take${tk}.log" 2>&1 || true
    fi
  done
  stop_server
}

# ==================== LEG 1: 7-ARM SPEED + PREFILL SWEEP ====================
say "=== LEG 1: SPEED + PREFILL SWEEP ==="
run_speed_arm llamacpp llamacpp-base
run_speed_arm llamacpp llamacpp-mtp
run_speed_arm strata   strata-base
run_speed_arm strata   strata-mtp
run_speed_arm basalt   basalt-base
run_speed_arm basalt   basalt-mtp
run_speed_arm basalt   basalt-dflash2

# ==================== LEG 2: 899 PAIRED BFCL v4 TOOLCALL ====================
say "=== LEG 2: 899 PAIRED BFCL v4 TOOLCALL ==="
run_tc_arm llamacpp llamacpp-mtp
run_tc_arm strata   strata-mtp
run_tc_arm basalt   basalt-dflash2

# ==================== LEG 3: HERMES AGENT RACE ====================
say "=== LEG 3: REAL HERMES AGENT RACE (fix-shopcart) ==="
run_race_arm llamacpp llamacpp-mtp
run_race_arm strata   strata-mtp
run_race_arm basalt   basalt-dflash2

# ==================== SUMMARY + CLIPS ====================
say "=== SUMMARY + CLIPS ==="
python3 "$H/q4e_summary.py" --run-dir "$RUN" --out-dir "$OUT"
cat "$OUT/readout.md"

if [ -x "$RPY" ] && [ -x "$FFMPEG_BIN" ]; then
  if [ -f "$RUN/race/llamacpp-mtp-take1/rec/events-a.jsonl" ] && [ -f "$RUN/race/basalt-dflash2-take1/rec/events-a.jsonl" ]; then
    "$RPY" "$H/b93_render.py" race "$RUN/clips/race-llama-vs-basalt.mp4" \
      --left "$RUN/race/llamacpp-mtp-take1" --right "$RUN/race/basalt-dflash2-take1" \
      --left-label "llama.cpp 72a780e6a  ·  UD-Q4_K_M + MTP" \
      --right-label "Basalt v0.7.2  ·  NVFP4 + DFlash 2" \
      --ffmpeg "$FFMPEG_BIN" || say "WARN render llama-vs-basalt failed"
  fi
  if [ -f "$RUN/race/strata-mtp-take1/rec/events-a.jsonl" ] && [ -f "$RUN/race/basalt-dflash2-take1/rec/events-a.jsonl" ]; then
    "$RPY" "$H/b93_render.py" race "$RUN/clips/race-strata-vs-basalt.mp4" \
      --left "$RUN/race/strata-mtp-take1" --right "$RUN/race/basalt-dflash2-take1" \
      --left-label "Strata v0.2.29  ·  UD-Q4_K_M + MTP" \
      --right-label "Basalt v0.7.2  ·  NVFP4 + DFlash 2" \
      --ffmpeg "$FFMPEG_BIN" || say "WARN render strata-vs-basalt failed"
  fi
fi

say "9D8_COMPLETE"
