#!/bin/bash
# build-remaining.sh (9b0): CPU only, idempotent. Pulls the task images not yet BUILT, 3 at a time under nice.
# Refuses to start under 160 GB free on /, and checks the floor before EACH pull (stops between builds). Updates image_status.json after each build.
set -uo pipefail
F=$HOME/flagship/tb2; LOG=$F/build/remaining.log; mkdir -p "$F/build"
free_gb() { df --output=avail -BG / | tail -1 | tr -dc 0-9; }
FLOOR=160
[ "$(free_gb)" -ge $FLOOR ] || { echo "refuse: $(free_gb) GB free < $FLOOR" | tee -a "$LOG"; exit 2; }
todo=$(/usr/bin/python3 -c "
import json
for r in json.load(open('$F/image_status.json')):
    if r['status']!='BUILT': print(r['task'], r['image'])")
[ -n "$todo" ] || { echo "nothing to build" | tee -a "$LOG"; exit 0; }
one() {
  local t=$1 img=$2
  if [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -lt 160 ]; then echo "$(date +%T) STOP before $t (under 160 GB)" >> "$LOG"; return 0; fi
  if nice -n 10 docker pull "$img" >/dev/null 2>&1; then st=BUILT; else st=NOT; fi
  sz=0; [ $st = BUILT ] && sz=$(docker image inspect "$img" --format '{{.Size}}' 2>/dev/null || echo 0)
  (
    flock 8
    /usr/bin/python3 - "$F/image_status.json" "$t" "$st" "$sz" <<'PY'
import json,sys
p,t,st,sz=sys.argv[1:5]; rows=json.load(open(p))
for r in rows:
    if r["task"]==t: r["status"]=st; r["image_bytes"]=int(sz)
import os
tmp=p+".tmp"; json.dump(rows,open(tmp,"w"),indent=1); os.replace(tmp,p)   # atomic: tb2_next.py reads this file between takes
PY
  ) 8>"$F/image_status.lock"
  echo "$(date +%T) $t $st $sz" >> "$LOG"
}
export -f one free_gb; export F LOG
printf '%s\n' "$todo" | xargs -P 3 -L 1 bash -c 'one "$0" "$1"'
echo "$(date +%T) done free=$(free_gb)G" >> "$LOG"
