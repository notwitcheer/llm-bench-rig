#!/bin/bash
# chain.sh (nogpu): bake the 49 qualifying tasks, copy the ladder task set, run the CPU proof. writes CHAIN-DONE or CHAIN-FAILED.
L=$HOME/flagship/tb2-ladder; rm -f "$L/CHAIN-DONE" "$L/CHAIN-FAILED"
BAKE_P=2 bash "$L/bake/bake.sh" --qualifying || { echo "bake rc=$?" > "$L/CHAIN-FAILED"; exit 1; }
Q=$(python3 -c "import json;print(' '.join(json.load(open('$HOME/flagship/tb2/runs/9b0-status.json'))['qualifying']))")
python3 "$L/harness/make_tasks.py" "$HOME/flagship/tb2" "$L" $Q > "$L/make_tasks.log" 2>&1 || { echo "make_tasks failed" > "$L/CHAIN-FAILED"; exit 1; }
bash "$L/proof.sh" > "$L/proof.log" 2>&1
python3 -c "import json,sys;sys.exit(0 if json.load(open('$L/proof/proof-result.json')).get('pass') else 1)" && date -Is > "$L/CHAIN-DONE" || { echo "proof failed: $(cat $L/proof/proof-result.json 2>/dev/null)" > "$L/CHAIN-FAILED"; exit 1; }
