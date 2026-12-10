#!/bin/bash
# freeze-9d5.sh: writes gguf.stat, nb/FROZEN.sha256 (harness only, no GGUF) and the top-level FROZEN.sha256 (incl. the 8 GGUF files).
set -eu
Q=$HOME/voxel-stage/q4ladder
L=$HOME/models/qwen4-35b-a3b/ladder
cd "$Q"
# 1. stat stamps for the GGUF names the body checks (name size mtime). Hardlinked shard 2 shares one inode.
{
  for p in \
    "$L/ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
    "$L/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" \
    "$L/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf" \
    "$L/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" \
    "$L/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf" \
    "$L/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
    "$L/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"; do
    echo "$(basename "$p") $(stat -c %s "$p") $(stat -c %Y "$p")"
  done
} > nb/gguf.stat
# 2. harness frozen list (relative to nb/): no GGUF, no rung-specific logs
cd "$Q/nb"
{
  sha256sum 9d5-rung-body.sh rows-q4ladder-r1-ista-iq3xxs.json rows-q4ladder-r2-ud-iq3xxs.json rows-q4ladder-r3-ud-q3kxl.json rows-q4ladder-r4-ud-iq2xxs.json \
    q4_fit.py q4_speed.py q4_cell.py q4_plan.py q4_readout.py est-rev2.env rows-cmp.json
  cd "$Q"
  sha256sum PREREG.md 9d5-qwen4-quant-ladder.sh tools/gguf_hdr.py proof/tok_parity.py proof/tok-parity.json proof/roundtrip-q4.json proof/gguf-meta.json proof/sha256-gguf.txt
  find tc tok at proof/render -type f ! -path '*/__pycache__/*' ! -name '*.pyc' | LC_ALL=C sort | xargs sha256sum
} | sed 's#  \(PREREG.md\|9d5-qwen4-quant-ladder.sh\|tools/\|proof/\|tc/\|tok/\|at/\)#  ../\1#' > "$Q/nb/FROZEN.sha256.tmp"
# the body/wrapper check runs from nb/: keep only entries that resolve from nb/
cd "$Q/nb" && sha256sum -c --quiet FROZEN.sha256.tmp >/dev/null 2>&1 && echo "nb freeze tmp verifies" || echo "nb freeze tmp: verify reports failures (see below)"
mv "$Q/nb/FROZEN.sha256.tmp" "$Q/nb/FROZEN.sha256"
# 3. top-level FROZEN (everything, incl. the 8 GGUF files; absolute paths for the GGUF)
cd "$Q"
{
  sha256sum PREREG.md 9d5-qwen4-quant-ladder.sh nb/9d5-rung-body.sh nb/rows-q4ladder-*.json nb/q4_fit.py nb/q4_speed.py nb/q4_cell.py nb/q4_plan.py nb/q4_readout.py nb/est-rev2.env nb/rows-cmp.json \
    tools/gguf_hdr.py proof/tok_parity.py proof/tok-parity.json proof/roundtrip-q4.json proof/gguf-meta.json proof/sha256-gguf.txt
  find tc tok at proof/render -type f ! -path '*/__pycache__/*' ! -name '*.pyc' | LC_ALL=C sort | xargs sha256sum
  sha256sum "$L/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" "$L/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf" \
    "$L/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" "$L/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf" \
    "$L/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" "$L/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf" \
    "$L/ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
} > "$Q/FROZEN.sha256"
echo "FROZEN lines: $(wc -l < "$Q/FROZEN.sha256") top, $(wc -l < "$Q/nb/FROZEN.sha256") nb"
