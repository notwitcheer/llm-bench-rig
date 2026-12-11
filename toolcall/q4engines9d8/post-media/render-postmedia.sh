#!/usr/bin/env bash
set -euo pipefail
R="$HOME/scratch/race/venv/bin/python"
P="$HOME/voxel-stage/q4engines/post-media"
RUN="$HOME/voxel-stage/q4engines/run-9d8"
FF="$HOME/voxelbench/ffmpeg"
mkdir -p "$P/clips" "$P/stills/llama-basalt" "$P/stills/strata-basalt"
TITLE="Qwen4-35B-A3B: Hermes Agent engine race on one RTX 5090"
SUB="same fix-shopcart prompt and tests. llama.cpp/Strata UD-Q4_K_M, Basalt NVFP4. recorded takes aligned at prompt submit."
FOOT="tests 5/5, untouched. final tokens + full-take averages from the independent SSE recount."
"$R" "$P/b93_render.py" race "$P/clips/race-llama-vs-basalt-raw.mp4" \
  --left "$RUN/race/llamacpp-mtp-take1" --right "$RUN/race/basalt-dflash2-take1" \
  --left-label "llama.cpp 72a780e6a  ·  UD-Q4_K_M + MTP" \
  --right-label "Basalt v0.7.2  ·  NVFP4 + DFlash 2" \
  --title "$TITLE" --subtitle "$SUB" --footer "$FOOT" \
  --spark-max 1000 --pre-s 0 --stills "$P/stills/llama-basalt" --ffmpeg "$FF"
"$R" "$P/b93_render.py" race "$P/clips/race-strata-vs-basalt-raw.mp4" \
  --left "$RUN/race/strata-mtp-take1" --right "$RUN/race/basalt-dflash2-take1" \
  --left-label "Strata v0.2.29  ·  UD-Q4_K_M + MTP" \
  --right-label "Basalt v0.7.2  ·  NVFP4 + DFlash 2" \
  --title "$TITLE" --subtitle "$SUB" --footer "$FOOT" \
  --spark-max 1000 --pre-s 0 --stills "$P/stills/strata-basalt" --ffmpeg "$FF"
for pair in llama strata; do
  if [ "$pair" = llama ]; then other=basalt; else other=basalt; fi
  raw="$P/clips/race-$pair-vs-$other-raw.mp4"
  last="$P/clips/race-$pair-vs-$other-last.png"
  final="$P/clips/race-$pair-vs-$other-final.mp4"
  "$FF" -nostdin -hide_banner -loglevel error -y -sseof -0.04 -i "$raw" -frames:v 1 "$last" </dev/null
  "$FF" -nostdin -hide_banner -loglevel error -y \
    -loop 1 -framerate 25 -t 3 -i "$last" -i "$raw" \
    -filter_complex "[0:v]setsar=1[a];[1:v]setsar=1[b];[a][b]concat=n=2:v=1:a=0[v]" \
    -map "[v]" -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart "$final" </dev/null
  "$FF" -nostdin -hide_banner -loglevel error -y -ss 0.5 -i "$final" -frames:v 1 "$P/stills/$pair-$other-cold-0p5.png" </dev/null
  "$FF" -nostdin -hide_banner -loglevel error -y -ss 3.3 -i "$final" -frames:v 1 "$P/stills/$pair-$other-cut-3p3.png" </dev/null
  "$FF" -nostdin -hide_banner -loglevel error -y -ss 12 -i "$final" -frames:v 1 "$P/stills/$pair-$other-mid-12.png" </dev/null
done
sha256sum "$P"/b93_render.py "$P"/clips/*-final.mp4
ls -lh "$P"/clips/*-final.mp4
echo Q4E_POST_MEDIA_DONE
