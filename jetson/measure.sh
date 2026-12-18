#!/usr/bin/env bash
# Measure latency, power and memory on the Jetson by replaying recorded episodes.
#
#   DRIVER=.../streamvln-driver MODEL=...iq4nl.gguf MMPROJ=...gguf HEAD=...latte.bin DATASET=... \
#       bash jetson/measure.sh baseline|pruning|reuse|pruning_reuse|random_reuse|edgevln|idle
#
# Run `idle` first. Results go to $OUT/<configuration>; an existing folder is never overwritten.
# DATASET is the replay set (manifest.json, <episode>/NNNN.png and NNNN.depth).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-results_jetson}; PORT=${PORT:-5801}; NGL=${NGL:-99}; PY=${PY:-python3}
cfg=${1:?configuration name}; o=$OUT/$cfg
PRUNE=(--prune --vox-size 0.25 --prune-k 4 --prune-theta 0.05)
case $cfg in
  idle|baseline) flags=() ;;
  pruning)       flags=("${PRUNE[@]}") ;;
  reuse)         flags=(--embd-cache) ;;
  pruning_reuse) flags=("${PRUNE[@]}" --embd-cache) ;;
  random_reuse)  flags=("${PRUNE[@]}" --prune-random --rand-seed 12345 --embd-cache) ;;
  edgevln)       flags=("${PRUNE[@]}" --embd-cache --goalrank "${HEAD:?}" --goalrank-layer 22,28 --goalrank-log "$o/rank.csv") ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
[ ! -e "$o" ] || { echo "$o already exists"; exit 1; }
mkdir -p "$o/frames"
pids=()
cleanup() { tegrastats --stop >/dev/null 2>&1 || true; kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT
tegrastats --interval 100 --logfile "$o/tegrastats.log" & pids+=($!)
$PY "$HERE/power_logger.py" "$o/volt.csv" & pids+=($!)
if [ "$cfg" = idle ]; then sleep 60; echo "idle power recorded in $o"; exit 0; fi
"${DRIVER:?}" --model "${MODEL:?}" --mmproj "${MMPROJ:?}" --serve "$PORT" --serve-dir "$o/frames" \
    --ngl "$NGL" --threads 6 "${flags[@]}" > "$o/driver.err" 2>&1 &
srv=$!; pids+=($srv)
until grep -q listening "$o/driver.err"; do kill -0 $srv 2>/dev/null || { tail "$o/driver.err"; exit 1; }; sleep 2; done
$PY "$HERE/replay.py" "${DATASET:?}" "$o/latency.csv" "http://127.0.0.1:$PORT/eval_vln" --depth
cleanup; trap - EXIT; rm -rf "$o/frames"
$PY "$HERE/summarize.py" "$o" --idle "$OUT/idle" --manifest "$DATASET/manifest.json" | tee "$o/summary.txt"
