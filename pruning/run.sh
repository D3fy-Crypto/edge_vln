#!/usr/bin/env bash
# Full pruning experiment: splits -> channel ranking + four pruned models -> teacher cache -> healing.
# Safe to run again: finished steps are skipped.
#   EDGEVLN_DATA=/data EDGEVLN_MODEL=/ckpt/streamvln bash pruning/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DATA=${EDGEVLN_DATA:-data}; T=$DATA/trajectory_data
PRUNED=${EDGEVLN_PRUNED:-checkpoints/pruned}
[ -f "$T/R2R_healval_frozen.pt" ] || $PY pruning/make_splits.py
for b in int8:9472 iq4nl:5376 int4:4992 int2:2944; do
  d=$PRUNED/mlp_w${b#*:}_${b%:*}
  [ -f "$d/config.json" ] || $PY pruning/prune_mlp_width.py --only "${b%:*}"
done
[ -f "$T/R2R_heal_teacher_top64.pt" ] || $PY pruning/cache_teacher.py
for b in int8:9472 iq4nl:5376 int4:4992 int2:2944; do
  d=$PRUNED/mlp_w${b#*:}_${b%:*}_healed
  if [ -f "$d/config.json" ]; then echo "skip $d"; else $PY pruning/heal_lora.py --bucket "${b%:*}" --eval_every 60; fi
done
