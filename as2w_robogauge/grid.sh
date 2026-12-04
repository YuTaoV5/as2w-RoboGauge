#!/usr/bin/env bash
# RoboGauge-style AS2-W evaluation grid: one process per cell (Isaac Lab forbids two envs).
# Usage: bash him_official/robogauge_grid.sh <snapshot> <weight> [envs] [steps]
set -uo pipefail
cd /root/as2w
SNAP="${1:?snapshot dir}"
W="${2:-best.pt}"
ENVS="${3:-24}"
STEPS="${4:-700}"
OUTD=/root/gpufree-data/as2w-him-official-20261204
RAW="$OUTD/robogauge_cells.jsonl"
: > "$RAW"
for T in flat stairs; do
  for L in 0 2 4; do
    echo "--- $T level $L" >&2
    timeout 1800 ./preflight/isaac-python him_official/robogauge_as2w.py \
      --snapshot "$SNAP" --weight "$W" --terrain "$T" --level "$L" \
      --envs "$ENVS" --steps "$STEPS" --stair-height 0.17 2>/dev/null \
      | grep -a 'AS2W_GCELL' >> "$RAW" || true
  done
done
echo "cells captured: $(grep -ac AS2W_GCELL "$RAW")" >&2
./preflight/isaac-python him_official/robogauge_report.py "$RAW"
