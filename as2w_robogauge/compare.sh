#!/usr/bin/env bash
# Cross-arm comparison at the FORMAL budget (24 env x 700 steps).
#
# Selection rule, fixed before looking at any score: use the checkpoint at the COMMON
# iteration 8300 for all three arms (every arm has model_8300). No cherry-picking by score.
# v5/model_7200 is added as a reference row because it is the checkpoint the OLD acceptance
# harness reported as 11/11 -- it links the old metric to the new one.
set -uo pipefail
cd /root/as2w
O=/root/gpufree-data/as2w-him-official-20261204
OUT="$O/compare"; mkdir -p "$OUT"
ENVS=24; STEPS=700

run_arm () {           # $1=arm dir  $2=weight  $3=tag
  local arm="$1" w="$2" tag="$3"
  local jl="$OUT/cells_$tag.jsonl"
  : > "$jl"
  for T in flat stairs; do
    case "$T" in flat) LVLS="0";; *) LVLS="0 2 4";; esac
    for L in $LVLS; do
      echo "  $tag $T lvl$L" >&2
      timeout 2400 ./preflight/isaac-python him_official/robogauge_as2w.py \
        --snapshot "$O/$arm" --weight "$w" --terrain "$T" --level "$L" \
        --envs "$ENVS" --steps "$STEPS" --stair-height 0.17 2>/dev/null \
        | grep -a 'AS2W_GCELL' >> "$jl" || true
    done
  done
  echo "$tag cells=$(grep -ac AS2W_GCELL "$jl" 2>/dev/null)" >&2
}

run_arm train-v5  model_8300.pt "v5_8300"
run_arm train-v7b model_8300.pt "v7b_8300"
run_arm train-v9  model_8300.pt "v9_8300"
run_arm train-v5  model_7200.pt "v5_7200_ref"

echo "ALL DONE" >&2
