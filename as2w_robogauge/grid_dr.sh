#!/usr/bin/env bash
# RoboGauge-style AS2-W evaluation grid WITH the DR dimension.
#
# One process per cell: Isaac Lab cannot build two environments in one process, which is why
# this is a shell loop and not a Python loop.
#
#   cells = terrain {flat, stairs} x level {0, 4} x DR {off, 0, 1, 2}
#
# `--dr` cannot select an intensity level because this codebase has no DR intensity knob
# (only the boolean `cfg.randomize`).  A DR value K is therefore an independent DR
# REALISATION: randomize=True with cfg.seed = 1000 + K.  `off` is randomize=False, i.e. what
# the old robogauge_as2w.py hardcoded.  See robogauge_dr.py's docstring for the exact knobs.
#
# Every cell appends one AS2W_GCELL JSON line carrying terrain, level, level_requested,
# config-formula step_height, MEASURED step_height from the generator, the DR seed and the
# enabled DR events -- so no score can be quoted without its DR and terrain provenance.
#
# Budget per cell: 8 env x 200 steps (4 s rollout) by default.  The 17 cm up-down course is
# ~4.7 m and the command is 0.30 m/s, so a 4 s cell only reaches the foot of the FIRST riser
# (root advances ~0.62 m of the 0.8 m to the ascent start, front wheels then stall on it);
# the JSON records course_progress / local_x_max / n_terminations so coverage is not implied.
#
# ENVS=8 is deliberate: the terrain generator has 8 columns, and Isaac Lab gives env i the
# column arange(n)//(n/8), so n>8 stacks several robots on the SAME spawn origin.  DR-off
# copies move in lockstep and hide it, but DR-on copies have different masses/gains and can
# interpenetrate.  Every cell records n_unique_env_origins / min_env_origin_distance, and the
# evaluator prints AS2W_DR_WARN if envs overlap.
#
# Usage:
#   bash him_official/robogauge_grid_dr.sh <snapshot-dir> [weight] [envs] [steps]
# Optional env-var overrides (used to run a subset without editing the file):
#   TERRAINS="flat stairs"  LEVELS="0 4"  DRS="off 0 1 2"  OUTD=...
#
# Example full grid:
#   bash him_official/robogauge_grid_dr.sh \
#     /root/gpufree-data/as2w-him-official-20261204/train-v9 model_8300.pt 8 200
# Subset used for verification:
#   TERRAINS="flat stairs" LEVELS="0 4" DRS="off 0" \
#     bash him_official/robogauge_grid_dr.sh .../train-v9 model_8300.pt 8 200
set -uo pipefail
cd /root/as2w
SNAP="${1:?snapshot dir}"
W="${2:-best.pt}"
ENVS="${3:-8}"
STEPS="${4:-200}"
OUTD="${OUTD:-/root/gpufree-data/as2w-him-official-20261204}"
TERRAINS="${TERRAINS:-flat stairs}"
LEVELS="${LEVELS:-0 4}"
DRS="${DRS:-off 0 1 2}"
STAIR_HEIGHT="${STAIR_HEIGHT:-0.17}"
# Pinned across DR settings so --dr changes the robot/sensor randomisation only, never the
# stair geometry.  0 = the generator seed robogauge_as2w.py used.
TERRAIN_SEED="${TERRAIN_SEED:-0}"
RAW="$OUTD/robogauge_dr_cells.jsonl"
LOGD="$OUTD/robogauge_dr_logs"
GRIDLOG="$OUTD/robogauge_dr_grid.log"
mkdir -p "$OUTD" "$LOGD"
: > "$RAW"
: > "$GRIDLOG"

run_cell () {          # $1=terrain $2=level $3=dr
  local t="$1" l="$2" d="$3"
  local log="$LOGD/${t}_lvl${l}_dr${d}.log"
  local t0
  t0=$(date +%s)
  echo "--- $t level $l dr $d  (-> ${log##*/})" | tee -a "$GRIDLOG" >&2
  timeout 900 ./preflight/isaac-python him_official/robogauge_dr.py \
    --snapshot "$SNAP" --weight "$W" --terrain "$t" --level "$l" --dr "$d" \
    --envs "$ENVS" --steps "$STEPS" --stair-height "$STAIR_HEIGHT" \
    --terrain-seed "$TERRAIN_SEED" \
    > "$log" 2>&1 || true
  echo "    took $(( $(date +%s) - t0 )) s" | tee -a "$GRIDLOG" >&2
  if ! grep -aq 'AS2W_GCELL' "$log"; then
    echo "DR_GRID_FAILED $t level $l dr $d (no AS2W_GCELL; see $log)" | tee -a "$GRIDLOG" >&2
    return
  fi
  grep -a 'AS2W_GCELL' "$log" | head -1 >> "$RAW"
  grep -a 'AS2W_DR_WARN\|AS2W_DR_NOTE' "$log" | tee -a "$GRIDLOG" >&2 || true
}

for T in $TERRAINS; do
  for L in $LEVELS; do
    for D in $DRS; do
      run_cell "$T" "$L" "$D"
    done
  done
done

echo "cells captured: $(grep -ac AS2W_GCELL "$RAW")" | tee -a "$GRIDLOG" >&2
FAILED=$(grep -ac DR_GRID_FAILED "$GRIDLOG" 2>/dev/null || true)
echo "cells failed:   ${FAILED:-0}" | tee -a "$GRIDLOG" >&2

# Per-DR and per-cell summary.  Uses system python3 (report parsing needs no Isaac).
python3 - "$RAW" <<'PY'
import json
import math
import sys

rows = []
with open(sys.argv[1]) as fh:
    for line in fh:
        if "AS2W_GCELL" in line:
            rows.append(json.loads(line.split("AS2W_GCELL", 1)[1].strip()))
if not rows:
    print("no cells")
    raise SystemExit(0)
print(f"{'terrain':8s} {'lvl':>3s} {'req':>3s} {'nom_h':>7s} {'meas_h':>7s} "
      f"{'meas_min':>8s} {'meas_max':>8s} {'dr':>4s} "
      f"{'seed':>5s} {'TOTAL':>6s} {'track':>6s} {'safe':>6s} {'qual':>6s} {'ref':>6s} "
      f"{'prog':>6s} {'terms':>5s} {'norig':>5s}")
for r in rows:
    meas = r.get("step_height_measured")
    prog = r.get("course_progress")
    print(f"{r['terrain']:8s} {r['level']:3d} {r.get('level_requested', -1):3d} "
          f"{r['step_height']:7.3f} "
          f"{('%.3f' % meas) if meas is not None else '    n/a':>7s} "
          f"{('%.3f' % r['step_height_measured_min']) if meas is not None else '     n/a':>8s} "
          f"{('%.3f' % r['step_height_measured_max']) if meas is not None else '     n/a':>8s} "
          f"{str(r['dr']):>4s} {r['cfg_seed']:5d} {r['total']:6.3f} {r['tracking']:6.3f} "
          f"{r['safety']:6.3f} {r['quality']:6.3f} {r.get('reference', 0.0):6.3f} "
          f"{('%.3f' % prog) if prog is not None else '   n/a':>6s} "
          f"{r.get('n_terminations', -1):5d} {r.get('n_unique_env_origins', -1):5d}")


def geo(vals):
    vals = [max(1e-6, float(v)) for v in vals]
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


print("\naggregate by DR setting (geomean of per-cell totals):")
for key in sorted({str(r["dr"]) for r in rows}):
    sub = [r for r in rows if str(r["dr"]) == key]
    print(f"  dr={key:>4s}  cells={len(sub)}  geomean_total={geo([r['total'] for r in sub]):.3f}  "
          f"track={geo([r['tracking'] for r in sub]):.3f}  "
          f"safe={geo([r['safety'] for r in sub]):.3f}  "
          f"qual={geo([r['quality'] for r in sub]):.3f}")
PY

# Reuse the existing report script (read-only; it keys off terrain/level/step_height/metrics).
if [ -f him_official/robogauge_report.py ]; then
  echo "--- robogauge_report.py" | tee -a "$GRIDLOG" >&2
  ./preflight/isaac-python him_official/robogauge_report.py "$RAW" 2>&1 | tee -a "$GRIDLOG"
fi
