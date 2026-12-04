#!/usr/bin/env bash
# AS2-W flatstep (57 obs / 16 act) RoboGauge-style gauge grid.
#
# Runs EACH CELL IN ITS OWN PROCESS. That is deliberate: the flatstep line's own
# harness (deploy package `code/scripts/one_scen.py`) also uses one process per
# scenario because re-building a second Isaac Lab env in one process is not reliable.
#
# Usage (on the L40; run from the robot_lab fork root so the task registers):
#   cd /root/robotlab-refs/robot_lab
#   bash <this_dir>/robogauge_flat_grid.sh <model_5500.pt> [out_dir] [cells]
#
# Env overrides:
#   PYTHON  default /root/as2w/preflight/isaac-python
#   ENVS    default 24     STEPS default 400 (TOTAL, includes warmup)   WARMUP default 20
#
# Example (the required minimum, 2 cells):
#   bash robogauge_flat_grid.sh /path/model_5500.pt /tmp/fg "vx vy"
#
# Output: one <cell>.json + <cell>.log per cell, then an aggregate geomean line
# `AS2W_GGRID cells=<n> aggregate_total=<g>` (same geomean-over-cells as
# robogauge_as2w.py's AGGREGATE line).
set -u

WEIGHT=${1:?usage: robogauge_flat_grid.sh <model_5500.pt> [out_dir] [cells]}
OUT=${2:-/tmp/flatstep_gauge}
CELLS=${3:-"zero vx vy wz vx_neg vy_neg wz_neg"}
PY=${PYTHON:-/root/as2w/preflight/isaac-python}
ENVS=${ENVS:-12}
STEPS=${STEPS:-200}
WARMUP=${WARMUP:-40}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GAUGE="$SCRIPT_DIR/robogauge_flat.py"

if [ ! -f "$GAUGE" ]; then
  echo "missing $GAUGE" >&2
  exit 2
fi
if [ ! -f "$WEIGHT" ]; then
  echo "missing weight: $WEIGHT" >&2
  exit 2
fi

mkdir -p "$OUT"
echo "AS2W_GGRID_START weight=$WEIGHT out=$OUT cells=$CELLS envs=$ENVS steps=$STEPS warmup=$WARMUP"
date

for c in $CELLS; do
  echo "==================== CELL $c ===================="
  "$PY" "$GAUGE" --weight "$WEIGHT" --command "$c" \
      --envs "$ENVS" --steps "$STEPS" --warmup "$WARMUP" \
      --out "$OUT/$c.json" 2>&1 | tee "$OUT/$c.log"
  rc=${PIPESTATUS[0]}
  echo "rc[$c]=$rc"
  if [ "$rc" -ne 0 ]; then
    echo "CELL $c FAILED rc=$rc (continuing; no score fabricated)" >&2
  fi
done

date
echo "==================== AGGREGATE ===================="
"$PY" - "$OUT" <<'PYEOF'
import glob
import json
import math
import sys

rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    try:
        rows.append(json.load(open(f)))
    except Exception as e:  # noqa: BLE001
        print("SKIP", f, e)
if not rows:
    print("AS2W_GGRID cells=0 aggregate_total=nan (no successful cell)")
    raise SystemExit(0)
g = math.exp(sum(math.log(max(1e-6, float(r["total"]))) for r in rows) / len(rows))
print(f"AS2W_GGRID cells={len(rows)} aggregate_total={g:.3f}")
for r in rows:
    d = r.get("diag", {})
    print(f"  {r['command']:8s} total={r['total']:.3f} T={r['tracking']:.3f} "
          f"S={r['safety']:.3f} Q={r['quality']:.3f} R={r['reference']:.3f} "
          f"meas_vx={d.get('measured_vx', float('nan')):+.3f} "
          f"meas_vy={d.get('measured_vy', float('nan')):+.3f} "
          f"meas_wz={d.get('measured_wz', float('nan')):+.3f} "
          f"tilt_p95={d.get('tilt_p95_deg', float('nan')):.2f}deg "
          f"fell={d.get('fell', '?')}")
PYEOF
echo "AS2W_GGRID_DONE"


