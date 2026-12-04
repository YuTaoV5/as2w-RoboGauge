"""Aggregate RoboGauge-style AS2-W cells into the hierarchical score.

RoboGauge groups metrics as Tracking / Safety / Quality and combines the groups with a
GEOMETRIC mean so a single strong group cannot mask a weak one. The aggregate over cells is
also a geometric mean, for the same reason.
"""
import json
import math
import sys


def geomean(vals):
    vs = [max(1e-6, float(v)) for v in vals]
    return math.exp(sum(math.log(v) for v in vs) / len(vs))


def main():
    path = sys.argv[1]
    rows = []
    with open(path) as fh:
        for line in fh:
            if "AS2W_GCELL" not in line:
                continue
            rows.append(json.loads(line.split("AS2W_GCELL", 1)[1].strip()))
    if not rows:
        print("no cells")
        return
    print(f"{'terrain':8s} {'lvl':>3s} {'step_h':>7s} {'TOTAL':>6s} {'track':>6s} "
          f"{'safe':>6s} {'qual':>6s} {'ref':>6s} | {'v_err':>6s} {'w_err':>6s} {'P W/kg':>7s} "
          f"{'jlim':>5s} {'att':>5s} {'tau_j':>6s} {'zmp':>6s} {'fric':>5s}")
    for r in rows:
        m = r["metrics"]
        print(f"{r['terrain']:8s} {r['level']:3d} {r['step_height']:7.3f} "
              f"{r['total']:6.3f} {r['tracking']:6.3f} {r['safety']:6.3f} {r['quality']:6.3f} "
              f"{r.get('reference', 0.0):6.3f} | "
              f"{m['track_lin']:6.3f} {m['track_ang']:6.3f} {m['power']:7.1f} "
              f"{m['joint_limit']:5.3f} {m['attitude']:5.3f} {m['torque_smooth']:6.3f} "
              f"{m['zmp_margin']:6.3f} {m['friction']:5.2f}")
    print("\nofficial-reference agreement (fraction inside per-leg p5-p95 bands):")
    for r in rows:
        ref = r.get("ref") or {}
        print(f"  {r['terrain']:7s} lvl{r['level']}  " +
              "  ".join(f"{k}={v:.3f}" for k, v in ref.items()))
    print(f"\ncells = {len(rows)}")
    print(f"AGGREGATE (geomean over cells) = {geomean([r['total'] for r in rows]):.3f}")
    for g in ("tracking", "safety", "quality"):
        print(f"  {g:8s} geomean = {geomean([r[g] for r in rows]):.3f}")
    worst = min(rows, key=lambda r: r["total"])
    print(f"worst cell: {worst['terrain']} lvl{worst['level']} "
          f"step_h={worst['step_height']:.3f} total={worst['total']:.3f}")


if __name__ == "__main__":
    main()
