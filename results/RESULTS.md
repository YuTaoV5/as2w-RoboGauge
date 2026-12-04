# Formal-budget results (24 env x 700 steps)

Selection rule fixed BEFORE any score was seen: use the checkpoint at the **common iteration
8300** for all three arms (every arm has `model_8300`). `train-v5 @7200` is added as a
reference row because the previous acceptance harness reported it as **11/11 PASS**.

| arm | TOTAL | tracking | safety | quality | reference | v_err on stairs (>0 m) |
|---|---|---|---|---|---|---|
| train-v5 @8300 (17 cm baseline) | **0.571** | 0.234 | 0.532 | 0.987 | 0.871 | 0.771 |
| train-v7b @8300 (17 cm + hip_hold 12) | **0.555** | 0.209 | 0.542 | 0.984 | 0.849 | 0.739 |
| train-v9 @8300 (17 cm + two-sided root band) | **0.620** | 0.303 | 0.543 | 0.988 | 0.907 | 0.762 |
| train-v5 @7200 (**old harness called this 11/11 PASS**) | **0.138** | 0.001 | 0.520 | 0.989 | 0.931 | 0.761 |

(TOTAL = geometric mean of tracking/safety/quality/reference, per cell, then geometric mean
over the four cells; cells = flat lvl0 + stairs lvl0/lvl2/lvl4.)

## What this says

1. **The checkpoint the old harness scored 11/11 is the WORST policy on real stairs.**
   `train-v5 @7200` gets **0.138**, and on `stairs lvl2/lvl4` its `tracking` is **0.000** with
   `v_err` 0.737 / 0.786 -- it essentially does not move. The old acceptance was measured on
   flat ground (`step_height 0.000`), so it ranked a non-climbing policy as best.
2. **No arm tracks velocity on real 17 cm stairs.** On `stairs lvl2/lvl4` every arm sits at
   `v_err` 0.73-0.79, i.e. it moves at roughly a quarter of the commanded 0.30 m/s.
3. **v9 (two-sided root band) is the least bad.** TOTAL 0.620 vs 0.571 (v5) vs 0.555 (v7b),
   best reference agreement (0.907) and best flat-ground tracking (v_err 0.070).
4. **Posture is not the problem; propulsion is.** `quality` is ~0.99 for every arm
   (2.3-2.7 W/kg) and `reference` 0.85-0.93, while `tracking` is 0.00-0.30.

## Caveats

- Formal budget (24 env x 700 steps) but **single seed**, and the harness has no DR dimension.
- `friction` sits at 1.5-1.96 for every arm and cell (>1 means the demanded friction exceeds
  mu=0.25, i.e. wheel slip). It is suspiciously uniform, so treat it as **uncalibrated**.
- `stair-height 0.17` with `num_rows 5` gives `step_height = 0.17 * level / 4`, so lvl2 = 0.085 m
  and lvl4 = 0.170 m. Both are recorded per cell in `formal_summary.json`.
- The knee thresholds are hand-set for AS2-W, so these numbers are only comparable **within
  this harness**, never against RoboGauge's published scores.
