# Formal-budget results (24 env x 700 steps)

**Two measurement revisions are superseded below — read this section first.**

1. The first published table used a **broken `friction` metric** (it read 1.5–1.96 on every cell,
   flooring the friction sub-score to 0 everywhere) and the wrong scene friction coefficient
   (`WHEEL_MU = 0.25`; the measured friction cone saturates at 0.500). That version is kept in
   git history only and must not be compared against anything below.
2. The `friction` metric is now a **slip ratio** at the contact patch
   (`|v_slip.xy| / max(|v_hub.xy| + |ω|R, 0.05)`, q95 over loaded wheels, R = 0.086 m), and its
   knee was recalibrated (`best 0.10`, `worse 1.00`). Consequently **`safety` and `total` are not
   comparable to the old numbers** — only within this table.

## Current table (valid)

Selection rule fixed BEFORE any score was seen: use the checkpoint at the **common iteration
8300** for all three arms (every arm has `model_8300`). `train-v5 @7200` is added as a reference
row because the previous acceptance harness reported it as **11/11 PASS**.

| arm | TOTAL | tracking | safety | quality | reference | friction | v_err |
|---|---|---|---|---|---|---|---|
| train-v5 @8300 (17 cm baseline) | 0.599 | 0.234 | 0.641 | 0.987 | 0.871 | 0.59 | 0.482 |
| train-v7b @8300 (17 cm + hip_hold 12) | 0.582 | 0.209 | 0.656 | 0.984 | 0.849 | 0.58 | 0.442 |
| **train-v9 @8300 (17 cm + two-sided root band)** | **0.641** | **0.303** | 0.623 | 0.988 | **0.907** | 0.70 | 0.426 |
| **train-v5 @7200 (old harness called this 11/11 PASS)** | **0.143** | **0.001** | 0.591 | 0.989 | 0.931 | 0.72 | 0.434 |

(TOTAL = geometric mean of tracking/safety/quality/reference per cell, then geometric mean over
the four cells; cells = flat lvl0 + stairs lvl0/lvl2/lvl4.)

## What this says — unchanged by the metric revision

1. **The checkpoint the old harness scored 11/11 is the WORST policy on real stairs.**
   `train-v5 @7200` gets **0.143**, and on `stairs lvl2/lvl4` its `tracking` is **0.000**
   (`v_err` 0.737 / 0.786) — it does not move. The old acceptance was measured on flat ground
   (`step_height 0.000`), which is exactly the failure mode this evaluator records per cell.
2. **No arm tracks velocity on real 17 cm stairs**; every arm sits at `v_err` 0.43–0.48 averaged
   over all cells, and 0.73–0.79 on the stair cells specifically.
3. **v9 (two-sided root band) is still the least bad** and has the best reference agreement.
4. **The gap is propulsion, not posture or power.** `quality` ≈ 0.99 for every arm and
   `reference` 0.85–0.93, while `tracking` is 0.00–0.30.

## Root cause of (2), measured separately

Wheel-centre lift above its own tread on stair-only envs (`wheel_lift.py`, 10 stair envs,
600 steps): p50 **0.086–0.098 m**, max **0.102–0.110 m**. Resting height is `r = 0.086 m`, so the
policy lifts a wheel **at most ~2 cm** — while crossing a 17 cm riser needs `h − r ≈ 8.4 cm`
(and the official run lifts front 6.4–6.9 cm / rear 4.1–4.8 cm, then rolls up the last bit).
So the wheels essentially never leave the tread, and `h ≈ 2r` makes the riser uncrossable by
rolling alone.

## Caveats

- Formal budget (24 env x 700 steps) but **single seed**, no DR dimension in this table.
- The slip-ratio metric is a **relative safety signal, not a calibrated friction coefficient**:
  PhysX reports the "normal" as world-vertical even on riser edges, and the contact point on a
  riser is often the edge, not the wheel bottom, so stair slip (~0.76) is likely biased high.
- `step_height = 0.17 * level / 4`, i.e. lvl2 = 0.085 m, lvl4 = 0.170 m — recorded per cell in
  `formal_summary2.json`.
- Knee thresholds are hand-set for AS2-W, so scores are comparable **only within this harness**,
  never against RoboGauge's published numbers. Once the second backend (flatstep, 57 obs / 16 act,
  legs kp55/kd2) lands, scores are also **not** comparable across backends, because the gains and
  contract differ.
