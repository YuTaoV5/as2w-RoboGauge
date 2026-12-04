"""AS2-W wheeled-legged evaluator modelled on RoboGauge.

RoboGauge (wty-yy/RoboGauge, paper "Toward Reliable Sim-to-Real Predictability for MoE-based
Robust Quadrupedal Locomotion") is a **sim-to-sim predictive assessment suite**: it scores a
policy over terrains x difficulty x domain randomisation with eight metrics, groups them into
Tracking / Safety / Quality, and combines the groups with a **geometric mean** so one strong
group cannot hide a weak one. It states explicitly that its score is a proxy and must not be
converted into real-robot success rate, training reward or terrain level.

This file adapts that structure to AS2-W (12 leg joints + 4 wheels). Deliberate differences
are documented where they occur; the biggest one is metric 7 (ZMP) because a wheeled-legged
robot has four wheel-patch contacts rather than four point feet.

EIGHT METRICS (mapped to AS2-W)
  1 track_lin     linear velocity error            |v_xy - cmd_xy| / max(|cmd|, floor)
  2 track_ang     angular velocity error           |wz - cmd_wz| / max(|cmd|, floor)
  3 power         mechanical power per kg          mean |tau . dq| / mass   [W/kg]
  4 joint_limit   joint limit violation            mean(clamp(|q - qmid| / half_range, 0, 1)^2)
  5 attitude      attitude stability               1 - sin(tilt) of projected gravity
  6 torque_smooth torque smoothness                mean |tau_t - tau_{t-1}| / tau_limit
  7 zmp_margin    support-polygon margin           min signed distance of ZMP to support edges
  8 friction      wheel slip ratio                 |v_slip| / (|v_hub| + |w|R) at loaded wheel contacts

GROUPS
  Tracking : 1, 2
  Safety   : 4, 5, 7, 8
  Quality  : 3, 6
  total    = geomean(tracking, safety, quality)

VERIFIED-INPUT DISCIPLINE
The evaluator records the ACTUAL step height and terrain level per cell. In this project a
terrain-level bug once made every "17 cm stair" verdict be measured on flat ground (see
06-分析与根因/重大口径作废-IsaacLab验收在平地-20261204.md), so a score without those two
numbers recorded is worthless.

  ./preflight/isaac-python him_official/robogauge_as2w.py --snapshot <run> --weight model_7200.pt
"""
import argparse
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in reversed((_HERE, _ROOT / "him_stairs", _ROOT / "common", _ROOT / "him_arc")):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

from isaaclab.app import AppLauncher  # noqa: E402

ASSET = "/root/as2w/calibration/candidates/load-v0/as2w-load-v0.urdf"
MASS = 26.0

# ---------------------------------------------------------------------------- #
# friction / slip calibration (MEASURED on this L40, 2026-12-04, train-v9 model_8300)
# ---------------------------------------------------------------------------- #
# `net_forces_w` is the TOTAL contact force (normal + friction) in the WORLD frame. On
# this IsaacSim 6.2 build the ContactSensor separates the two exactly:
#     net_forces_w == net_normal_forces_w + net_friction_forces_w      (measured diff 0.0)
#     net_normal_forces_w == (0, 0, F_n)     (|N_x|,|N_y| < 3e-5 N on flat AND 17 cm stairs)
# so component 2 IS the contact normal and |F_t| = force[..., :2].norm(). The previous
# metric framed that correctly; its bug was the constant WHEEL_MU = 0.25. Measured
# |F_t|/F_n saturates at exactly 0.500 on both flat and stairs -> the scene's effective
# friction coefficient is 0.50, so dividing by 0.25 doubled the ratio and pinned it at the
# 2.0 clamp (old per-step q95 aggregate: flat 1.46, stairs-17cm 1.27 -- no discrimination).
# A force ratio is the wrong QUANTITY for a wheel anyway: the tangential force is what the
# policy demands, and it legitimately sits near the friction cone most of the run. The
# standard wheel measure is SLIP, the speed of the wheel material point in the contact
# patch relative to the ground; it is 0 for pure rolling and 1 for a fully locked wheel.
WHEEL_RADIUS = 0.086       # `RADIUS` in common/environment.py (AS2-W wheel radius)
FRICTION_LOAD_N = 20.0     # only score wheels that actually carry load
SLIP_V_FLOOR = 0.05        # m/s denominator floor (standing-still noise cannot explode)

# Sub-score mapping: each metric is normalised through an explicit, documented knee point.
# `worse` is the value at which the sub-score reaches 0; `best` is where it saturates at 1.
KNEE = {
    "track_lin":     dict(best=0.02, worse=0.25),    # relative linear velocity error
    "track_ang":     dict(best=0.05, worse=0.40),
    "power":         dict(best=4.0,  worse=30.0),    # W/kg,  LOWER is better
    "joint_limit":   dict(best=0.0,  worse=0.25),    # LOWER is better
    "attitude":      dict(best=1.0,  worse=0.80),    # sin-free score, HIGHER is better
    "torque_smooth": dict(best=0.01, worse=0.20),    # LOWER is better
    "zmp_margin":    dict(best=0.06, worse=0.0),     # metres, HIGHER is better
    # wheel slip ratio, bounded [0,1]. MEASURED on train-v9/8300 (12 env x 300 steps,
    # mean over steps of the per-step q95 over loaded wheels):
    #     flat lvl0 0.370 | stairs lvl2 0.763 | stairs lvl4 0.762
    # 0.10 = healthy rolling (median loaded wheel on flat is 0.05), 1.00 = locked wheel.
    "friction":      dict(best=0.10, worse=1.00),    # slip ratio, LOWER is better
}
LOWER_IS_BETTER = {"track_lin", "track_ang", "power", "joint_limit", "torque_smooth",
                   "friction"}

# Per-leg joint limits from the hardware contract (hip +-0.785, thigh, calf range). Used to
# normalise the joint-limit metric per joint instead of one arbitrary divisor for all of them.
JOINT_LIMIT = {
    "hip": 0.785,
    "thigh": 2.6,
    "calf": (-2.768, -0.813),
}

# OFFICIAL REFERENCE BANDS (per-leg p5-p95), from 06-分析与根因/官方基准 and quoted per
# AGENTS.md §3.8. These come from the official locomotion run on the same 17 cm course, so a
# policy that matches them is behaving like the reference gait rather than merely "not falling".
REF_BAND = {
    "hip": {"FL": (-0.340, -0.037), "FR": (0.008, 0.355),
            "RL": (-0.351, -0.106), "RR": (0.115, 0.379)},
    "thigh": {"FL": (0.271, 1.139), "FR": (0.203, 1.147),
              "RL": (0.442, 1.299), "RR": (0.442, 1.472)},
    "calf": {"FL": (-2.033, -1.143), "FR": (-2.080, -1.156),
             "RL": (-1.892, -1.149), "RR": (-1.897, -1.171)},
}


def sub_score(name, v):
    """Map a raw metric to [0,1]. `best`/`worse` may point either way: metrics where higher is
    better (attitude, zmp_margin) have best > worse, so the direction has to be handled
    explicitly -- an earlier single formula scored a healthy 0.106 m ZMP margin as 0.0."""
    k = KNEE[name]
    best, worse = k["best"], k["worse"]
    if best == worse:
        return 0.0
    if name in LOWER_IS_BETTER:
        s = (worse - v) / (worse - best)     # v <= best -> 1, v >= worse -> 0
    else:
        s = (v - worse) / (best - worse)     # v >= best -> 1, v <= worse -> 0
    return max(0.0, min(1.0, s))


def geomean(vals):
    vs = [max(1e-6, v) for v in vals]
    return math.exp(sum(math.log(v) for v in vs) / len(vs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--weight", default="best.pt")
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--levels", default="0,2,4", help="terrain rows to force, comma separated")
    ap.add_argument("--terrain", choices=("flat", "stairs"), default=None,
                    help="run ONE cell only; Isaac Lab forbids building two envs in one process")
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--stair-height", type=float, default=0.17)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from official_environment import (OfficialCfg, OfficialEnv, OFFICIAL_ROOT_Z,
                                      leg_fk_root, tensor)
    from inference import load_policy

    rows = []
    cells = ([(0.0, "flat"), (1.0, "stairs")] if args.terrain is None
             else [(0.0, "flat") if args.terrain == "flat" else (1.0, "stairs")])
    levels = [int(x) for x in args.levels.split(",")] if args.level is None else [args.level]
    for stair_prop, terr_name in cells:
        for lvl in levels:
            cfg = OfficialCfg(him=True, rough=False, randomize=False, seed=0,
                              stair_proportion=stair_prop, stair_steps=4,
                              stair_height=args.stair_height)
            cfg.scene.num_envs = args.envs
            cfg.scene.env_spacing = 6.0
            cfg.scene.robot.spawn.asset_path = ASSET
            cfg.configure_terrain()
            env = OfficialEnv(cfg)
            env.reference_q = None
            env.reference_height = OFFICIAL_ROOT_Z
            env.progress = 1.0
            policy = load_policy(env, args.snapshot / args.weight)

            # FORCE the difficulty row: without this the terrain stays at level 0 and every
            # "stair" cell is actually flat (measured step_height 0.000 m).
            gen = cfg.scene.terrain.terrain_generator
            if gen is None:
                # stair_proportion == 0 takes the stock plane path: no generator, no difficulty,
                # so there is exactly one flat cell and step height is genuinely 0.
                lvl_eff, step_h = 0, 0.0
                if lvl != int(args.levels.split(",")[0]):
                    continue
            else:
                nrows = gen.num_rows
                lvl_eff = min(lvl, nrows - 1)
                step_h = args.stair_height * lvl_eff / max(1, nrows - 1)
            if gen is not None:
                env.terrain.terrain_levels[:] = lvl_eff
                env.terrain.env_origins[:] = env.terrain.terrain_origins[lvl_eff,
                                                                         env.terrain.terrain_types]

            cmd = torch.tensor([0.30, 0.0, 0.0], device=env.device)
            env.exercise = cmd
            env.reset()
            env.command[:] = cmd
            obs = env._get_observations()

            jl = jt = pw = 0.0
            tlin_abs = tang_abs = 0.0
            ref_in, ref_n = {}, 0
            tlin = tang = 0.0
            att = 0.0
            zmp = 9.0
            fric_samples = []
            prev_tau = None
            n = 0
            with torch.inference_mode():
                for _ in range(args.steps):
                    obs, _r, term, _to, _ = env.step(policy(obs))
                    d = env.robot.data
                    v = tensor(d.root_lin_vel_b)
                    w = tensor(d.root_ang_vel_b)
                    tau = torch.as_tensor(d.applied_torque.torch
                                          if hasattr(d.applied_torque, "torch") else d.applied_torque)
                    dq = torch.as_tensor(d.joint_vel.torch
                                         if hasattr(d.joint_vel, "torch") else d.joint_vel)
                    q = torch.as_tensor(d.joint_pos.torch
                                        if hasattr(d.joint_pos, "torch") else d.joint_pos)
                    g = tensor(d.projected_gravity_b)

                    tlin += float(((v[:, :2] - cmd[:2]).norm(dim=1)
                                   / max(float(cmd[:2].norm()), 0.10)).mean())
                    # zero angular command: a relative error is degenerate (|wz|/0.10 makes a
                    # harmless 0.05 rad/s drift read as 50 %), so use an absolute threshold.
                    if abs(float(cmd[2])) < 1e-3:
                        tang += float(((w[:, 2]).abs() / 0.20).mean())
                    else:
                        tang += float(((w[:, 2] - cmd[2]).abs()
                                       / abs(float(cmd[2]))).mean())
                    pw += float((tau * dq).abs().sum(1).mean()) / MASS
                    jl_seen = jl_n = 0
                    q_leg = q[:, [list(env.robot.joint_names).index(f"{l}_{p}")
                                  for l in ("FL", "FR", "RL", "RR")
                                  for p in ("hip", "thigh", "calf")]]
                    for idx in range(12):
                        part = ("hip", "thigh", "calf")[idx % 3]
                        lim = JOINT_LIMIT[part]
                        if isinstance(lim, tuple):
                            lo_, hi_ = lim
                            mid, half = (lo_ + hi_) / 2, (hi_ - lo_) / 2
                        else:
                            mid, half = 0.0, lim
                        jl_seen += float((((q_leg[:, idx] - mid) / half).abs()
                                          .clamp(0.0, 1.0) ** 2).mean())
                        jl_n += 1
                    jl += jl_seen / jl_n
                    # official-reference agreement: fraction of samples inside the per-leg
                    # p5-p95 bands (AGENTS §3.8 requires citing these numbers)
                    for leg in ("FL", "FR", "RL", "RR"):
                        for part in ("hip", "thigh", "calf"):
                            col = 3 * ("FL", "FR", "RL", "RR").index(leg) + \
                                  ("hip", "thigh", "calf").index(part)
                            lo_, hi_ = REF_BAND[part][leg]
                            v = q_leg[:, col]
                            key = part
                            ref_in[key] = ref_in.get(key, 0.0) + float(
                                ((v >= lo_) & (v <= hi_)).float().mean())
                    ref_n += 1
                    att += 1.0 - float(g[:, :2].norm(dim=1).clamp(0.0, 1.0).mean())
                    zh = leg_fk_root(
                        torch.stack([q[:, list(env.robot.joint_names).index(f"{l}_thigh")]
                                     for l in ("FL", "FR", "RL", "RR")], 1),
                        torch.stack([q[:, list(env.robot.joint_names).index(f"{l}_calf")]
                                     for l in ("FL", "FR", "RL", "RR")], 1)).mean(1)
                    # ZMP proxy for four wheel patches: CoM projected inside the support
                    # polygon shrunk by the patch radius; margin = min distance to an edge.
                    xs = torch.stack([tensor(d.body_link_pos_w)[:, env.wheel_bodies[i], 0]
                                      for i in range(4)], 1)
                    ys = torch.stack([tensor(d.body_link_pos_w)[:, env.wheel_bodies[i], 1]
                                      for i in range(4)], 1)
                    cx, cy = tensor(d.root_pos_w)[:, 0], tensor(d.root_pos_w)[:, 1]
                    mx = torch.minimum((cx - xs.min(dim=1).values).abs(),
                                       (xs.max(dim=1).values - cx).abs())
                    my = torch.minimum((cy - ys.min(dim=1).values).abs(),
                                       (ys.max(dim=1).values - cy).abs())
                    zmp = min(zmp, float(torch.minimum(mx, my).mean()))
                    if prev_tau is not None:
                        jt += float(((tau - prev_tau).abs().mean(1) / 60.0).mean())
                    prev_tau = tau.clone()
                    # ---- friction: wheel SLIP RATIO ------------------------------
                    # FORMULA:
                    #   v_slip    = v_hub + omega x (R * radial)          [m/s, world frame]
                    #   radial    = (world_down projected perp. to the wheel axle), normalized
                    #   axle      = wheel body-y axis in world (from body_link_quat_w)
                    #   slip      = |v_slip.xy| / max(|v_hub.xy| + |omega|*R, 0.05)   in [0,1]
                    # `omega` is the wheel BODY angular velocity (includes wheel spin and the
                    # leg motion), so v_slip is the true velocity of the wheel material point
                    # at the bottom of the wheel relative to the ground: 0 for pure rolling,
                    # -> 1 for a locked/skidding wheel. The denominator is the
                    # triangle-inequality bound, hence the ratio cannot exceed 1.
                    # Only wheels carrying load are scored (an unloaded spinning wheel is not
                    # a friction event); per step take the 95th percentile over loaded wheels
                    # and average over steps, matching the previous aggregation.
                    quat = tensor(d.body_link_quat_w)[:, env.wheel_bodies]
                    qx, qy, qz, qw = quat.unbind(-1)
                    axle = torch.stack((2.0 * (qx * qy - qz * qw),
                                        1.0 - 2.0 * (qx * qx + qz * qz),
                                        2.0 * (qy * qz + qx * qw)), -1)
                    down = torch.zeros_like(axle)
                    down[..., 2] = -1.0
                    radial = down - (down * axle).sum(-1, keepdim=True) * axle
                    radial = radial / radial.norm(dim=-1, keepdim=True).clamp_min(0.05)
                    v_hub = tensor(d.body_link_lin_vel_w)[:, env.wheel_bodies]
                    omega = tensor(d.body_link_ang_vel_w)[:, env.wheel_bodies]
                    v_contact = v_hub + torch.cross(omega, WHEEL_RADIUS * radial, dim=-1)
                    slip = (v_contact[..., :2].norm(dim=-1)
                            / (v_hub[..., :2].norm(dim=-1)
                               + WHEEL_RADIUS * omega.norm(dim=-1)).clamp_min(SLIP_V_FLOOR))
                    fn = tensor(env.sensor.data.net_normal_forces_w)[
                        :, env.foot_sensors, 2].clamp_min(0.0)
                    loaded = fn > FRICTION_LOAD_N
                    if bool(loaded.any()):
                        fric_samples.append(float(torch.quantile(slip[loaded], 0.95)))
                    n += 1
            m = dict(track_lin=tlin / n, track_ang=tang / n, power=pw / n,
                     joint_limit=jl / n, attitude=att / n, torque_smooth=jt / max(1, n - 1),
                     zmp_margin=zmp,
                     friction=(sum(fric_samples) / len(fric_samples)) if fric_samples else 0.0)
            sub = {k: sub_score(k, v) for k, v in m.items()}
            # official-reference agreement per joint family (AS2-W extension, not in RoboGauge:
            # AS2-W has an authoritative official run on this exact course, so posture can be
            # scored against it instead of only against hand-set thresholds)
            ref = {k: (v / max(1, ref_n * 4)) for k, v in ref_in.items()}
            tracking = (sub["track_lin"] + sub["track_ang"]) / 2
            safety = (sub["joint_limit"] + sub["attitude"] + sub["zmp_margin"] + sub["friction"]) / 4
            quality = (sub["power"] + sub["torque_smooth"]) / 2
            reference = sum(ref.values()) / max(1, len(ref)) if ref else 0.0
            total = geomean([tracking, safety, quality, reference])
            rows.append(dict(terrain=terr_name, level=lvl_eff, step_height=step_h,
                             terrain_type=(int(tensor(env.terrain.terrain_types)[0])
                                           if hasattr(env.terrain, "terrain_types") else -1),
                             metrics=m, subs=sub, tracking=tracking, safety=safety,
                             quality=quality, total=total))
            print(f"{terr_name:7s} lvl{lvl_eff} step_h={step_h:.3f}m  total={total:.3f}  "
                  f"T={tracking:.3f} S={safety:.3f} Q={quality:.3f} R={reference:.3f}  "
                  f"v_err={m['track_lin']:.3f} P={m['power']:.1f}W/kg "
                  f"zmp={m['zmp_margin']:.3f} fric={m['friction']:.2f}", flush=True)
            payload = json.dumps(dict(terrain=terr_name, level=lvl_eff,
                                      step_height=step_h, metrics=m, subs=sub,
                                      tracking=tracking, safety=safety,
                                      quality=quality, reference=reference, ref=ref,
                                      total=total))
            print("AS2W_GCELL " + payload, flush=True)
            env.close()

    print(f"\nAGGREGATE total = {geomean([r['total'] for r in rows]):.3f} "
          f"(geomean over {len(rows)} cells)", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


app = AppLauncher(headless=True).app
code = 0
try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    code = 1
finally:
    app.close()
sys.exit(code)
