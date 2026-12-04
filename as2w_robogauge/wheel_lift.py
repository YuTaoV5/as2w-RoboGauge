"""#1 step 1: how high does the policy actually LIFT each wheel at the 17 cm riser?

Only stair-column envs are used (the plane column is excluded -- last time env 0 was the plane
column and it made the policy look like it climbed).

Geometry: wheel radius r = 0.086 m, riser h = 0.17 m ~ 2r. A driven wheel cannot roll over a
step taller than ~r, so it must be LIFTED. Pure-rolling bound says the minimum useful lift is
h - r ~ 8.4 cm; the official run measures front 6.4-6.9 cm / rear 4.1-4.8 cm plus torque for the
last couple of cm. If our max lift is far below that, "cannot climb" is explained by lift.
"""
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
O = "/root/gpufree-data/as2w-him-official-20261204"

# course geometry (env-local: spawn at x=0 is 0.5*platform inside the block)
PLATFORM, NSTEP, DEPTH, HSTEP, LANDING = 1.6, 4, 0.36, 0.17, 1.0
X0 = 0.5 * PLATFORM
R_WHEEL = 0.086


def tread_top(x):
    """Top surface height of the course at env-local x."""
    if x < X0:
        return 0.0
    for k in range(1, NSTEP + 1):
        if x < X0 + k * DEPTH:
            return k * HSTEP
    if x < X0 + NSTEP * DEPTH + LANDING:
        return NSTEP * HSTEP
    for k in range(1, NSTEP + 1):
        if x < X0 + NSTEP * DEPTH + LANDING + k * DEPTH:
            return (NSTEP - k) * HSTEP
    return 0.0


def riser_xs():
    out = []
    for k in range(1, NSTEP + 1):
        out.append(X0 + (k - 1) * DEPTH)
    return out


def main():
    import numpy as np
    import torch
    from official_environment import OfficialCfg, OfficialEnv, OFFICIAL_ROOT_Z, tensor
    from inference import load_policy

    cfg = OfficialCfg(him=True, rough=False, randomize=False, seed=0, stair_proportion=1.0,
                      stair_steps=NSTEP, stair_height=HSTEP)
    cfg.scene.num_envs = 12
    cfg.scene.env_spacing = 6.0
    cfg.scene.robot.spawn.asset_path = ASSET
    cfg.configure_terrain()
    env = OfficialEnv(cfg)
    env.reference_q = None
    env.reference_height = OFFICIAL_ROOT_Z
    env.progress = 1.0
    gen = cfg.scene.terrain.terrain_generator
    lvl = gen.num_rows - 1
    env.terrain.terrain_levels[:] = lvl
    env.terrain.env_origins[:] = env.terrain.terrain_origins[lvl, env.terrain.terrain_types]
    pol = load_policy(env, Path(O) / "train-v9/model_8300.pt")

    stairs = env._stair_envs()
    sel = torch.nonzero(stairs).flatten()
    print(f"step_height={HSTEP * lvl / max(1, gen.num_rows - 1):.3f} m  level={lvl}  "
          f"stair envs={len(sel)}/{env.num_envs}")

    cmd = torch.tensor([0.30, 0.0, 0.0], device=env.device)
    env.exercise = cmd
    env.reset()
    env.command[:] = cmd
    obs = env._get_observations()

    lifts = {leg: [] for leg in ("FL", "FR", "RL", "RR")}
    lift_at_riser = {leg: [] for leg in ("FL", "FR", "RL", "RR")}
    root_above = []
    with torch.inference_mode():
        for _ in range(600):
            obs, _r, _t, _to, _ = env.step(pol(obs))
            d = env.robot.data
            P = torch.as_tensor(d.root_pos_w.torch if hasattr(d.root_pos_w, "torch")
                                else d.root_pos_w)
            BL = torch.as_tensor(d.body_link_pos_w.torch if hasattr(d.body_link_pos_w, "torch")
                                 else d.body_link_pos_w)
            org = env.terrain.env_origins
            for e in sel.tolist():
                ox, oz = float(org[e, 0]), float(org[e, 2])
                rootx = float(P[e, 0] - ox)
                root_above.append(float(P[e, 2]) - oz - tread_top(rootx))
                for i, leg in enumerate(("FL", "FR", "RL", "RR")):
                    b = env.wheel_bodies[i]
                    wx = float(BL[e, b, 0] - ox)
                    wz = float(BL[e, b, 2]) - oz
                    lift = wz - tread_top(wx)          # wheel-centre height over its own tread
                    lifts[leg].append(lift)
                    if any(abs(wx - rx) < 0.06 for rx in riser_xs()):
                        lift_at_riser[leg].append(lift)
    env.close()

    ra = np.array(root_above)
    print(f"\nroot height above local ground: p5={np.percentile(ra,5):.3f} "
          f"p50={np.percentile(ra,50):.3f} p95={np.percentile(ra,95):.3f} "
          f"(rest value should be ~0.42)")
    print("\nwheel-centre lift above its own tread [m]:")
    print(f"{'leg':4s} {'n':>6s} {'p50':>7s} {'p95':>7s} {'max':>7s} | at-riser n / p95 / max"
          f"   | needed >= {HSTEP - R_WHEEL:.3f}")
    for leg in ("FL", "FR", "RL", "RR"):
        c = np.array(lifts[leg])
        r = np.array(lift_at_riser[leg])
        if len(r):
            rs = f"{len(r):5d} / {np.percentile(r,95):.3f} / {r.max():.3f}"
        else:
            rs = "  (never within 6 cm of a riser)"
        print(f"{leg:4s} {len(c):6d} {np.percentile(c,50):7.3f} {np.percentile(c,95):7.3f} "
              f"{c.max():7.3f} | {rs}")
    print(f"\nresting wheel-centre height on flat ground = r = {R_WHEEL:.3f} m")
    print(f"pure-rolling max step ~ r; needed lift for h=0.17 is h-r = {HSTEP - R_WHEEL:.3f} m")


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
