"""1) WHY can't the policy move on 17 cm stairs?

Records, per policy step on stairs lvl4 for env 0: x, vx, and each wheel's height above the
local tread. If wheels never lift, the riser is a geometric wall: with wheel radius r = 0.086 m
a driven wheel can climb at most ~r by rolling, so a 0.17 m riser CANNOT be rolled over -- it
must be lifted. The official run lifts the front wheel 6.4-6.9 cm (and 4.1-4.8 cm rear), which
plus torque on the last couple of cm is what gets it over.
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
LEG_ORDER = [f"{l}_{p}" for l in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf")]


def main():
    import numpy as np
    import torch
    from official_environment import (OfficialCfg, OfficialEnv, OFFICIAL_ROOT_Z, tensor)
    from inference import load_policy

    cfg = OfficialCfg(him=True, rough=False, randomize=False, seed=0, stair_proportion=1.0,
                      stair_steps=4, stair_height=0.17)
    cfg.scene.num_envs = 8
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
    cmd = torch.tensor([0.30, 0.0, 0.0], device=env.device)
    env.exercise = cmd
    env.reset()
    env.command[:] = cmd
    obs = env._get_observations()
    print(f"step_height={0.17 * lvl / max(1, gen.num_rows - 1):.3f} m  terrain_level={lvl}")

    ev = 0
    xs, vxs, lifts = [], [], []
    all_x, all_vx = [], []
    with torch.inference_mode():
        for i in range(700):
            obs, _r, _t, _to, _ = env.step(pol(obs))
            d = env.robot.data
            P = torch.as_tensor(d.root_pos_w.torch if hasattr(d.root_pos_w, "torch")
                                else d.root_pos_w)
            org = env.terrain.env_origins
            all_x.append((P[:, 0] - org[:, 0]).detach().cpu().numpy().copy())
            all_vx.append(tensor(d.root_lin_vel_b)[:, 0].detach().cpu().numpy().copy())
    env.close()

    AX = np.array(all_x)      # (T, E)
    AV = np.array(all_vx)
    print("\nper-env outcome across ALL envs (this is the distribution that matters):")
    print(f"{'env':>3s} {'x_final':>8s} {'x_max':>8s} {'vx_mean':>8s} {'stall_frac':>10s}  climbed")
    nclimb = 0
    for e in range(AX.shape[1]):
        xf, xm = AX[-1, e], AX[:, e].max()
        vm = AV[:, e].mean()
        sf = (np.abs(AV[:, e]) < 0.10).mean()
        climbed = xf > 3.24 or xm > 3.24
        nclimb += int(climbed)
        print(f"{e:3d} {xf:8.2f} {xm:8.2f} {vm:8.3f} {sf:10.2f}  {'YES' if climbed else 'no'}")
    print(f"\nclimbed (reached landing end x>3.24): {nclimb}/{AX.shape[1]}")
    print(f"mean |vx| across all envs: {np.abs(AV).mean():.3f} (command 0.30)")
    print(f"mean per-env vx spread: min {AV.mean(0).min():.3f} max {AV.mean(0).max():.3f}")
    xs = AX[:, ev]; vxs = AV[:, ev]
    print(f"\nenv {ev}: x {xs.min():.2f} -> {xs.max():.2f}   vx mean {vxs.mean():+.3f}")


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
