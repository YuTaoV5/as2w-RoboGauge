"""AS2-W RoboGauge evaluator WITH a domain-randomisation (DR) dimension.

This file is a COPY of ``him_official/robogauge_as2w.py`` -- the eight metrics, the reference
group, the knee points and the geometric-mean scoring are copied verbatim, NOT imported and
NOT monkey-patched.  Exactly one axis is added: ``--dr``.

WHY THIS FILE EXISTS
  ``robogauge_as2w.py`` hardcodes ``randomize=False``, but every checkpoint it scores was
  TRAINED with ``randomize=True`` (``run_official.py`` default; all ``him_official_train_v*.sh``
  launches rely on it).  The old evaluator therefore scores every policy outside the
  distribution it was trained in.  This file removes the hardcode and reports DR-on and DR-off
  cells separately.

WHAT DR GENUINELY EXISTS IN THIS CODEBASE (read from source, nothing invented)
  ``QualityCfg.__post_init__`` installs ``QualityEvents()`` iff ``cfg.randomize``
  (him_stairs/quality_environment.py:108) and ``OfficialCfg`` inherits it.  When
  ``randomize=True`` this is what is actually active:

  cfg-level events (Isaac Lab EventManager), all from QualityEvents / DomainEvents:
    material     startup  robot static friction U(0.65, 1.20), dynamic U(0.42, 0.65),
                          restitution U(0, 0.05), 48 buckets    (quality_environment.py:83)
    mass         startup  every body EXCEPT base_link scaled U(0.92, 1.08)   (:81-82)
    payload      startup  base_link mass scaled U(0.90, 1.16)                (:73-78)
    com          startup  base_link CoM  x U(-.015,.015) y U(-.010,.010) z U(-.008,.008)  (:84)
    drive_gains  reset    leg+wheel stiffness x U(0.88,1.12), damping x U(0.85,1.15) (:85-86)
    push         interval 8-14 s, root velocity x U(-.16,.16), y U(-.12,.12) m/s (:69-72)

  code-level randomisation gated by the SAME flag, hardcoded in the env (no cfg knob):
    obs noise       gyro sigma .018 rad/s, leg q sigma .004 rad, joint dq sigma .006 (obs
                    units, i.e. .12 rad/s)                                    (:187-190)
    action latency  randint(0,3) control steps -> 0 / 20 / 40 ms applied-target delay
                    (:307-308 with the queue read at :177)
    sensor bias     gyro +/-.018 rad/s, leg q +/-.009 rad                     (:309-310)
    reset pose      leg q +/-.03 rad uniform (common/environment.py:312-313)

  THERE IS NO DR INTENSITY KNOB.  ``randomize`` is a single boolean and the ranges above are
  the only DR setting the code exposes.  ``--dr`` therefore does NOT fake levels; it selects
  independent DR REALISATIONS, each with ``randomize=True`` and a different cfg seed (the seed
  reseeds every torch/numpy draw and the terrain generator).  ``--dr off`` reproduces the old
  hardcoded behaviour.

--dr SEMANTICS
    --dr off        randomize=False, cfg.seed = --seed (default 0 -> identical to the old file)
    --dr K (K>=0)   randomize=True,  cfg.seed = --seed + 1000 + K   (DR realisation K)

BUDGET / KNOWN LIMIT OF THIS FILE
  Defaults are capped at <=12 env x 200 steps (4.0 s at 20 ms control), so a cell finishes in
  about a minute.  The 17 cm up-down course is ~4.7 m long and the command is 0.30 m/s, so 4 s
  covers ~1.2 m: high-difficulty stair cells reach the first risers but do NOT traverse the
  course.  ``course_progress``, ``local_x_*`` and ``n_terminations`` are recorded so that
  coverage is visible instead of implied.  The 8-14 s push interval never fires inside a 4 s
  rollout, so the ``push`` knob is configured but not exercised at this budget.

TERRAIN-LEVEL TRAP (06-分析与根因/重大口径作废-IsaacLab验收在平地-20261204.md)
  The generator scales riser height by difficulty and the importer leaves every env on row 0
  unless forced.  This file forces ``env.terrain.terrain_levels`` AND
  ``env.terrain.env_origins`` to the requested row.  It also fixes the seed of the terrain
  generator (``--terrain-seed``, default 0 = what robogauge_as2w.py used) so that a DR
  realisation changes ONLY the robot/sensor randomisation and not the stair geometry; without
  pinning it, cfg.seed would reseed the generator too and DR would be confounded with terrain.

  MEASURED vs NOMINAL step height -- the old JSON is optimistic.  Isaac Lab's curriculum path
  draws ``difficulty = (row + U(0,1)) / num_rows`` per block
  (isaaclab/terrains/terrain_generator.py:259-261), so the real riser of row 4 is
  0.136-0.170 m for a 0.17 m course, not exactly 0.170 m, and row 0 is 0.000-0.034 m, not
  exactly 0.  ``robogauge_as2w.py`` recorded the nominal formula
  ``stair_height*level/(num_rows-1)``.  This file records BOTH: ``step_height`` (nominal, kept
  for robogauge_report.py compatibility), ``step_height_measured`` and the full measured block
  geometry (top_z/num_steps per column) from ``last_straight_stairs_generator().stair_blocks``.
  A stair cell with a zero measured height at level > 0 prints AS2W_DR_WARN, never silently.

  ``stair_proportion=0`` (flat) has ``cfg.scene.terrain.terrain_generator is None``; that case
  is guarded and reported as level 0 / step_height 0 by construction, with the requested level
  kept in ``level_requested`` and ``terrain_axis`` explaining that flat has no difficulty axis.

SPAWN-ORIGIN OVERLAP -- a SECOND terrain trap found while verifying this file
  Isaac Lab assigns env i the terrain column ``arange(num_envs)//(num_envs/num_cols)``
  (terrain_importer.py:_compute_env_origins_curriculum), and num_cols is 8 for <=128 envs.
  With num_envs > 8 several envs therefore share the SAME spawn origin.  With
  ``randomize=False`` those copies are bit-identical and move in lockstep, which HIDES the
  problem (measured: 12-env and 8-env stairs cells agree to ~1 %), but with ``randomize=True``
  their masses/frictions/gains differ, so stacked robots can interpenetrate and contaminate the
  cell.  ``--envs`` therefore defaults to 8 (one tile per env) and every cell records
  ``n_unique_env_origins`` / ``min_env_origin_distance``; an overlap prints AS2W_DR_WARN.

  ./preflight/isaac-python him_official/robogauge_dr.py \
      --snapshot /root/gpufree-data/as2w-him-official-20261204/train-v9 \
      --weight model_8300.pt --terrain stairs --level 4 --dr 0 --envs 8 --steps 200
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
# wheel-slip metric constants, identical to the reference revision 50BFD545 (2026-12-04 15:10)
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
    # wheel slip ratio, bounded [0,1].  SYNCHRONISED with the reference revision
    # robogauge_as2w.py md5 50BFD545DD3E5D738F7B457ACAEA4FB2 (2026-12-04 15:10), which
    # replaced the old |F_t|/(mu*F_n) "friction margin" with measured wheel slip:
    #     flat lvl0 0.370 | stairs lvl2 0.763 | stairs lvl4 0.762
    # 0.10 = healthy rolling, 1.00 = locked wheel.
    "friction":      dict(best=0.10, worse=1.00),    # slip ratio, LOWER is better
}
LOWER_IS_BETTER = {"track_lin", "track_ang", "power", "joint_limit", "torque_smooth",
                   "friction"}

# Per-leg joint limits from the hardware contract (hip +-0.785, thigh, calf range).
JOINT_LIMIT = {
    "hip": 0.785,
    "thigh": 2.6,
    "calf": (-2.768, -0.813),
}

# OFFICIAL REFERENCE BANDS (per-leg p5-p95), from 06-分析与根因/官方基准 and quoted per
# AGENTS.md §3.8.
REF_BAND = {
    "hip": {"FL": (-0.340, -0.037), "FR": (0.008, 0.355),
            "RL": (-0.351, -0.106), "RR": (0.115, 0.379)},
    "thigh": {"FL": (0.271, 1.139), "FR": (0.203, 1.147),
              "RL": (0.442, 1.299), "RR": (0.442, 1.472)},
    "calf": {"FL": (-2.033, -1.143), "FR": (-2.080, -1.156),
             "RL": (-1.892, -1.149), "RR": (-1.897, -1.171)},
}

# The DR knobs that live in env code rather than in cfg.events.  Recorded in every cell so a
# score can never be read without knowing which randomisation produced it.  Values are copied
# from the files/lines named in `source`; nothing here is a guess.
DR_CODE_KNOBS = {
    "obs_noise_gyro": {"value": 0.018, "units": "rad/s (sigma)", "obs_slice": "3:6",
                       "source": "him_stairs/quality_environment.py:188"},
    "obs_noise_joint_pos": {"value": 0.004, "units": "rad (sigma)", "obs_slice": "9:21",
                            "source": "him_stairs/quality_environment.py:189"},
    "obs_noise_joint_vel": {"value": 0.006, "units": "obs units (dq*0.05 -> 0.12 rad/s sigma)",
                            "obs_slice": "25:41", "source": "him_stairs/quality_environment.py:190"},
    "action_latency": {"value": "randint(0,3) control steps per env at reset",
                       "units": "0 / 20 / 40 ms applied-target delay",
                       "source": "him_stairs/quality_environment.py:307-308 (queue read :177)"},
    "sensor_bias_gyro": {"value": 0.018, "units": "rad/s (uniform +/-)",
                         "source": "him_stairs/quality_environment.py:309"},
    "sensor_bias_joint_pos": {"value": 0.009, "units": "rad (uniform +/-)",
                              "source": "him_stairs/quality_environment.py:310"},
    "reset_joint_pos_noise": {"value": 0.03, "units": "rad (uniform +/-)",
                              "source": "common/environment.py:312-313"},
}


def sub_score(name, v):
    """Map a raw metric to [0,1].  Copied verbatim from robogauge_as2w.py."""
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


def parse_dr(text):
    """--dr off -> (False, seed); --dr K -> (True, 1000+K).  No intensity knob exists, so a
    DR 'level' is an independent realisation seeded by cfg.seed, not a scalar on the ranges."""
    t = str(text).strip().lower()
    if t in ("off", "0-off", "false", "none"):
        return False, None
    k = int(t)
    if k < 0:
        raise argparse.ArgumentTypeError("--dr must be 'off' or an integer >= 0")
    return True, k


def _plain(x):
    """Make cfg/event structures JSON-safe."""
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return str(x)


def describe_events(cfg):
    """Snapshot the DR event terms that `cfg.events` actually contains (None when off)."""
    ev = getattr(cfg, "events", None)
    if ev is None:
        return None
    out = {}
    for name in ("material", "mass", "payload", "com", "drive_gains", "push"):
        term = getattr(ev, name, None)
        if term is None:
            continue
        out[name] = {
            "func": getattr(term.func, "__name__", str(term.func)),
            "mode": getattr(term, "mode", None),
            "interval_range_s": _plain(getattr(term, "interval_range_s", None)),
            "params": _plain(term.params),
        }
    return out


def measured_stair_geometry(level_eff):
    """Measured riser geometry of the generated blocks on `level_eff`, straight from the
    generator (top_z / num_steps), so the recorded step height is geometry, not a formula."""
    try:
        from straight_stairs import last_straight_stairs_generator
    except ModuleNotFoundError:
        return {"available": False, "reason": "straight_stairs not importable"}
    g = last_straight_stairs_generator()
    if g is None or not g.stair_blocks:
        return {"available": False, "reason": "no stair blocks from the last generator"}
    blocks = [b for b in g.stair_blocks if int(b["row"]) == int(level_eff)]
    if not blocks:
        return {"available": False, "reason": f"no stair blocks on row {level_eff}",
                "stair_rows": sorted({int(b["row"]) for b in g.stair_blocks}),
                "stair_columns": list(g.stair_columns)}
    heights = [float(b["step_height"]) for b in blocks]
    tops = [float(b["top_z"]) for b in blocks]
    z_levels = sorted({round(float(z), 6) for b in blocks for z in b["z_levels"]})

    def spread(v):
        return round(max(v) - min(v), 6)

    return {
        "available": True,
        "n_blocks": len(blocks),
        "step_height_mean": sum(heights) / len(heights),
        "step_height_min": min(heights),
        "step_height_max": max(heights),
        "step_height_spread": spread(heights),
        "top_z_mean": sum(tops) / len(tops),
        "z_levels": z_levels,
        "stair_columns": list(g.stair_columns),
        "stair_params": _plain(getattr(g, "stair_params", {})),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--weight", default="best.pt")
    ap.add_argument("--envs", type=int, default=8,
                    help="default 8: the terrain generator has 8 columns for <=128 envs, so "
                         "only --envs <= 8 gives every env its own spawn tile (more than that "
                         "stacks robots on one origin, which contaminates DR-on cells)")
    ap.add_argument("--steps", type=int, default=200,
                    help="<=200 control steps = 4 s; see the coverage note in the docstring")
    ap.add_argument("--terrain", choices=("flat", "stairs"), required=True,
                    help="one cell per process; Isaac Lab forbids building two envs here")
    ap.add_argument("--level", type=int, required=True,
                    help="terrain row to force (clamped to num_rows-1); flat ignores it")
    ap.add_argument("--dr", default="off",
                    help="'off' -> randomize=False; integer K>=0 -> randomize=True with "
                         "cfg.seed = --seed + 1000 + K (independent DR realisation)")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed; only used as cfg.seed when --dr off")
    ap.add_argument("--stair-height", type=float, default=0.17,
                    help="riser height at difficulty 1 (0.17 = the course the official "
                         "baseline and train-v5..v9 use)")
    ap.add_argument("--terrain-seed", type=int, default=0,
                    help="seed of the terrain generator, held fixed across DR realisations so "
                         "--dr changes only the robot/sensor randomisation (0 = the seed "
                         "robogauge_as2w.py used)")
    ap.add_argument("--out", default=None, help="write the row list as JSON here")
    args = ap.parse_args()

    randomize, dr_k = parse_dr(args.dr)
    cfg_seed = args.seed if not randomize else args.seed + 1000 + int(dr_k)

    import torch
    from official_environment import (OfficialCfg, OfficialEnv, OFFICIAL_ROOT_Z,
                                      leg_fk_root, tensor)
    from inference import load_policy

    stair_prop = 0.0 if args.terrain == "flat" else 1.0
    cfg = OfficialCfg(him=True, rough=False, randomize=randomize, seed=cfg_seed,
                      stair_proportion=stair_prop, stair_steps=4,
                      stair_height=args.stair_height)
    cfg.scene.num_envs = args.envs
    cfg.scene.env_spacing = 6.0
    cfg.scene.robot.spawn.asset_path = ASSET
    cfg.configure_terrain()
    # Pin the terrain generator seed: cfg.seed seeds it (via TerrainGeneratorCfg.seed) as well
    # as the robot randomisation, so without this a --dr realisation would also change the
    # stair geometry and DR-vs-terrain would be confounded.  Default 0 = what the old
    # robogauge_as2w.py used, so DR-off cells are terrain-identical to the existing cells.
    gen_cfg = cfg.scene.terrain.terrain_generator
    if gen_cfg is not None and args.terrain_seed is not None:
        gen_cfg.seed = args.terrain_seed
    env = OfficialEnv(cfg)
    env.reference_q = None
    env.reference_height = OFFICIAL_ROOT_Z
    env.progress = 1.0
    policy = load_policy(env, args.snapshot / args.weight)

    dr_events = describe_events(cfg)
    gen = cfg.scene.terrain.terrain_generator
    level_requested = int(args.level)
    if gen is None:
        # stair_proportion == 0 takes the stock plane path: no generator, no difficulty axis,
        # so there is exactly one surface and the step height is genuinely 0.
        level_eff, step_h = 0, 0.0
        terrain_axis = "none: flat plane, cfg.scene.terrain.terrain_generator is None"
    else:
        nrows = int(gen.num_rows)
        level_eff = min(level_requested, nrows - 1)
        # NOMINAL height, i.e. the row's upper bound and the value robogauge_as2w.py recorded.
        # The generator actually draws (row + U(0,1))/num_rows, so the measured riser is lower;
        # both are kept (see step_height_measured / stair_geometry).
        step_h = args.stair_height * level_eff / max(1, nrows - 1)
        terrain_axis = f"generator: {nrows} rows, forced row {level_eff}"
        # FORCE the difficulty row: without this the terrain stays at level 0 and every
        # "stair" cell is actually flat (measured step_height 0.000 m).
        env.terrain.terrain_levels[:] = level_eff
        env.terrain.env_origins[:] = env.terrain.terrain_origins[level_eff,
                                                                 env.terrain.terrain_types]
    geometry = measured_stair_geometry(level_eff) if gen is not None else {
        "available": False, "reason": "flat plane: no terrain generator"}
    if geometry.get("available"):
        geometry["nominal_step_height"] = step_h
        geometry["difficulty_rule"] = (
            "isaaclab terrain_generator.py:259-261 -> difficulty=(row+U(0,1))/num_rows, "
            "riser=stair_height*difficulty; nominal formula keeps the row upper bound")

    # Which envs actually sit on a stair block (the terrain mix still keeps one plane column:
    # with num_envs=12 and num_cols=8 that is 2 of 12 envs, same ratio the 24-env baseline had).
    try:
        stairs_mask = env._stair_envs()
        n_stairs_envs = int(stairs_mask.sum())
    except Exception as ex:  # noqa: BLE001 - provenance must never break the rollout
        stairs_mask = None
        n_stairs_envs = -1
        print(f"AS2W_DR_WARN stair mask unavailable: {type(ex).__name__}: {ex}", flush=True)
    if gen is not None:
        types = tensor(env.terrain.terrain_types).long()
        # bincount index = terrain COLUMN, value = number of envs on it
        type_counts = torch.bincount(types).tolist() if types.numel() else []
        origins_z = tensor(env.terrain.env_origins)[:, 2]
        orig_z = {"min": float(origins_z.min()), "max": float(origins_z.max())}
    else:
        type_counts, orig_z = [], {}

    # SPAWN-ORIGIN OVERLAP -- a second terrain trap.  Isaac Lab assigns env i the terrain column
    # arange(num_envs)//(num_envs/num_cols) (terrain_importer.py:_compute_env_origins_curriculum),
    # so with num_envs > num_cols several envs share the SAME spawn origin.  With
    # randomize=False those copies are bit-identical and move in lockstep, which hides the
    # problem; with randomize=True their masses/frictions/gains differ, so the stacked robots
    # can interpenetrate and contaminate the cell.  num_cols is 8 for <=128 envs, so
    # --envs 8 gives every env its own tile.  Recorded and warned, never assumed.
    orig_xy = tensor(env.terrain.env_origins).detach().float()[:, :2]
    n_unique_origins = int(torch.unique(orig_xy, dim=0).shape[0])
    if orig_xy.shape[0] > 1:
        dm = torch.cdist(orig_xy, orig_xy)
        dm.fill_diagonal_(1e9)
        min_origin_dist = float(dm.min())
    else:
        min_origin_dist = None
    if gen is not None and (min_origin_dist is None or min_origin_dist < 1.0):
        print(f"AS2W_DR_WARN {args.envs} envs share {n_unique_origins} spawn origins "
              f"(min distance {min_origin_dist}); stacked robots differ under DR -- use "
              f"--envs <= num_cols (8)", flush=True)

    # The measured riser is EXPECTED to be below the nominal row upper bound.  Only a zero
    # measured height at a non-zero level is a real failure (the flat-ground trap).
    if gen is not None and geometry.get("available"):
        meas = geometry["step_height_mean"]
        print(f"AS2W_DR_NOTE level {level_eff}: nominal step_height {step_h:.4f} m "
              f"(row upper bound) vs measured {meas:.4f} m "
              f"[{geometry['step_height_min']:.4f},{geometry['step_height_max']:.4f}] m "
              f"over {geometry['n_blocks']} stair columns", flush=True)
        if level_requested > 0 and meas <= 1e-6:
            print(f"AS2W_DR_WARN level {level_eff} requested but measured riser height is 0",
                  flush=True)
        if meas > step_h + 1e-6:
            print(f"AS2W_DR_WARN measured {meas:.4f} m exceeds the nominal row bound "
                  f"{step_h:.4f} m", flush=True)

    course_x0 = course_end = None
    if gen is not None:
        course_x0 = float(env._course_x0())
        course_end = float(env._course_end())

    cmd = torch.tensor([0.30, 0.0, 0.0], device=env.device)
    env.exercise = cmd
    env.reset()
    env.command[:] = cmd
    obs = env._get_observations()

    jl = jt = pw = 0.0
    ref_in, ref_n = {}, 0
    tlin = tang = 0.0
    att = 0.0
    zmp = 9.0
    fric_samples = []
    prev_tau = None
    n = 0
    n_terminations = 0
    local_x_start = None
    local_x_end = 0.0
    local_x_max = -9.0
    with torch.inference_mode():
        for _ in range(args.steps):
            local_x = float((tensor(env.robot.data.root_pos_w)[:, 0]
                             - tensor(env.terrain.env_origins)[:, 0]).mean())
            if local_x_start is None:
                local_x_start = local_x
            local_x_max = max(local_x_max, local_x)
            local_x_end = local_x

            obs, _r, term, _to, _ = env.step(policy(obs))
            n_terminations += int(term.sum())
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
            # zero angular command: a relative error is degenerate, so absolute threshold.
            if abs(float(cmd[2])) < 1e-3:
                tang += float(((w[:, 2]).abs() / 0.20).mean())
            else:
                tang += float(((w[:, 2] - cmd[2]).abs() / abs(float(cmd[2]))).mean())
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
            for leg in ("FL", "FR", "RL", "RR"):
                for part in ("hip", "thigh", "calf"):
                    col = 3 * ("FL", "FR", "RL", "RR").index(leg) + \
                          ("hip", "thigh", "calf").index(part)
                    lo_, hi_ = REF_BAND[part][leg]
                    vv = q_leg[:, col]
                    key = part
                    ref_in[key] = ref_in.get(key, 0.0) + float(
                        ((vv >= lo_) & (vv <= hi_)).float().mean())
            ref_n += 1
            att += 1.0 - float(g[:, :2].norm(dim=1).clamp(0.0, 1.0).mean())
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
            # ---- friction: wheel SLIP RATIO (synced with reference revision 50BFD545) ------
            #   v_slip = v_hub + omega x (R * radial)     [wheel material point at contact]
            #   radial = world-down projected perpendicular to the wheel axle, normalized
            #   axle   = wheel body-y axis in world (from body_link_quat_w)
            #   slip   = |v_slip.xy| / max(|v_hub.xy| + |omega|*R, 0.05)   in [0,1]
            # 0 = pure rolling, 1 = locked wheel.  Only loaded wheels are scored.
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
    ref = {k: (v / max(1, ref_n * 4)) for k, v in ref_in.items()}
    tracking = (sub["track_lin"] + sub["track_ang"]) / 2
    safety = (sub["joint_limit"] + sub["attitude"] + sub["zmp_margin"] + sub["friction"]) / 4
    quality = (sub["power"] + sub["torque_smooth"]) / 2
    reference = sum(ref.values()) / max(1, len(ref)) if ref else 0.0
    total = geomean([tracking, safety, quality, reference])

    course_progress = None
    if course_x0 is not None and course_end is not None:
        course_progress = (local_x_max - course_x0) / max(1e-6, course_end - course_x0)

    row = dict(
        terrain=args.terrain, level=level_eff, step_height=step_h,
        step_height_nominal=step_h,
        step_height_measured=geometry.get("step_height_mean"),
        step_height_measured_min=geometry.get("step_height_min"),
        step_height_measured_max=geometry.get("step_height_max"),
        level_requested=level_requested, terrain_axis=terrain_axis,
        stair_geometry=geometry,
        n_stairs_envs=n_stairs_envs,
        terrain_type_counts=type_counts,
        n_unique_env_origins=n_unique_origins,
        min_env_origin_distance=min_origin_dist,
        env_origins_z=orig_z,
        metrics=m, subs=sub, ref=ref,
        tracking=tracking, safety=safety, quality=quality, reference=reference,
        total=total,
        # DR provenance -- a score is not readable without it
        dr=str(args.dr), randomize=randomize, dr_realization=dr_k,
        cfg_seed=cfg_seed, terrain_seed=args.terrain_seed, dr_events=dr_events,
        dr_code_knobs=DR_CODE_KNOBS if randomize else None,
        # budget / coverage provenance
        envs=args.envs, steps=args.steps, rollout_seconds=0.02 * n,
        n_terminations=n_terminations,
        termination_rate=(n_terminations / max(1, args.envs * n)),
        local_x_start=local_x_start, local_x_max=local_x_max, local_x_end=local_x_end,
        course_x0=course_x0, course_end=course_end, course_progress=course_progress,
    )
    print(f"{args.terrain:7s} lvl{level_eff} req_level={level_requested} "
          f"step_h_nom={step_h:.3f}m step_h_meas={geometry.get('step_height_mean')} "
          f"dr={args.dr} seed={cfg_seed} total={total:.3f}  "
          f"T={tracking:.3f} S={safety:.3f} Q={quality:.3f} R={reference:.3f}  "
          f"v_err={m['track_lin']:.3f} P={m['power']:.1f}W/kg "
          f"zmp={m['zmp_margin']:.3f} fric={m['friction']:.2f} "
          f"terms={n_terminations} ", flush=True)
    print("AS2W_GCELL " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps([row], indent=1))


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
