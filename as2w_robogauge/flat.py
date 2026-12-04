"""AS2-W **flatstep (v9) 57-obs / 16-act** evaluator, RoboGauge-style 8 metrics.

This is the SECOND backend requested for the "flatstep" policy line. It is a **new file**:
it copies the scoring of ``robogauge_as2w.py`` (8 metrics -> Tracking / Safety / Quality +
official-reference group -> geometric mean) but implements a DIFFERENT contract:

    contract A (robogauge_as2w.py)   58 obs / 12 act / wheels derived from vx,wz
    contract B (this file)           57 obs / 16 act / wheels commanded by the policy

The flatstep contract is authoritative and was extracted from the deploy package
``AS2W_FLATSTEP_v9_DEPLOY_20261126`` (2026-11-26):

    obs (57) = base_ang_vel*0.25(3) | projected_gravity(3) | velocity_commands(3)
               | joint_pos(16, wheel channels ZEROED) | joint_vel*0.05(16)
               | last_action(16)                        [no privileged terms]
    act (16) = 12 leg positions leg-major (FL,FR,RL,RR x hip,thigh,calf) + 4 wheel speeds
    legs: q_cmd = default_joint_pos + a * scale        (hip 0.125, thigh/calf 0.25)
    wheels: dq_cmd = a * 5.0 rad/s
    gains: legs kp 55 / kd 2.0 ; wheels kp 0 / kd 2.0  (velocity mode)
    policy net: 57 -> 512 -> 256 -> 128 -> 16, all ELU, NO tanh (195 984 params)
    control 50 Hz (physics dt 5 ms, decimation 4)

ENVIRONMENT CHOICE (reported before building)
---------------------------------------------
The flatstep line was TRAINED on the flat task of the robot_lab fork that exists on the
L40:  ``RobotLab-Isaac-Velocity-Flat-Unitree-AS2W-v0`` (see the package's
``source/training_source_snapshot.tar.gz`` -> ``code/tasks/flat_env_cfg.py`` and
``TRAIN_COMMAND.txt``). Therefore the feasible backend is option (a): **reuse that
existing flat env**, not build a new one and not MuJoCo. The env already applies the
16-action split and the 55/2 gains (asset config), so feeding it raw 16-dim policy
actions is exactly the training contract. This file drives it, one cell per process
(Isaac Lab is not reliably able to build a second env in one process -- the same
constraint is documented in robogauge_as2w.py).

CELLS
-----
Flat ground only (level 0, step_height genuinely 0.0, asserted from the built cfg).
A "cell" is (flat, level 0, fixed command, warmup, then measured steps):

    zero | vx (0.8) | vy (0.45) | wz (0.8) | vx_neg | vy_neg | wz_neg

``--steps`` is the TOTAL env steps and ``--warmup`` a prefix that is stepped but not
scored. Defaults are 200 / 40 (the L40's GPU is shared with another agent's comparison
campaign, so the budget is <= 12 env x 200 steps per cell; the original task budget of
24 x 400 is available via CLI flags when the GPU is idle).

METRICS (identical definitions to robogauge_as2w.py)
----------------------------------------------------
 1 track_lin     |v_xy - cmd_xy| / max(|cmd_xy|, 0.10)
 2 track_ang     relative wz error; absolute /0.20 when the command is zero
 3 power         mean |tau . dq| / mass  [W/kg]
 4 joint_limit   per-joint squared clamp of (q-qmid)/half_range, 12 leg joints
 5 attitude      1 - |projected_gravity_xy|
 6 torque_smooth mean |tau_t - tau_{t-1}| / 60
 7 zmp_margin    min over steps of the support-polygon margin of the CoM xy inside the
                 four wheel-contact x/y hull (wheeled-legged proxy; same as A evaluator)
 8 friction      wheel slip ratio at loaded wheels, per-step q95 then mean
reference group = fraction of 12 leg joints inside the official p5-p95 posture bands
                  (AGENTS section 3.8 bands, quoted in REF_BAND below).

Groups: Tracking(1,2) Safety(4,5,7,8) Quality(3,6); total = geomean(T,S,Q,reference).

DIAGNOSTICS also emitted so flat numbers can be compared against the package's own
evidence (``s2s_summary.txt`` / ``isaac60.csv`` / mid-term acceptance): measured mean
vx/vy/wz, tracking ratio, tilt p95 (deg), falls, root z.

USAGE (on the L40; run from the robot_lab fork root so `robot_lab.tasks` registers)
-----------------------------------------------------------------------------------
    cd /root/robotlab-refs/robot_lab
    /root/as2w/preflight/isaac-python \
        <this_dir>/robogauge_flat.py \
        --weight /root/robotlab-refs/robot_lab/logs/rsl_rl/unitree_as2w_flat/\
2026-11-26_12-48-51_flatstep_v9_dr_10000/model_5500.pt \
        --command vx --envs 24 --steps 400 --warmup 20 --out /tmp/flat_vx.json

    # several cells, each in its own process:
    bash <this_dir>/robogauge_flat_grid.sh <model_5500.pt> /tmp/flatstep_gauge

NO-ISAAC MODES (these run anywhere with numpy/torch/onnxruntime, incl. the Windows
workstation, and are how the contract + weight loader were validated):
    python robogauge_flat.py --selftest
    python robogauge_flat.py --parity --pkg "<AS2W_FLATSTEP_v9_DEPLOY_20261126>"

Author: flat-backend subagent, 2026-12-04. New file only; does not import or patch
robogauge_as2w.py / official_environment.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# contract B constants (copied from the deploy package's 02_reference_impl, not
# imported -- the deploy package is read-only and may not be present on the L40)
# --------------------------------------------------------------------------- #
OBS_DIM = 57
ACT_DIM = 16
LEG_COUNT = 12
MOTOR_COUNT = 16

POLICY_JOINT_ORDER = [
    "FL_hip", "FL_thigh", "FL_calf",
    "FR_hip", "FR_thigh", "FR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
    "FL_foot", "FR_foot", "RL_foot", "RR_foot",
]

DEFAULT_JOINT_POS = np.array([
    -0.15, 0.60, -1.20,   # FL
    +0.15, 0.60, -1.20,   # FR
    -0.15, 0.60, -1.20,   # RL
    +0.15, 0.60, -1.20,   # RR
    0.0, 0.0, 0.0, 0.0,   # wheels
], dtype=np.float64)

LEG_ACTION_SCALE = np.array([
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
    0.125, 0.25, 0.25,
], dtype=np.float64)
WHEEL_ACTION_SCALE = 5.0

LEG_KP, LEG_KD = 55.0, 2.0
WHEEL_KP, WHEEL_KD = 0.0, 2.0

ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.05

OBS_SLICES = {
    "base_ang_vel": (0, 3),
    "projected_gravity": (3, 6),
    "velocity_commands": (6, 9),
    "joint_pos": (9, 25),      # wheels at 21..24 must be zeroed
    "joint_vel": (25, 41),
    "last_action": (41, 57),
}

TASK = "RobotLab-Isaac-Velocity-Flat-Unitree-AS2W-v0"
ROBOTLAB_ROOT = "/root/robotlab-refs/robot_lab"
EXPECTED_PARAMS = 195_984

# human-readable name -> (vx, vy, wz); copies the package evidence envelope
CELLS = {
    "zero": (0.0, 0.0, 0.0),
    "vx": (0.8, 0.0, 0.0),
    "vx_slow": (0.3, 0.0, 0.0),
    "vx_neg": (-0.8, 0.0, 0.0),
    "vy": (0.0, 0.45, 0.0),
    "vy_neg": (0.0, -0.45, 0.0),
    "wz": (0.0, 0.0, 0.8),
    "wz_neg": (0.0, 0.0, -0.8),
}

# --------------------------------------------------------------------------- #
# scoring constants -- VERBATIM from robogauge_as2w.py (same knees, same
# direction flags, same mass/radius/floors) so the two backends are comparable.
# --------------------------------------------------------------------------- #
MASS = 26.0
WHEEL_RADIUS = 0.086
FRICTION_LOAD_N = 20.0
SLIP_V_FLOOR = 0.05

KNEE = {
    "track_lin":     dict(best=0.02, worse=0.25),
    "track_ang":     dict(best=0.05, worse=0.40),
    "power":         dict(best=4.0,  worse=30.0),
    "joint_limit":   dict(best=0.0,  worse=0.25),
    "attitude":      dict(best=1.0,  worse=0.80),
    "torque_smooth": dict(best=0.01, worse=0.20),
    "zmp_margin":    dict(best=0.06, worse=0.0),
    "friction":      dict(best=0.10, worse=1.00),
}
LOWER_IS_BETTER = {"track_lin", "track_ang", "power", "joint_limit", "torque_smooth",
                   "friction"}

JOINT_LIMIT = {
    "hip": 0.785,
    "thigh": 2.6,
    "calf": (-2.768, -0.813),
}

# OFFICIAL REFERENCE BANDS (per-leg p5-p95), from 06-analysis/ official baseline,
# quoted per AGENTS.md section 3.8. These were collected on the official 17 cm stair
# course; applied here exactly as robogauge_as2w.py does, i.e. as a posture-agreement
# proxy for a flat cell. Do not read it as a flat-ground target.
REF_BAND = {
    "hip": {"FL": (-0.340, -0.037), "FR": (0.008, 0.355),
            "RL": (-0.351, -0.106), "RR": (0.115, 0.379)},
    "thigh": {"FL": (0.271, 1.139), "FR": (0.203, 1.147),
              "RL": (0.442, 1.299), "RR": (0.442, 1.472)},
    "calf": {"FL": (-2.033, -1.143), "FR": (-2.080, -1.156),
             "RL": (-1.892, -1.149), "RR": (-1.897, -1.171)},
}

LEGS = ("FL", "FR", "RL", "RR")
PARTS = ("hip", "thigh", "calf")


def sub_score(name, v):
    """Map a raw metric to [0,1] through its documented knee point (copied)."""
    k = KNEE[name]
    best, worse = k["best"], k["worse"]
    if best == worse:
        return 0.0
    if name in LOWER_IS_BETTER:
        s = (worse - v) / (worse - best)
    else:
        s = (v - worse) / (best - worse)
    return max(0.0, min(1.0, s))


def geomean(vals):
    vs = [max(1e-6, v) for v in vals]
    return math.exp(sum(math.log(v) for v in vs) / len(vs))


# --------------------------------------------------------------------------- #
# pure contract implementation (no Isaac, no torch) -- also exercised by --parity
# --------------------------------------------------------------------------- #
def projected_gravity_from_quat_wxyz(quat_wxyz) -> np.ndarray:
    """IMU quaternion (w,x,y,z, body->world) -> body-frame gravity R^T (0,0,-1).

    Upright = (0, 0, -1). Same formula as the deploy package's obs_builder.py.
    """
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n2 = float(q @ q)
    if not np.isfinite(n2) or n2 < 1e-6:
        raise ValueError("quat_wxyz invalid (|q|^2=%r)" % n2)
    w, x, y, z = q / math.sqrt(n2)
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    return np.array([gx, gy, gz], dtype=np.float64)


def build_observation(gyro_body, quat_wxyz, cmd_vel_b, joint_pos, joint_vel,
                      last_action, default_joint_pos=DEFAULT_JOINT_POS) -> np.ndarray:
    """Build the 57-dim policy observation. All joint args are POLICY order (16).

    joint_pos must already be MODEL coordinates (DDS raw; map is all +1 / zero 0).
    Wheel joint angles are zeroed inside; wheel velocities are NOT zeroed.
    """
    gyro = np.asarray(gyro_body, dtype=np.float64).reshape(3)
    cmd = np.asarray(cmd_vel_b, dtype=np.float64).reshape(3)
    q = np.asarray(joint_pos, dtype=np.float64).reshape(MOTOR_COUNT)
    dq = np.asarray(joint_vel, dtype=np.float64).reshape(MOTOR_COUNT)
    a = np.asarray(last_action, dtype=np.float64).reshape(MOTOR_COUNT)
    default = np.asarray(default_joint_pos, dtype=np.float64).reshape(MOTOR_COUNT)

    obs = np.zeros(OBS_DIM, dtype=np.float64)
    obs[0:3] = gyro * ANG_VEL_SCALE
    obs[3:6] = projected_gravity_from_quat_wxyz(quat_wxyz)
    obs[6:9] = cmd
    obs[9:25] = q - default
    obs[9 + LEG_COUNT:25] = 0.0        # wheel joint angles are zeroed in the contract
    obs[25:41] = dq * JOINT_VEL_SCALE  # wheels keep their velocity
    obs[41:57] = a
    return obs


def action_to_targets(raw_action, default_joint_pos=DEFAULT_JOINT_POS):
    """raw 16 action -> (12 leg position targets, 4 wheel speed targets rad/s).

    No clip / tanh / filter: the contract has none (Isaac's clip is +-100 = no clip).
    """
    a = np.asarray(raw_action, dtype=np.float64).reshape(ACT_DIM)
    if not np.all(np.isfinite(a)):
        raise ValueError("raw_action has NaN/Inf -- must disarm, not command")
    default = np.asarray(default_joint_pos, dtype=np.float64).reshape(MOTOR_COUNT)
    q_leg = default[:LEG_COUNT] + a[:LEG_COUNT] * LEG_ACTION_SCALE
    dq_wheel = a[LEG_COUNT:] * WHEEL_ACTION_SCALE
    return q_leg, dq_wheel


def _np_forward(obs, weights):
    """Exact numpy MLP forward for policy_weights.npz (ELU). No torch needed."""
    h = np.asarray(obs, dtype=np.float64)
    layers = [("mlp_0_weight", "mlp_0_bias"), ("mlp_2_weight", "mlp_2_bias"),
              ("mlp_4_weight", "mlp_4_bias"), ("mlp_6_weight", "mlp_6_bias")]
    for i, (a, b) in enumerate(layers):
        h = h @ weights[a].T.astype(np.float64) + weights[b].astype(np.float64)
        if i < len(layers) - 1:
            h = np.where(h > 0, h, np.expm1(np.minimum(h, 0.0)))
    return h


# --------------------------------------------------------------------------- #
# policy loading. Fail-closed on any architecture/param mismatch.
# --------------------------------------------------------------------------- #
def load_torch_actor(weight_path, device="cpu"):
    """Load the 57->512->256->128->16 ELU actor from an rsl_rl checkpoint.

    Returns (actor.eval() on device, loaded info dict). Validates param count so a
    silently wrong checkpoint cannot produce plausible-looking scores.
    """
    import torch
    import torch.nn as nn

    class Actor(nn.Module):
        def __init__(self, sd):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(OBS_DIM, 512), nn.ELU(),
                nn.Linear(512, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, ACT_DIM))
            self.register_buffer("std_param", torch.zeros(ACT_DIM))
            self.load_state_dict(
                {k.replace("distribution.std_param", "std_param"): v for k, v in sd.items()})
            self.eval()

        def forward(self, x):
            return self.mlp(x)

    ck = torch.load(str(weight_path), map_location=device, weights_only=False)
    if "actor_state_dict" not in ck:
        raise KeyError("checkpoint has no actor_state_dict: %s" % weight_path)
    actor = Actor(ck["actor_state_dict"]).to(device).eval()
    n = int(sum(p.numel() for p in actor.mlp.parameters()))
    if n != EXPECTED_PARAMS:
        raise RuntimeError("actor param count %d != contract %d" % (n, EXPECTED_PARAMS))
    return actor, {"iter": ck.get("iter"), "num_params": n,
                   "weight": str(weight_path)}


def make_policy(args):
    """Return a callable obs_tensor -> action_tensor for the rollout."""
    import torch

    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

        class OnnxActor:
            def __call__(self, obs):
                x = obs.detach().cpu().numpy().astype(np.float32)
                return torch.from_numpy(sess.run(None, {"obs": x})[0]).to(obs.device)

        info = {"backend": "onnx", "onnx": str(args.onnx)}
        return OnnxActor(), info

    actor, info = load_torch_actor(args.weight, device=getattr(args, "device", "cpu"))
    info["backend"] = "torch"
    return actor, info


# --------------------------------------------------------------------------- #
# no-Isaac self test
# --------------------------------------------------------------------------- #
def run_selftest() -> int:
    ok = True
    o = build_observation(np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3),
                          DEFAULT_JOINT_POS, np.zeros(16), np.zeros(16))
    checks = [
        ("obs_dim", o.shape == (OBS_DIM,)),
        ("upright_gravity", np.allclose(o[3:6], [0, 0, -1])),
        ("stance_joint_pos_zero", np.allclose(o[9:25], 0.0)),
        ("wheels_zeroed_index_21_24", np.allclose(o[21:25], 0.0)),
        ("zero_tail", np.allclose(o[25:57], 0.0)),
    ]
    q_leg, dq_wheel = action_to_targets(np.array(
        [0.8, -1.2, 0.5, -0.3, 1.5, -0.7, 0.2, -1.0, 0.9, -0.4, 1.1, -0.6,
         1.2, -0.9, 0.6, -1.5]))
    checks += [
        ("leg_targets", np.allclose(q_leg, [-0.05, 0.30, -1.075, 0.1125, 0.975, -1.375,
                                            -0.125, 0.35, -0.975, 0.10, 0.875, -1.35],
                                    atol=1e-9)),
        ("wheel_targets", np.allclose(dq_wheel, [6.0, -4.5, 3.0, -7.5], atol=1e-9)),
        ("gains", (LEG_KP, LEG_KD, WHEEL_KP, WHEEL_KD) == (55.0, 2.0, 0.0, 2.0)),
        ("param_arith_57_512_256_128_16",
         (OBS_DIM * 512 + 512 + 512 * 256 + 256 + 256 * 128 + 128 + 128 * 16 + 16)
         == EXPECTED_PARAMS),
    ]
    for name, good in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {name}")
        ok = ok and good
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# no-Isaac parity against the deploy package's own recordings
# --------------------------------------------------------------------------- #
def _resolve_pkg_layout(pkg: Path):
    """Accept either the deploy package layout (01_策略/...) or the flat export dir
    that the exporter wrote on the L40 (policy.onnx + parity/ at the top level)."""
    pkg = Path(pkg)
    if (pkg / "01_策略" / "parity").is_dir():
        return pkg, pkg / "01_策略" / "parity", pkg / "01_策略" / "policy.onnx"
    if (pkg / "parity").is_dir():
        return pkg, pkg / "parity", pkg / "policy.onnx"
    raise FileNotFoundError(f"no parity/ dir under {pkg}")


def run_parity(pkg: Path, weight: Path | None) -> int:
    """Reproduce the package's parity numbers with THIS file's implementation.

    Validates, without Isaac:
      A. obs builder  : rebuilt 57-obs from sensor fields == package obs57_clean
      B. action pack  : raw action -> targets == package processed_actions
      C. weight loader: model_5500.pt (torch) params == policy_weights.npz (exact)
                        and torch forward on package obs == package recorded raw action
      D. ONNX         : ONNX(obs57_noisy) == recorded raw action (isaac_onnx_parity)
      E. numpy MLP    : policy_weights.npz forward == ONNX
    """
    try:
        pkg, par, onnx_path = _resolve_pkg_layout(Path(pkg))
    except FileNotFoundError as exc:
        print("PARITY FAIL:", exc)
        return 1
    if not (par / "sensor_tape.json").exists():
        print("PARITY FAIL: missing", par / "sensor_tape.json")
        return 1
    tape = json.load(open(par / "sensor_tape.json", encoding="utf-8"))
    wei = dict(np.load(par / "policy_weights.npz"))
    result = {"pkg": str(pkg)}

    # A. obs builder
    e_obs, n = 0.0, 0
    for scen, frames in tape["tape"].items():
        for fr in frames:
            s = fr["sensor"]
            rebuilt = build_observation(s["gyro_body"], s["quat_wxyz"], s["cmd"],
                                        s["joint_pos"], s["joint_vel"],
                                        fr["last_action16_prev"])
            d = float(np.abs(rebuilt - np.asarray(fr["obs57_clean"], dtype=np.float64)).max())
            e_obs, n = max(e_obs, d), n + 1
    result["obs_max_abs_err"] = e_obs
    result["obs_n"] = n
    result["obs_pass"] = e_obs < 1e-5

    # B. action packing
    e_act, n = 0.0, 0
    for scen, frames in tape["tape"].items():
        for fr in frames:
            q, dq = action_to_targets(fr["raw_action16"])
            d = max(float(np.abs(q - np.asarray(fr["target_leg12"])).max()),
                    float(np.abs(dq - np.asarray(fr["target_wheel4_dq"])).max()))
            e_act, n = max(e_act, d), n + 1
    result["action_max_abs_err"] = e_act
    result["action_n"] = n
    result["action_pass"] = e_act < 1e-6

    # C. weight loader (torch ckpt -> actor) vs npz and vs recorded actions
    if weight is not None and Path(weight).exists():
        actor, info = load_torch_actor(weight, device="cpu")
        npz_err = 0.0
        sd = actor.mlp.state_dict()
        for name, p in sd.items():
            key = ("mlp_" + name).replace(".", "_")
            if key in wei:
                npz_err = max(npz_err, float(np.abs(p.detach().cpu().numpy() - wei[key]).max()))
        import torch
        e_torch = 0.0
        for scen, frames in tape["tape"].items():
            for fr in frames:
                x = torch.from_numpy(np.asarray(fr["obs57_noisy"], dtype=np.float32)[None])
                with torch.no_grad():
                    got = actor(x).numpy()[0]
                e_torch = max(e_torch, float(np.abs(got - np.asarray(fr["raw_action16"])).max()))
        result["weight_npz_max_abs_err"] = npz_err
        result["torch_vs_recorded_action_max_abs_err"] = e_torch
        result["ckpt_iter"] = info["iter"]
        result["num_params"] = info["num_params"]
        result["weight_pass"] = npz_err < 1e-6 and e_torch < 1e-5
    else:
        result["weight_pass"] = None
        result["weight_note"] = "no --weight checkpoint given"

    # D/E. ONNX + numpy
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        e_on, e_np = 0.0, 0.0
        for scen, frames in tape["tape"].items():
            for fr in frames:
                x = np.asarray(fr["obs57_noisy"], dtype=np.float32)[None]
                ref = np.asarray(fr["raw_action16"], dtype=np.float64)
                e_on = max(e_on, float(np.abs(sess.run(None, {"obs": x})[0][0] - ref).max()))
                e_np = max(e_np, float(np.abs(_np_forward(x, wei)[0] - ref).max()))
        result["onnx_vs_recorded_action_max_abs_err"] = e_on
        result["numpy_vs_recorded_action_max_abs_err"] = e_np
        result["onnx_pass"] = e_on < 1e-5
        result["numpy_pass"] = e_np < 1e-4
        result["onnx_input"] = sess.get_inputs()[0].shape
        result["onnx_output"] = sess.get_outputs()[0].shape
    except ImportError:
        result["onnx_pass"] = None
        result["numpy_pass"] = None

    checks = [result["obs_pass"], result["action_pass"]]
    for k in ("onnx_pass", "numpy_pass", "weight_pass"):
        if result.get(k) is not None:
            checks.append(result[k])
    result["all_pass"] = all(bool(c) for c in checks)
    print("AS2W_GPARITY " + json.dumps(result, ensure_ascii=False))
    for key in ("obs", "action", "onnx", "numpy", "weight"):
        if key + "_pass" in result:
            print(f"  {key:7s} pass={result[key + '_pass']}")
    return 0 if result["all_pass"] else 1


# --------------------------------------------------------------------------- #
# Isaac runner
# --------------------------------------------------------------------------- #
def _t(x):
    """IsaacLab 2.x data fields are TensorDict-like; unwrap to a torch tensor."""
    return x.torch if hasattr(x, "torch") else x


def _import_robotlab(root: str):
    """Put the robot_lab `source` dir on sys.path so `import robot_lab.tasks` works
    even when the file is not run from the fork root."""
    for cand in (Path(root) / "source", Path(root)):
        if (cand / "robot_lab").is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


# Events that MUST stay enabled in the clean chain: they are what actually writes the
# default stance / root pose on reset. We only neutralise their randomisation ranges.
# (Disabling them -- as a naive "disable all events" does -- leaves the articulation at
# its spawn joint positions, i.e. ALL ZERO, which is not the official stance and makes
# every cell fall immediately. Measured on the L40 2026-12-04: q_after_reset all 0.0,
# obs joint_pos term == -default, tilt 83 deg.)
RESET_EVENTS_NEUTRAL = {
    "randomize_reset_joints": {
        "position_range": (1.0, 1.0),
        "velocity_range": (0.0, 0.0),
    },
    "randomize_reset_base": {
        "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
        "velocity_range": {k: (0.0, 0.0)
                           for k in ("x", "y", "z", "roll", "pitch", "yaw")},
    },
}


def _make_clean_chain(cfg):
    """Disable domain randomisation but keep default-stance resets (see above).

    Returns (disabled_event_names, neutralised_event_names).
    """
    disabled, neutralised = [], []
    for k in list(dir(cfg.events)):
        if k.startswith("_"):
            continue
        term = getattr(cfg.events, k, None)
        if term is None:
            continue
        if k in RESET_EVENTS_NEUTRAL:
            for pk, pv in RESET_EVENTS_NEUTRAL[k].items():
                if pk in getattr(term, "params", {}):
                    term.params[pk] = pv
                else:
                    print(f"AS2W_FCELL WARN clean-chain: {k}.params missing {pk!r}",
                          flush=True)
            neutralised.append(k)
        elif hasattr(term, "func"):
            setattr(cfg.events, k, None)
            disabled.append(k)
    return disabled, neutralised


def _disable_obs_noise(cfg):
    n = 0
    for group_name in ("policy", "critic"):
        group = getattr(cfg.observations, group_name, None)
        if group is None:
            continue
        for k in list(dir(group)):
            if k.startswith("_"):
                continue
            term = getattr(group, k, None)
            if term is not None and hasattr(term, "noise") and term.noise is not None:
                term.noise = None
                n += 1
    return n


def run_cell(args) -> int:
    """Build the flat env once, drive ONE cell, print AS2W_GCELL, exit."""
    _import_robotlab(args.robotlab_root)

    import gymnasium as gym  # noqa: E402
    import torch  # noqa: E402

    from isaaclab.app import AppLauncher  # noqa: E402

    app = AppLauncher(headless=True, enable_cameras=False).app
    code = 0
    try:
        import robot_lab.tasks  # noqa: F401,E402  (registers the task)
        from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

        vx, vy, wz = args.cmd
        device = args.device
        print(f"AS2W_FCELL start task={TASK} envs={args.envs} steps={args.steps} "
              f"warmup={args.warmup} cmd=({vx},{vy},{wz}) randomize={args.randomize} "
              f"clean_obs={args.clean_obs} seed={args.seed}", flush=True)

        cfg = parse_env_cfg(TASK, device=device, num_envs=args.envs)
        if args.seed is not None:
            cfg.seed = args.seed

        # --- flat-only guard: a "flat" cell must genuinely have no terrain generator.
        terr = cfg.scene.terrain
        if getattr(terr, "terrain_generator", None) is not None:
            raise RuntimeError("task is not flat: terrain_generator is not None")
        if getattr(terr, "terrain_type", "plane") != "plane":
            raise RuntimeError("task is not flat: terrain_type=%r" % terr.terrain_type)

        # --- command: one fixed command for every env, no resampling, no standing envs.
        c = cfg.commands.base_velocity
        c.heading_command = False
        c.resampling_time_range = (1e9, 1e9)
        c.rel_standing_envs = 0.0
        c.ranges.lin_vel_x = (vx, vx)
        c.ranges.lin_vel_y = (vy, vy)
        c.ranges.ang_vel_z = (wz, wz)
        c.ranges.heading = (0.0, 0.0)

        # --- domain randomisation off by default: the package's acceptance/parity/sim2sim
        # evidence is on the clean chain (README_FIRST section 5). Opt in with --randomize.
        # IMPORTANT: only the randomisation is removed; the two reset events are kept and
        # neutralised, because they are what writes the official default stance.
        if args.randomize:
            n_ev, neutral = 0, []
        else:
            n_ev, neutral = _make_clean_chain(cfg)
        n_noise = _disable_obs_noise(cfg) if args.clean_obs else 0
        print(f"AS2W_FCELL clean_chain disabled={n_ev} neutralised={neutral} "
              f"obs_noise_disabled={n_noise} terrain_type={terr.terrain_type}", flush=True)

        env = gym.make(TASK, cfg=cfg).unwrapped
        robot = env.scene["robot"]
        names = list(robot.joint_names)
        missing = [n for n in POLICY_JOINT_ORDER if n not in names]
        if missing:
            raise RuntimeError("robot joint names missing contract joints: %r" % missing)

        policy, pinfo = make_policy(args)
        print("AS2W_FCELL policy " + json.dumps(pinfo, default=str), flush=True)

        env.reset()
        tv = env.command_manager.get_term("base_velocity")
        tv._resample_command(env_ids=slice(None))
        tv.is_standing_env[:] = False
        cmd = torch.tensor([vx, vy, wz], device=env.device)
        print(f"AS2W_FCELL actual_command={[round(float(x),4) for x in tv.command[0].tolist()]}",
              flush=True)

        def compute_obs():
            o = env.observation_manager.compute()
            o = o["policy"] if isinstance(o, dict) else o
            if o.ndim == 3:          # (env, history, dim) -> newest frame
                o = o[:, -1]
            return o

        # --- fail-closed contract check: rebuild 57 obs from robot state and compare.
        obs0 = compute_obs()
        if tuple(obs0.shape[-1:]) != (OBS_DIM,):
            raise RuntimeError("policy obs last dim %r != 57" % (obs0.shape[-1],))
        perm = [names.index(n) for n in POLICY_JOINT_ORDER]
        d0 = robot.data
        q0 = _t(d0.joint_pos)[0].cpu().numpy()[perm]
        dq0 = _t(d0.joint_vel)[0].cpu().numpy()[perm]
        quat0 = _t(d0.root_quat_w)[0].cpu().numpy()   # Isaac is wxyz
        gyro0 = _t(d0.root_ang_vel_b)[0].cpu().numpy()
        cmd0 = tv.command[0].cpu().numpy()
        rebuilt0 = build_observation(gyro0, quat0, cmd0, q0, dq0, np.zeros(16))
        obs0_np = obs0[0].detach().cpu().numpy()
        dmax = float(np.abs(rebuilt0 - obs0_np).max())
        tol = 1e-5 if args.clean_obs else 0.15   # training obs noise is <=0.075/elem
        print(f"AS2W_FCONTRACT ok={int(dmax <= tol)} max_abs_err={dmax:.3e} tol={tol} "
              f"obs_dim={OBS_DIM} act_dim={ACT_DIM}", flush=True)
        if dmax > tol:
            raise RuntimeError("57-obs contract mismatch at reset (%.3e > %.3e)" % (dmax, tol))

        # --- reset sanity: the clean chain must put the robot at the official stance.
        #     (A naive all-events-disabled chain leaves all joints at 0, which silently
        #     turns every cell into "robot lying down" and is NOT the official stance.)
        root_z0 = float(_t(d0.root_pos_w)[0, 2])
        jp_rel0 = obs0_np[9:21]
        if not args.randomize:
            reset_bad = (float(np.abs(jp_rel0).max()) > 0.06) or (abs(root_z0 - 0.45) > 0.02)
            print(f"AS2W_FRESET default_stance_ok={int(not reset_bad)} root_z={root_z0:.4f} "
                  f"max|joint_pos_rel|={float(np.abs(jp_rel0).max()):.4f}", flush=True)
            if reset_bad:
                raise RuntimeError(
                    "clean-chain reset is not the official stance: root_z=%.3f, "
                    "max|q-default|=%.3f (expected ~0.45 / ~0.01)"
                    % (root_z0, float(np.abs(jp_rel0).max())))

        # --- wheel bodies (support polygon + slip) and loaded-wheel force sensor.
        wheel_body_ids, wheel_body_names = robot.find_bodies([".*_foot"], preserve_order=True)
        wheel_body_ids = [int(i) for i in wheel_body_ids]
        wheel_body_names = [str(n) for n in wheel_body_names]
        sensor = env.scene.sensors["contact_forces"]
        foot_sensor_ids, _ = sensor.find_bodies([".*_foot"], preserve_order=True)
        foot_sensor_ids = [int(i) for i in foot_sensor_ids]

        leg_cols = [names.index(f"{leg}_{part}") for leg in LEGS for part in PARTS]

        tlin = tang = pw = jl = att = jt = 0.0
        ref_in, ref_n = {}, 0
        zmp = 9.0
        fric = []
        prev_tau = None
        measured_steps = 0
        fell = 0
        sum_vx = sum_vy = sum_wz = 0.0
        tilt_p95s, tilt_maxs = [], []
        ss_start = args.warmup + max(1, (args.steps - args.warmup) * 2 // 3)
        ss_n = 0
        ss_vx = ss_vy = ss_wz = 0.0
        ss_tilt = []
        t0 = time.time()

        with torch.inference_mode():
            for k in range(args.steps):
                obs = compute_obs()
                act = policy(obs)
                if tuple(act.shape[-1:]) != (ACT_DIM,):
                    raise RuntimeError("policy action last dim %r != 16" % (act.shape[-1],))
                _obs, _rew, term, _trunc, _info = env.step(act)
                term_t = _t(term)
                fell += int(term_t.sum()) if hasattr(term_t, "sum") else 0
                if k < args.warmup:
                    continue

                d = robot.data
                v = _t(d.root_lin_vel_b)
                w = _t(d.root_ang_vel_b)
                tau = _t(d.applied_torque)
                dq = _t(d.joint_vel)
                q = _t(d.joint_pos)
                g = _t(d.projected_gravity_b)

                # 1 linear tracking
                tlin += float(((v[:, :2] - cmd[:2]).norm(dim=1)
                               / max(float(cmd[:2].norm()), 0.10)).mean())
                # 2 angular tracking (absolute threshold for zero command)
                if abs(float(cmd[2])) < 1e-3:
                    tang += float((w[:, 2].abs() / 0.20).mean())
                else:
                    tang += float(((w[:, 2] - cmd[2]).abs() / abs(float(cmd[2]))).mean())
                # 3 mechanical power per kg
                pw += float((tau * dq).abs().sum(1).mean()) / MASS
                # 4 joint limit violation (12 leg joints, per-joint normalisation)
                jl_step = 0.0
                for j, idx in enumerate(leg_cols):
                    lim = JOINT_LIMIT[PARTS[j % 3]]
                    if isinstance(lim, tuple):
                        lo_, hi_ = lim
                        mid, half = (lo_ + hi_) / 2.0, (hi_ - lo_) / 2.0
                    else:
                        mid, half = 0.0, float(lim)
                    jl_step += float((((q[:, idx] - mid) / half).abs()
                                      .clamp(0.0, 1.0) ** 2).mean())
                jl += jl_step / LEG_COUNT
                # 5 attitude
                att += 1.0 - float(g[:, :2].norm(dim=1).clamp(0.0, 1.0).mean())
                # reference posture bands (official p5-p95, AGENTS 3.8)
                for leg in LEGS:
                    for part in PARTS:
                        col = names.index(f"{leg}_{part}")
                        lo_, hi_ = REF_BAND[part][leg]
                        ref_in[part] = ref_in.get(part, 0.0) + float(
                            ((q[:, col] >= lo_) & (q[:, col] <= hi_)).float().mean())
                ref_n += 1
                # 7 ZMP proxy: CoM xy inside the four wheel contacts' xy box
                pos = _t(d.body_link_pos_w)
                xs = torch.stack([pos[:, wheel_body_ids[i], 0] for i in range(4)], 1)
                ys = torch.stack([pos[:, wheel_body_ids[i], 1] for i in range(4)], 1)
                root_pos = _t(d.root_pos_w)
                cx, cy = root_pos[:, 0], root_pos[:, 1]
                mx = torch.minimum((cx - xs.min(dim=1).values).abs(),
                                   (xs.max(dim=1).values - cx).abs())
                my = torch.minimum((cy - ys.min(dim=1).values).abs(),
                                   (ys.max(dim=1).values - cy).abs())
                zmp = min(zmp, float(torch.minimum(mx, my).mean()))
                # 6 torque smoothness
                if prev_tau is not None:
                    jt += float(((tau - prev_tau).abs().mean(1) / 60.0).mean())
                prev_tau = tau.clone()
                # 8 wheel slip ratio at loaded wheels
                quat = _t(d.body_link_quat_w)[:, wheel_body_ids]
                qx, qy, qz, qw = quat.unbind(-1)
                axle = torch.stack((2.0 * (qx * qy - qz * qw),
                                    1.0 - 2.0 * (qx * qx + qz * qz),
                                    2.0 * (qy * qz + qx * qw)), -1)
                down = torch.zeros_like(axle)
                down[..., 2] = -1.0
                radial = down - (down * axle).sum(-1, keepdim=True) * axle
                radial = radial / radial.norm(dim=-1, keepdim=True).clamp_min(0.05)
                v_hub = _t(d.body_link_lin_vel_w)[:, wheel_body_ids]
                omega = _t(d.body_link_ang_vel_w)[:, wheel_body_ids]
                v_contact = v_hub + torch.cross(omega, WHEEL_RADIUS * radial, dim=-1)
                slip = (v_contact[..., :2].norm(dim=-1)
                        / (v_hub[..., :2].norm(dim=-1)
                           + WHEEL_RADIUS * omega.norm(dim=-1)).clamp_min(SLIP_V_FLOOR))
                sdata = sensor.data
                if hasattr(sdata, "net_normal_forces_w"):
                    fn = _t(sdata.net_normal_forces_w)[:, foot_sensor_ids, 2].clamp_min(0.0)
                else:  # on this Isaac build normal is exactly the z component (see A file)
                    fn = _t(sdata.net_forces_w)[:, foot_sensor_ids, 2].clamp_min(0.0)
                loaded = fn > FRICTION_LOAD_N
                if bool(loaded.any()):
                    fric.append(float(torch.quantile(slip[loaded], 0.95)))

                # diagnostics for comparison with the package's flat-ground evidence
                sum_vx += float(v[:, 0].mean())
                sum_vy += float(v[:, 1].mean())
                sum_wz += float(w[:, 2].mean())
                tilt = torch.rad2deg(torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0)))
                tilt_p95s.append(float(tilt.quantile(0.95)))
                tilt_maxs.append(float(tilt.max()))
                if k >= ss_start:            # last third = steady-state diagnostic
                    ss_n += 1
                    ss_vx += float(v[:, 0].mean())
                    ss_vy += float(v[:, 1].mean())
                    ss_wz += float(w[:, 2].mean())
                    ss_tilt.append(float(tilt.quantile(0.95)))
                measured_steps += 1

        if measured_steps == 0:
            raise RuntimeError("no measured steps (steps <= warmup)")
        nn = measured_steps
        m = dict(track_lin=tlin / nn, track_ang=tang / nn, power=pw / nn,
                 joint_limit=jl / nn, attitude=att / nn,
                 torque_smooth=jt / max(1, nn - 1), zmp_margin=zmp,
                 friction=(sum(fric) / len(fric)) if fric else 0.0)
        sub = {k: sub_score(k, v_) for k, v_ in m.items()}
        ref = {k: (v_ / max(1, ref_n * 4)) for k, v_ in ref_in.items()}
        tracking = (sub["track_lin"] + sub["track_ang"]) / 2.0
        safety = (sub["joint_limit"] + sub["attitude"] + sub["zmp_margin"]
                  + sub["friction"]) / 4.0
        quality = (sub["power"] + sub["torque_smooth"]) / 2.0
        reference = sum(ref.values()) / max(1, len(ref)) if ref else 0.0
        total = geomean([tracking, safety, quality, reference])

        diag = dict(
            measured_vx=sum_vx / nn, measured_vy=sum_vy / nn, measured_wz=sum_wz / nn,
            tilt_p95_deg=float(np.mean(tilt_p95s)) if tilt_p95s else float("nan"),
            tilt_frame_max_deg=max(tilt_maxs) if tilt_maxs else float("nan"),
            fell=fell, measured_steps=nn, warmup=args.warmup,
            elapsed_s=time.time() - t0,
            steady_steps=ss_n,
            steady_vx=(ss_vx / ss_n) if ss_n else float("nan"),
            steady_vy=(ss_vy / ss_n) if ss_n else float("nan"),
            steady_wz=(ss_wz / ss_n) if ss_n else float("nan"),
            steady_tilt_p95_deg=float(np.mean(ss_tilt)) if ss_tilt else float("nan"),
        )
        for axis, cmd_v in (("vx", vx), ("vy", vy), ("wz", wz)):
            meas = diag["measured_" + axis]
            diag["track_ratio_" + axis] = (meas / cmd_v) if abs(cmd_v) > 1e-6 else None

        rows = dict(terrain="flat", level=0, step_height=0.0,
                    command=args.command, cmd=[vx, vy, wz],
                    metrics=m, subs=sub, tracking=tracking, safety=safety,
                    quality=quality, reference=reference, ref=ref, total=total,
                    diag=diag, contract=dict(obs_dim=OBS_DIM, act_dim=ACT_DIM,
                                             leg_kp=LEG_KP, leg_kd=LEG_KD,
                                             wheel_kp=WHEEL_KP, wheel_kd=WHEEL_KD,
                                             control_hz=50, policy=args.weight or args.onnx),
                    env=dict(task=TASK, envs=args.envs, seed=args.seed,
                             randomize=args.randomize, clean_obs=args.clean_obs))
        print(f"flat    lvl0 step_h=0.000m  cmd={[vx, vy, wz]}  total={total:.3f}  "
              f"T={tracking:.3f} S={safety:.3f} Q={quality:.3f} R={reference:.3f}  "
              f"v_err={m['track_lin']:.3f} P={m['power']:.1f}W/kg "
              f"zmp={m['zmp_margin']:.3f} fric={m['friction']:.2f}  "
              f"meas vx={diag['measured_vx']:+.3f} vy={diag['measured_vy']:+.3f} "
              f"wz={diag['measured_wz']:+.3f} tilt_p95={diag['tilt_p95_deg']:.2f}deg "
              f"fell={fell}", flush=True)
        print("AS2W_GCELL " + json.dumps(rows, default=float), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=1, default=float))
            print("AS2W_FCELL wrote", args.out, flush=True)
        env.close()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 2
    finally:
        app.close()
    return code


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="AS2-W flatstep 57obs/16act RoboGauge-style evaluator (new backend)")
    ap.add_argument("--weight", default=None,
                    help="rsl_rl checkpoint .pt (model_5500.pt). Required unless --onnx.")
    ap.add_argument("--onnx", default=None, help="policy.onnx (alternative to --weight)")
    ap.add_argument("--command", default="vx", choices=sorted(CELLS),
                    help="cell preset; overridden by --cmd")
    ap.add_argument("--cmd", default=None, help="explicit 'vx,vy,wz' (overrides --command)")
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=200,
                    help="TOTAL env steps per cell (shared-GPU budget <= 12 env x 200)")
    ap.add_argument("--warmup", type=int, default=40,
                    help="prefix of --steps that is stepped but NOT scored")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randomize", type=int, default=0,
                    help="1 = keep training domain randomisation (default 0 = clean chain)")
    ap.add_argument("--clean-obs", type=int, default=0,
                    help="1 = also disable observation noise (deployment-style clean obs)")
    ap.add_argument("--robotlab-root", default=ROBOTLAB_ROOT)
    ap.add_argument("--out", default=None, help="write the cell JSON here")
    ap.add_argument("--selftest", action="store_true", help="pure contract self test, no Isaac")
    ap.add_argument("--parity", action="store_true",
                    help="validate obs/action/weights against the deploy package, no Isaac")
    ap.add_argument("--pkg", default=None,
                    help="path to AS2W_FLATSTEP_v9_DEPLOY_20261126 (for --parity)")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()
    if args.parity:
        if not args.pkg:
            print("PARITY needs --pkg <deploy package dir>", file=sys.stderr)
            return 2
        w = Path(args.weight) if args.weight else Path(args.pkg) / "01_策略" / "model_5500.pt"
        return run_parity(Path(args.pkg), w)
    if not args.weight and not args.onnx:
        print("need --weight <ckpt.pt> (or --onnx policy.onnx)", file=sys.stderr)
        return 2
    if args.cmd:
        vals = [float(x) for x in args.cmd.replace(" ", "").split(",")]
        if len(vals) != 3:
            print("--cmd must be 'vx,vy,wz'", file=sys.stderr)
            return 2
        args.cmd = tuple(vals)
    else:
        args.cmd = CELLS[args.command]
    if args.weight and not Path(args.weight).exists():
        print("missing --weight file:", args.weight, file=sys.stderr)
        return 2
    return run_cell(args)


if __name__ == "__main__":
    sys.exit(main())
