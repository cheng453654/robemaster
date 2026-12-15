"""Kinematics, 6-DOF IK, and smooth trajectory planning for the RM arm + gripper.

All kinematic parameters match `rm_robot_description/urdf/my_robot.urdf.xacro`
(arm.urdf.xacro + gripper.urdf.xacro) verbatim.
"""
from dataclasses import dataclass
import math
import os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot, Slerp
import yaml

# ---------------------------------------------------------------------------
# Robot URDF kinematics (base_link -> link6/gripper_plate -> gripper_base_link)
# ---------------------------------------------------------------------------
ARM_JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
GRIPPER_JOINT_NAMES = ['gripper_joint1', 'gripper_joint2']
ALL_JOINT_NAMES = ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES

JOINT_ORIGINS = [
    (0.0, 0.0, 0.0143),
    (0.0, -0.00744571, 0.1192),
    (0.0, -0.00475, 0.425),
    (-0.071, -0.01667929, 0.3138),
    (0.0, -0.0942, 0.11475),
    (0.0, 0.0942, -0.01285),
]
JOINT_AXES = [
    (0.0, 0.0, -1.0),
    (0.0, -1.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
]
ARM_LO = np.array([-6.2831853, -1.7, -2.9, -6.2831853, -2.1, -6.2831853], dtype=float)
ARM_HI = np.array([ 6.2831853,  1.7,  0.7,  6.2831853,  2.0,  6.2831853], dtype=float)
ARM_EFFORT_LIMITS = np.array([28.0, 48.0, 48.0, 12.5, 28.0, 12.5], dtype=float)
GRIPPER_EFFORT_LIMITS = np.array([10.0, 10.0], dtype=float)

# gripper_lift (0.0345) + 0.0599 from my_robot.urdf.xacro
GRIPPER_MOUNT_Z = 0.0944

# Gripper finger pivot origins in gripper_base_link
_FING0_O = np.array([0.023658902, 0.023978431, 0.02438485], dtype=float)
_FING1_O = np.array([-0.0089364896, -0.032478442, 0.02438485], dtype=float)
_MID_BASE = 0.5 * (_FING0_O + _FING1_O)

# Jaw local frame in gripper_base_link:
#   +X = finger separation axis (from link2 to link1)
#   +Y = ortho axis (parallel to cup symmetry axis when cradling cup neck)
#   +Z = gripper forward approach axis (palm -> fingertips)
JAW_SEP = (_FING0_O - _FING1_O) / np.linalg.norm(_FING0_O - _FING1_O)
JAW_Z = np.array([0.0, 0.0, 1.0], dtype=float)
JAW_ORTHO = np.cross(JAW_Z, JAW_SEP)

# Cup neck (65 mm diameter) sits centered at z = 92 mm in gripper_base_link:
#   - 18 mm clearance to gripper palm
#   - Fingers contact neck at q1 ≈ -0.21 rad with ~22 deg wrap angle (form-closure
#     with minimal transverse wedging force while sliding off the 19 mm pin shaft)
#   - Fingers' ortho span is [-1, +17] mm -> center at +8 mm along JAW_ORTHO
JAW_GRASP_Z = 0.092
JAW_GRASP_ORTHO = 0.008
P_JAW_IN_GB = np.array([_MID_BASE[0], _MID_BASE[1], JAW_GRASP_Z]) + JAW_ORTHO * JAW_GRASP_ORTHO
R_JAW_IN_GB = np.column_stack([JAW_SEP, JAW_ORTHO, JAW_Z])

# Gripper open / closed joint targets (gripper_joint1, gripper_joint2)
# At q1 = -0.65 rad, finger gap ≈ 128 mm (easily clears 65 mm cup neck & 95 mm rim).
# On release, open wider to (-0.92, +0.92) so even near the finger roots the gap
# exceeds 100 mm, guaranteeing zero pinch/hangup on release.
# Contact with 65 mm cup neck occurs near q1 ≈ -0.21 rad; commanding (-0.06, +0.06)
# builds ~0.15 rad elastic preload (~5 N*m, ~65 N normal force per finger) via the
# PhysX angular drive — strong no-slip friction without wedging the cup on the pin.
GRIP_OPEN = np.array([-0.65, 0.65], dtype=float)
GRIP_RELEASE = np.array([-0.92, 0.92], dtype=float)
# Contact with 65 mm cup neck occurs near q1 ≈ -0.21 rad; commanding (+0.02, -0.02)
# ensures both fingers saturate symmetrically at the gripper torque limit, producing
# equal opposing normal forces (zero net lateral wedging force against the pin).
GRIP_CLOSE = np.array([0.02, -0.02], dtype=float)

# ---------------------------------------------------------------------------
# Ore station & 6-cup layout (fixed relative to robot base_link at origin)
# ---------------------------------------------------------------------------
STATION_POS = np.array([-8.17568, 12.701, 1.562], dtype=float)
STATION_QUAT_WXYZ = np.array([0.7071068, 0.0, 0.0, -0.7071068], dtype=float)
PIN_ANGLES_DEG = (28.5, 88.5, 148.5, 208.5, 268.5, 328.5)
# Exact least-squares center of the 6 radial pin shafts from ore_station.stl (<0.02 mm residual)
RING_CENTER = np.array([0.00191, -0.50047, 0.44993], dtype=float)
CUP_RADIAL_DIST = 0.1705
CUP_MASS = 0.40
CUP_OUTER_RADIUS_MOUTH = 0.0475

# Safe ready posture well clear in front of the station (y = -0.28 m, z = 0.50 m, facing -Y)
Q_READY = np.array([1.50, 0.85, -2.40, 0.0, 0.0, 0.0], dtype=float)

# Default 3 non-overlapping ground placement slots near the robot base
# (can be overridden via config/place_targets.yaml)
GROUND_SLOTS = [
    (np.array([ 0.36, -0.05, 0.049]), 0.0),
    (np.array([ 0.34,  0.16, 0.049]), 0.0),
    (np.array([-0.36, -0.05, 0.049]), 0.0),
]

# Default 4th-cup hold pose (cup held horizontally in front of robot)
DEFAULT_HOLD_POSE = (np.array([-0.15, 0.22, 0.36]), 0.0)


def load_place_config(config_path=None):
    """Load configurable place slots, hold pose, and defaults from YAML.

    Returns dict with keys:
      - 'default_cups': list[int]
      - 'hold_last': bool
      - 'place_slots': list[(np.ndarray(3,), float_yaw_rad, str_name)]
      - 'hold_pose': (np.ndarray(3,), float_yaw_rad, str_name)
    """
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    default_cups = [int(x) for x in cfg.get('default_cups', [0, 5, 2, 3])]
    hold_last = bool(cfg.get('hold_last', True))

    raw_slots = cfg.get('place_slots')
    if raw_slots:
        slots = [
            (
                np.array(item['pos'], dtype=float),
                math.radians(float(item.get('yaw_deg', 0.0))),
                str(item.get('name', f'slot{i}')),
            )
            for i, item in enumerate(raw_slots)
        ]
    else:
        slots = [(p.copy(), yaw, f'slot{i}') for i, (p, yaw) in enumerate(GROUND_SLOTS)]

    raw_hold = cfg.get('hold_pose')
    if raw_hold:
        hold_pose = (
            np.array(raw_hold['pos'], dtype=float),
            math.radians(float(raw_hold.get('yaw_deg', 0.0))),
            str(raw_hold.get('name', 'hold_pose')),
        )
    else:
        hold_pose = (DEFAULT_HOLD_POSE[0].copy(), DEFAULT_HOLD_POSE[1], 'hold_pose')

    return {
        'default_cups': default_cups,
        'hold_last': hold_last,
        'place_slots': slots,
        'hold_pose': hold_pose,
    }


def _Tt(xyz):
    M = np.eye(4)
    M[:3, 3] = xyz
    return M


def _Ra(axis, angle):
    M = np.eye(4)
    a = np.asarray(axis, dtype=float)
    M[:3, :3] = Rot.from_rotvec(a / np.linalg.norm(a) * float(angle)).as_matrix()
    return M


def fk_gb(q):
    """Forward kinematics from world/base_link to gripper_base_link (4x4)."""
    T = np.eye(4)
    for i in range(6):
        T = T @ _Tt(JOINT_ORIGINS[i]) @ _Ra(JOINT_AXES[i], q[i])
    return T @ _Tt((0.0, 0.0, GRIPPER_MOUNT_Z))


def fk_jaw(q):
    """Forward kinematics from world/base_link to gripper jaw center frame (4x4)."""
    T_gb = fk_gb(q)
    T = np.eye(4)
    T[:3, :3] = T_gb[:3, :3] @ R_JAW_IN_GB
    T[:3, 3] = T_gb[:3, 3] + T_gb[:3, :3] @ P_JAW_IN_GB
    return T


def cup_pin_geometry(cup_idx):
    """Return (seat_pos, quat_wxyz, pin_axis_outward) for cup_idx in 0..5."""
    ar = math.radians(PIN_ANGLES_DEG[cup_idx])
    d_axis = np.array([math.cos(ar), 0.0, math.sin(ar)], dtype=float)
    pos = RING_CENTER + CUP_RADIAL_DIST * d_axis
    theta = -(ar + math.pi / 2.0)
    quat_wxyz = np.array([math.cos(theta / 2.0), 0.0, math.sin(theta / 2.0), 0.0], dtype=float)
    return pos, quat_wxyz, d_axis


def _wrap_continuous(q, q_ref):
    """Wrap joints 1, 4, 6 (which have ±2pi limits) to be closest to q_ref within limits."""
    q = q.copy()
    for j in (0, 3, 5):
        for shift in (-2.0 * math.pi, 2.0 * math.pi):
            cand = q[j] + shift
            if ARM_LO[j] + 0.05 <= cand <= ARM_HI[j] - 0.05:
                if abs(cand - q_ref[j]) < abs(q[j] - q_ref[j]):
                    q[j] = cand
    return q


def solve_ik_jaw(p_jaw, R_jaw, q_seed=None, extra_seeds=None):
    """Solve 6-DOF IK for desired jaw frame (p_jaw, R_jaw).

    Returns (q_arm, pos_err_m, rot_err_rad).
    """
    R_gb_des = R_jaw @ R_JAW_IN_GB.T
    p_gb_des = p_jaw - R_gb_des @ P_JAW_IN_GB

    seeds = []
    if q_seed is not None:
        seeds.append(np.asarray(q_seed, dtype=float))
    if extra_seeds:
        seeds.extend(np.asarray(s, dtype=float) for s in extra_seeds)
    if not seeds:
        seeds = [Q_READY.copy()]

    lo = ARM_LO + 0.04
    hi = ARM_HI - 0.04

    best_q = None
    best_pe = 1e9
    best_re = 1e9
    best_cost = 1e9

    for idx, q0 in enumerate(seeds):
        q0_c = np.clip(q0, lo, hi)

        def res(x):
            T = fk_gb(x)
            ep = (p_gb_des - T[:3, 3]) * 25.0
            er = Rot.from_matrix(R_gb_des @ T[:3, :3].T).as_rotvec() * 2.5
            # Very gentle preference for staying near seed (only active near singularity)
            es = (x - q0_c) * 1e-4
            return np.concatenate([ep, er, es])

        sol = least_squares(res, q0_c, bounds=(lo, hi), max_nfev=150, xtol=1e-10, ftol=1e-10)
        q_cand = sol.x
        if q_seed is not None:
            q_cand = _wrap_continuous(q_cand, q_seed)
        T = fk_gb(q_cand)
        pe = float(np.linalg.norm(p_gb_des - T[:3, 3]))
        re = float(np.linalg.norm(Rot.from_matrix(R_gb_des @ T[:3, :3].T).as_rotvec()))
        jump = float(np.linalg.norm(q_cand - q_seed)) if q_seed is not None else 0.0
        cost = pe * 100.0 + re * 10.0 + (0.01 * jump if pe < 1e-3 and re < 1e-2 else 0.0)
        if cost < best_cost:
            best_cost = cost
            best_q = q_cand
            best_pe = pe
            best_re = re
            if idx == 0 and pe < 1e-4 and re < 1e-3:
                break

    return best_q, best_pe, best_re


MAX_ARM_VEL = 2.85   # Safely inside URDF 3.0 rad/s joint velocity limit
MAX_GRIP_VEL = 4.80  # Safely inside URDF 5.0 rad/s gripper velocity limit


def quintic(u):
    """Smooth C2 quintic time-scaling s(u) and ds/du on [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    ds = 30.0 * u * u * (1.0 - u) * (1.0 - u)
    return s, ds


def scurve(u, ramp=0.22):
    """C2 smooth quintic-blended trapezoidal time-scaling s(u), ds/du on [0, 1].

    Zero velocity/acceleration/jerk at endpoints, with peak velocity factor
    1 / (1 - ramp) ≈ 1.282 (vs 1.875 for pure quintic -> ~32% faster at the
    same peak joint velocity bound).
    """
    u = float(np.clip(u, 0.0, 1.0))
    r = float(np.clip(ramp, 0.05, 0.49))
    v_peak = 1.0 / (1.0 - r)
    if u < r:
        x = u / r
        s = r * v_peak * (x ** 4) * (2.5 - 3.0 * x + x * x)
        ds = v_peak * (x ** 3) * (10.0 - 15.0 * x + 6.0 * x * x)
    elif u <= 1.0 - r:
        s = 0.5 * r * v_peak + v_peak * (u - r)
        ds = v_peak
    else:
        x = (1.0 - u) / r
        s = 1.0 - r * v_peak * (x ** 4) * (2.5 - 3.0 * x + x * x)
        ds = v_peak * (x ** 3) * (10.0 - 15.0 * x + 6.0 * x * x)
    return s, ds


@dataclass
class PhaseSegment:
    name: str
    pause_after: bool
    camera_mode: str  # 'overview' or 'closeup'
    q_traj: np.ndarray    # (N, 8) joint position targets
    qd_traj: np.ndarray   # (N, 8) joint velocity targets


def _joint_segment(q0, q1, g0, g1, duration, dt, name, pause_after=False, camera_mode='overview',
                   max_arm_vel=MAX_ARM_VEL, max_grip_vel=MAX_GRIP_VEL, ramp=0.22):
    dq_arm = q1 - q0
    dq_g = g1 - g0
    v_fac = 1.0 / (1.0 - ramp)
    min_arm_t = float(np.max(np.abs(dq_arm))) * v_fac / max_arm_vel if np.any(dq_arm != 0) else 0.0
    min_g_t = float(np.max(np.abs(dq_g))) * v_fac / max_grip_vel if np.any(dq_g != 0) else 0.0
    duration = max(float(duration), min_arm_t, min_g_t, 2.0 * dt)
    n = max(2, int(round(duration / dt)))
    q_traj = np.zeros((n, 8), dtype=float)
    qd_traj = np.zeros((n, 8), dtype=float)
    for k in range(n):
        u = (k + 1) / n
        s, ds = scurve(u, ramp=ramp)
        q_traj[k, :6] = q0 + s * dq_arm
        q_traj[k, 6:] = g0 + s * dq_g
        qd_traj[k, :6] = (ds / duration) * dq_arm
        qd_traj[k, 6:] = (ds / duration) * dq_g
    return PhaseSegment(name=name, pause_after=pause_after, camera_mode=camera_mode,
                        q_traj=q_traj, qd_traj=qd_traj)


def _bezier_joint_segment(q0, q_ctrl, q1, g0, g1, duration, dt, name,
                          pause_after=False, camera_mode='overview',
                          max_arm_vel=MAX_ARM_VEL, max_grip_vel=MAX_GRIP_VEL, ramp=0.22):
    """Single-stop C2 quadratic Bezier blend through safe control point q_ctrl.

    Avoids both midpoint full-stops and control-point overshoot while strictly
    respecting URDF joint velocity bounds.
    """
    q0 = np.asarray(q0, dtype=float)
    q_ctrl = np.asarray(q_ctrl, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    dq_g = g1 - g0
    d_max = float(max(np.max(np.abs(2.0 * (q_ctrl - q0))), np.max(np.abs(2.0 * (q1 - q_ctrl)))))
    v_fac = 1.0 / (1.0 - ramp)
    min_arm_t = d_max * v_fac / max_arm_vel if d_max > 0.0 else 0.0
    min_g_t = float(np.max(np.abs(dq_g))) * v_fac / max_grip_vel if np.any(dq_g != 0) else 0.0
    duration = max(float(duration), min_arm_t, min_g_t, 2.0 * dt)

    for attempt in range(2):
        n = max(2, int(round(duration / dt)))
        q_traj = np.zeros((n, 8), dtype=float)
        qd_traj = np.zeros((n, 8), dtype=float)
        for k in range(n):
            u = (k + 1) / n
            s, ds = scurve(u, ramp=ramp)
            om = 1.0 - s
            q_traj[k, :6] = (om * om) * q0 + (2.0 * om * s) * q_ctrl + (s * s) * q1
            dq_ds = 2.0 * om * (q_ctrl - q0) + 2.0 * s * (q1 - q_ctrl)
            qd_traj[k, :6] = (ds / duration) * dq_ds
            q_traj[k, 6:] = g0 + s * dq_g
            qd_traj[k, 6:] = (ds / duration) * dq_g
        vmax = float(np.max(np.abs(qd_traj[:, :6])))
        if vmax <= max_arm_vel * 1.02 or attempt == 1:
            break
        duration = duration * (vmax / max_arm_vel)
    return PhaseSegment(name=name, pause_after=pause_after, camera_mode=camera_mode,
                        q_traj=q_traj, qd_traj=qd_traj)


def _cartesian_segment(p0, R0, p1, R1, q_start, g0, g1, duration, dt, name,
                       pause_after=False, camera_mode='closeup',
                       max_arm_vel=MAX_ARM_VEL, ramp=0.25):
    duration = max(float(duration), 2.0 * dt)
    for attempt in range(2):
        n = max(2, int(round(duration / dt)))
        q_traj = np.zeros((n, 8), dtype=float)
        qd_traj = np.zeros((n, 8), dtype=float)
        slerp = Slerp([0.0, 1.0], Rot.from_matrix([R0, R1]))
        q_prev = q_start.copy()
        dq_g = g1 - g0
        max_pe = 0.0
        max_re = 0.0
        for k in range(n):
            u = (k + 1) / n
            s, ds = scurve(u, ramp=ramp)
            p = p0 + s * (p1 - p0)
            Rm = slerp(s).as_matrix()
            q_sol, pe, re = solve_ik_jaw(p, Rm, q_seed=q_prev)
            max_pe = max(max_pe, pe)
            max_re = max(max_re, re)
            q_traj[k, :6] = q_sol
            q_traj[k, 6:] = g0 + s * dq_g
            qd_traj[k, :6] = (q_sol - q_prev) / dt
            qd_traj[k, 6:] = (ds / duration) * dq_g
            q_prev = q_sol
        vmax = float(np.max(np.abs(qd_traj[:, :6])))
        if vmax <= max_arm_vel * 1.02 or attempt == 1:
            break
        duration = duration * (vmax / max_arm_vel)
    if max_pe > 2e-3 or max_re > 0.02:
        raise RuntimeError(
            f'Cartesian IK accuracy degraded in {name}: max_pe={max_pe*1000:.2f}mm, '
            f'max_re={math.degrees(max_re):.2f}deg'
        )
    return PhaseSegment(name=name, pause_after=pause_after, camera_mode=camera_mode,
                        q_traj=q_traj, qd_traj=qd_traj)


def _canonical_topdown_seed(p_xyz, z_high=False):
    """Canonical front-facing seed for top-down jaw poses around the robot base.

    Keeps joint1 continuous in [-1.2, +4.5] rad (avoiding shoulder flips when
    switching between right-side and left-side targets).
    """
    a = math.atan2(-float(p_xyz[1]), float(p_xyz[0]))
    if a < -1.2:
        a += 2.0 * math.pi
    if z_high:
        return np.array([a, 0.35, -2.05, 0.0, 1.25, 0.5], dtype=float)
    return np.array([a, 0.05, -2.25, 0.0, 0.95, 0.5], dtype=float)


def _wrap_wrist_only(q, q_ref):
    """Wrap wrist joints (joint4, joint6) closest to q_ref across full multiples of 2*pi."""
    q = q.copy()
    for j in (3, 5):
        best = q[j]
        for k in (-2, -1, 0, 1, 2):
            cand = q[j] + k * 2.0 * math.pi
            if ARM_LO[j] + 0.05 <= cand <= ARM_HI[j] - 0.05:
                if abs(cand - q_ref[j]) < abs(best - q_ref[j]):
                    best = cand
        q[j] = best
    return q


def _topdown_R(yaw_rad):
    w_z = np.array([0.0, 0.0, -1.0])
    w_y = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0])
    w_x = np.cross(w_y, w_z)
    return np.column_stack([w_x, w_y, w_z])


def _solve_topdown_min_rot(p_target, yaw_rad, q_ref, z_high=False):
    """Solve top-down IK exploiting 180-deg flat-cup symmetry (yaw vs yaw+pi)
    to minimize bottleneck wrist rotation (L_inf joint distance from q_ref).
    """
    seed_base = _canonical_topdown_seed(p_target, z_high=z_high)
    best = None
    for dyaw in (0.0, math.pi):
        R_cand = _topdown_R(yaw_rad + dyaw)
        q_sol, pe, re = solve_ik_jaw(
            p_target, R_cand, q_seed=seed_base, extra_seeds=[seed_base, q_ref, Q_READY]
        )
        if pe > 1e-3 or re > 1e-2:
            continue
        q_sol = _wrap_wrist_only(q_sol, q_ref)
        cost = float(np.max(np.abs(q_sol - q_ref))) + 0.05 * float(np.linalg.norm(q_sol - q_ref))
        if best is None or cost < best[0]:
            best = (cost, q_sol, R_cand)
    if best is None:
        raise RuntimeError(f'Top-down IK failed for pos {p_target}')
    return best[1], best[2]


def choose_grasp_orientation(cup_idx, q_ref=None):
    """Choose best canonical front-facing jaw grasp orientation R_grasp for cup_idx,
    minimizing L_inf joint travel from q_ref while keeping pull smooth & branch canonical.
    """
    p_cup, _, d_axis = cup_pin_geometry(cup_idx)
    canon_seed = Q_READY.copy()
    extra_seeds = [
        canon_seed,
        np.array([1.06, 0.15, -1.94, -1.93, 0.55, 1.43]),
        np.array([1.07, 0.05, -2.26, -2.40, 0.79, 0.98]),
        np.array([1.91, 0.16, -1.92, -1.08, -0.39, 2.59]),
        np.array([1.92, 0.05, -2.24, -0.56, -0.70, -3.24]),
        np.array([1.50, 0.20, -1.80, 0.0, -0.70, 0.0]),
    ]
    w_z = np.array([0.0, -1.0, 0.0])

    best = None
    for sgn in (+1.0, -1.0):
        w_y = sgn * d_axis
        w_x = np.cross(w_y, w_z)
        R_grasp = np.column_stack([w_x, w_y, w_z])

        p_pre = p_cup + np.array([0.0, 0.11, 0.0])
        p_pull = p_cup + 0.13 * d_axis

        q_pre, pe0, re0 = solve_ik_jaw(p_pre, R_grasp, q_seed=canon_seed, extra_seeds=extra_seeds)
        q_gr, pe1, re1 = solve_ik_jaw(p_cup, R_grasp, q_seed=q_pre, extra_seeds=extra_seeds)
        q_pl, pe2, re2 = solve_ik_jaw(p_pull, R_grasp, q_seed=q_gr, extra_seeds=extra_seeds)

        if q_ref is not None:
            q_pre = _wrap_wrist_only(q_pre, q_ref)
            q_gr = _wrap_wrist_only(q_gr, q_pre)
            q_pl = _wrap_wrist_only(q_pl, q_gr)

        max_pe = max(pe0, pe1, pe2)
        max_re = max(re0, re1, re2)
        pull_jump = max(float(np.max(np.abs(q_gr - q_pre))), float(np.max(np.abs(q_pl - q_gr))))
        move_cost = float(np.max(np.abs(q_pre - q_ref))) if q_ref is not None else 0.0
        bad_branch = (q_gr[1] > 1.0) or (q_gr[0] < 0.0) or (q_gr[0] > 3.1)
        score = (max_pe > 1e-3 or max_re > 1e-2, bad_branch, move_cost + 0.5 * pull_jump)
        if best is None or score < best[0]:
            best = (score, R_grasp, q_pre, q_gr, q_pl)

    _, R_grasp, q_pre, q_gr, q_pl = best
    return R_grasp, q_pre, q_gr, q_pl


def _plan_pick_extract_lift(cup_idx, q_start, dt, s, via_ready=False, g_start=None):
    """Shared planning prefix: (single-stop safe transit) -> pre-grasp -> approach ->
    clamp -> axial pull off pin -> lift clear of station.
    Returns (segments, p_lift, R_grasp, q_at_lift).
    """
    p_cup, _, d_axis = cup_pin_geometry(cup_idx)
    R_grasp, q_pre, _, _ = choose_grasp_orientation(cup_idx, q_start)

    p_pre = p_cup + np.array([0.0, 0.11, 0.0])
    p_pull = p_cup + 0.13 * d_axis
    p_lift = p_pull + np.array([0.0, 0.10, 0.07 if d_axis[2] >= 0.0 else 0.08])

    g0 = GRIP_OPEN if g_start is None else np.asarray(g_start, dtype=float)
    segs = []

    # Only curve through safe high-front control point when actually crossing left <-> right
    p_cur = fk_jaw(q_start)[:3, 3]
    cross_side = via_ready and (p_cur[0] * p_pre[0] < -0.02)

    if cross_side:
        q_ctrl = np.array([
            Q_READY[0], Q_READY[1], Q_READY[2],
            0.5 * (q_start[3] + q_pre[3]),
            0.5 * (q_start[4] + q_pre[4]),
            0.5 * (q_start[5] + q_pre[5]),
        ], dtype=float)
        segs.append(_bezier_joint_segment(
            q_start, q_ctrl, q_pre, g0, GRIP_OPEN, 0.60 * s, dt,
            name=f'cup{cup_idx}: transit_to_pre_grasp', pause_after=True, camera_mode='closeup'
        ))
    else:
        segs.append(_joint_segment(
            q_start, q_pre, g0, GRIP_OPEN, 0.45 * s, dt,
            name=f'cup{cup_idx}: move_to_pre_grasp', pause_after=True, camera_mode='closeup'
        ))

    # 2. Straight-line approach along -Y to align jaw around cup mid-section/neck
    seg_app = _cartesian_segment(
        p_pre, R_grasp, p_cup, R_grasp, q_pre, GRIP_OPEN, GRIP_OPEN, 0.26 * s, dt,
        name=f'cup{cup_idx}: approach_cup_neck', pause_after=False, camera_mode='closeup'
    )
    segs.append(seg_app)
    q_at_grasp = seg_app.q_traj[-1, :6]
    segs.append(_joint_segment(
        q_at_grasp, q_at_grasp, GRIP_OPEN, GRIP_OPEN, 0.04 * s, dt,
        name=f'cup{cup_idx}: align_settle', pause_after=True, camera_mode='closeup'
    ))

    # 3. Close gripper to establish real high-friction contact & clamping on cup neck
    segs.append(_joint_segment(
        q_at_grasp, q_at_grasp, GRIP_OPEN, GRIP_CLOSE, 0.22 * s, dt,
        name=f'cup{cup_idx}: close_gripper', pause_after=False, camera_mode='closeup'
    ))
    segs.append(_joint_segment(
        q_at_grasp, q_at_grasp, GRIP_CLOSE, GRIP_CLOSE, 0.08 * s, dt,
        name=f'cup{cup_idx}: clamp_settle', pause_after=True, camera_mode='closeup'
    ))

    # 4. Straight-line pull along pin axis (+d_axis) overcoming 10 N magnetic force
    seg_pull = _cartesian_segment(
        p_cup, R_grasp, p_pull, R_grasp, q_at_grasp, GRIP_CLOSE, GRIP_CLOSE, 0.36 * s, dt,
        name=f'cup{cup_idx}: pull_off_pin', pause_after=True, camera_mode='closeup'
    )
    segs.append(seg_pull)
    q_at_pull = seg_pull.q_traj[-1, :6]

    # 5. Lift & retreat clear of station
    seg_lift = _cartesian_segment(
        p_pull, R_grasp, p_lift, R_grasp, q_at_pull, GRIP_CLOSE, GRIP_CLOSE, 0.22 * s, dt,
        name=f'cup{cup_idx}: lift_clear', pause_after=False, camera_mode='overview'
    )
    segs.append(seg_lift)
    q_at_lift = seg_lift.q_traj[-1, :6]
    return segs, p_lift, R_grasp, q_at_lift


def plan_cup_pick_and_place(cup_idx, slot_spec, q_start, dt, speed=1.0,
                            return_ready=True, via_ready=False, g_start=None):
    """Plan complete physical pick-pull-transport-place-retreat trajectory for one cup.

    `slot_spec` can be either an int index into GROUND_SLOTS or a tuple `(p_floor, yaw_rad)`.
    Returns (segments, q_end).
    """
    s = 1.0 / max(0.2, float(speed))
    if isinstance(slot_spec, int):
        p_floor, place_yaw = GROUND_SLOTS[slot_spec]
    else:
        p_floor, place_yaw = np.asarray(slot_spec[0], dtype=float), float(slot_spec[1])

    segs, _, _, q_at_lift = _plan_pick_extract_lift(
        cup_idx, q_start, dt, s, via_ready=via_ready, g_start=g_start
    )

    # Ground placement: top-down jaw (+Z = -world_Z), cup axis strictly horizontal
    p_place_above = p_floor + np.array([0.0, 0.0, 0.20])
    q_place_above, R_place = _solve_topdown_min_rot(p_place_above, place_yaw, q_at_lift, z_high=False)

    # 6. Transport to above ground placement point & orient cup axis horizontal
    segs.append(_joint_segment(
        q_at_lift, q_place_above, GRIP_CLOSE, GRIP_CLOSE, 0.45 * s, dt,
        name=f'cup{cup_idx}: transport_and_level', pause_after=False, camera_mode='overview'
    ))

    # 7. Straight-line descent to floor (cup axis horizontal) + brief touchdown settle
    seg_desc = _cartesian_segment(
        p_place_above, R_place, p_floor, R_place, q_place_above, GRIP_CLOSE, GRIP_CLOSE, 0.28 * s, dt,
        name=f'cup{cup_idx}: lower_to_ground', pause_after=True, camera_mode='overview'
    )
    segs.append(seg_desc)
    q_at_floor = seg_desc.q_traj[-1, :6]
    segs.append(_joint_segment(
        q_at_floor, q_at_floor, GRIP_CLOSE, GRIP_CLOSE, 0.04 * s, dt,
        name=f'cup{cup_idx}: touchdown_settle', pause_after=False, camera_mode='overview'
    ))

    # 8. Open gripper smoothly and wide to release cup cleanly flat on the ground
    segs.append(_joint_segment(
        q_at_floor, q_at_floor, GRIP_CLOSE, GRIP_RELEASE, 0.24 * s, dt,
        name=f'cup{cup_idx}: release_cup', pause_after=False, camera_mode='overview'
    ))
    segs.append(_joint_segment(
        q_at_floor, q_at_floor, GRIP_RELEASE, GRIP_RELEASE, 0.08 * s, dt,
        name=f'cup{cup_idx}: release_settle', pause_after=True, camera_mode='overview'
    ))

    # 9. Vertical retreat above placed cup (keep gripper wide open until clear)
    seg_ret = _cartesian_segment(
        p_floor, R_place, p_place_above, R_place, q_at_floor, GRIP_RELEASE, GRIP_OPEN, 0.20 * s, dt,
        name=f'cup{cup_idx}: retreat_up', pause_after=False, camera_mode='overview'
    )
    segs.append(seg_ret)
    q_after_ret = seg_ret.q_traj[-1, :6]

    if return_ready:
        q_ready_w = _wrap_wrist_only(Q_READY, q_after_ret)
        segs.append(_joint_segment(
            q_after_ret, q_ready_w, GRIP_OPEN, GRIP_OPEN, 0.45 * s, dt,
            name=f'cup{cup_idx}: return_ready', pause_after=False, camera_mode='overview'
        ))
        return segs, q_ready_w

    return segs, q_after_ret


def plan_cup_pick_and_hold(cup_idx, hold_spec, q_start, dt, speed=1.0,
                           hold_duration=1.0, via_ready=False, g_start=None):
    """Plan pick-pull-lift-present trajectory for the final cup kept held in hand.

    `hold_spec` is `(p_hold, yaw_rad)`. Gripper remains clamped via real contact
    friction through presentation and the `hold_duration` stability verification.
    Returns (segments, q_end).
    """
    s = 1.0 / max(0.2, float(speed))
    p_hold = np.asarray(hold_spec[0], dtype=float)
    hold_yaw = float(hold_spec[1])

    segs, _, _, q_at_lift = _plan_pick_extract_lift(
        cup_idx, q_start, dt, s, via_ready=via_ready, g_start=g_start
    )

    q_hold, _ = _solve_topdown_min_rot(p_hold, hold_yaw, q_at_lift, z_high=True)

    # 6. Move to presentation / hold pose while keeping gripper clamped
    segs.append(_joint_segment(
        q_at_lift, q_hold, GRIP_CLOSE, GRIP_CLOSE, 0.50 * s, dt,
        name=f'cup{cup_idx}: move_to_hold', pause_after=True, camera_mode='overview'
    ))

    # 7. Hold stably in gripper for >= 1.0s to verify zero slip / drop
    segs.append(_joint_segment(
        q_hold, q_hold, GRIP_CLOSE, GRIP_CLOSE, max(1.0, float(hold_duration)), dt,
        name=f'cup{cup_idx}: hold_verify', pause_after=False, camera_mode='overview'
    ))

    return segs, q_hold
