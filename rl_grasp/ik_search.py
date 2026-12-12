#!/usr/bin/env python3
"""搜索在给定目标位置/高度下，哪些接近方位角有合法 IK。"""
import math

import mujoco
import numpy as np

OBJECT = np.array([0.0, -0.3, 0.20])
TCP_OFFSET = 0.1994
CLOSE_TOOL = (0.506, 0.863, 0.0)
BACKOFF = 0.06
INSERT_DEPTH = -0.03


def tool_rotation(azimuth):
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    a = np.array([ca, sa, 0.0])
    c = np.array([sa, -ca, 0.0])
    e = np.array([0.0, 0.0, -1.0])
    phi = math.atan2(-CLOSE_TOOL[1], CLOSE_TOOL[0])
    cp, sp = math.cos(phi), math.sin(phi)
    xp = cp * c + sp * e
    yp = -sp * c + cp * e
    return np.column_stack([xp, yp, a])


def solve(m, d, qadr, dadr, lows, highs, plate, p_t, R):
    q = np.array([d.qpos[a] for a in qadr], dtype=float)
    q = np.clip(q, lows + 0.03, highs - 0.03)
    for it in range(400):
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        p = d.xpos[plate].copy()
        Rc = d.xmat[plate].reshape(3, 3).copy()
        ep = p_t - p
        Re = R @ Rc.T
        eR = 0.5 * np.array([Re[2, 1] - Re[1, 2],
                             Re[0, 2] - Re[2, 0],
                             Re[1, 0] - Re[0, 1]])
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, p, plate)
        J = np.vstack([jp[:, dadr], jr[:, dadr]])
        e = np.concatenate([ep, eR])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        q = np.clip(q + 0.4 * dq, lows + 0.03, highs - 0.03)
        if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(eR) < 1e-3:
            break
    d.qpos[qadr] = q; mujoco.mj_forward(m, d)
    p = d.xpos[plate].copy(); Rc = d.xmat[plate].reshape(3, 3).copy()
    ep = np.linalg.norm(p_t - p)
    Re = R @ Rc.T
    ang = math.acos(max(-1, min(1, (np.trace(Re) - 1) / 2)))
    ok = ep < 1e-3 and ang < 2e-2
    sum23 = q[1] + q[2]
    ok = ok and (-4.6 <= sum23 <= -1.57)
    return q, ep, ang, ok


def main():
    m = mujoco.MjModel.from_xml_path('scene_rl.xml')
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    names = [f'joint{i}' for i in range(1, 7)]
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    qadr = [int(m.jnt_qposadr[j]) for j in jids]
    dadr = [int(m.jnt_dofadr[j]) for j in jids]
    lows = np.array([m.jnt_range[j][0] for j in jids])
    highs = np.array([m.jnt_range[j][1] for j in jids])
    plate = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'gripper_plate')
    for deg in range(-180, 181, 15):
        az = math.radians(deg)
        c = np.array([math.cos(az), math.sin(az), 0.0])
        tcp_grasp = OBJECT - c * INSERT_DEPTH
        tcp_pre = tcp_grasp - c * BACKOFF
        R = tool_rotation(az)
        results = []
        for tcp in (tcp_pre, tcp_grasp):
            p_t = tcp - R @ np.array([0, 0, TCP_OFFSET])
            q, ep, ang, ok = solve(m, d, qadr, dadr, lows, highs, plate, p_t, R)
            results.append((ok, math.degrees(ang), q[1] + q[2]))
        print(f'az {deg:+4d}: pre_ok={results[0][0]} '
              f'grasp_ok={results[1][0]} '
              f'grasp_ang={results[1][1]:.2f} sum23={results[1][2]:+.2f}')


if __name__ == '__main__':
    main()
