#!/usr/bin/env python3
"""搜索“杯子平放”目标位姿中，哪些朝向/高度有合法 IK。"""
import math

import mujoco
import numpy as np

TCP_OFFSET = 0.1994
CLOSE_TOOL = (0.506, 0.863, 0.0)
OBJ0 = np.array([0.0, -0.3, 0.2007])
PLACE_X = 0.2
PLACE_Y = 0.3
AZ = math.radians(-30.0)
INSERT_DEPTH = -0.03
JSON = 'scene_rl.xml'


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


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
    for it in range(300):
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
    ep = float(np.linalg.norm(p_t - p))
    Re = R @ Rc.T
    ang = math.acos(max(-1, min(1, (np.trace(Re) - 1) / 2)))
    ok = ep < 1e-3 and ang < 2e-2 and (-4.6 <= q[1] + q[2] <= -1.57)
    return ok, q, ep, math.degrees(ang)


def main():
    m = mujoco.MjModel.from_xml_path(JSON)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    names = [f'joint{i}' for i in range(1, 7)]
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    qadr = [int(m.jnt_qposadr[j]) for j in jids]
    dadr = [int(m.jnt_dofadr[j]) for j in jids]
    lows = np.array([m.jnt_range[j][0] for j in jids])
    highs = np.array([m.jnt_range[j][1] for j in jids])
    plate = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'gripper_plate')

    # 抓取时的相对位姿
    c = np.array([math.cos(AZ), math.sin(AZ), 0.0])
    R_tool = tool_rotation(AZ)
    tcp = OBJ0 - c * INSERT_DEPTH
    p_plate_grasp = tcp - R_tool @ np.array([0, 0, TCP_OFFSET])
    R_obj0 = Rx(math.pi)
    R_rel = R_tool.T @ R_obj0
    dvec = R_tool.T @ (OBJ0 - p_plate_grasp)

    R_base = Ry(-math.pi / 2) @ Rx(math.pi)
    found = 0
    for z in (0.17, 0.1974, 0.20, 0.22, 0.2474, 0.26, 0.28):
        place = np.array([PLACE_X, PLACE_Y, z])
        for yaw_deg in range(0, 360, 30):
            for roll_deg in range(0, 360, 30):
                R_place = (Rz(math.radians(yaw_deg)) @ R_base
                           @ Rz(math.radians(roll_deg)))
                R_plate = R_place @ R_rel.T
                p_plate = place - R_plate @ dvec
                ok, q, ep, ang = solve(
                    m, d, qadr, dadr, lows, highs, plate, p_plate, R_plate)
                if ok:
                    found += 1
                    if found <= 25:
                        print(f'z={z:.2f} yaw={yaw_deg:3d} roll={roll_deg:3d} '
                              f'ok sum23={q[1] + q[2]:+.2f} '
                              f'q={np.round(q, 2).tolist()}')
    print('total feasible', found)


if __name__ == '__main__':
    main()
