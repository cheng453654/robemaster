#!/usr/bin/env python3
"""用 MuJoCo 雅可比求一个靠近目标杯的预抓取关节角，供课程学习 reset 使用。"""
import math

import mujoco
import numpy as np

SCENE = 'scene_rl.xml'
ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
TCP_OFFSET = 0.1994
CLOSE_TOOL = (0.506, 0.863, 0.0)
OBJECT = np.array([0.0, -0.45, 0.225])
AZ = math.radians(-60.0)
INSERT_DEPTH = -0.03
BACKOFF = 0.06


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


def plate_from_tcp(tcp, R):
    return tcp - R @ np.array([0.0, 0.0, TCP_OFFSET])


def main():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    arm_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
                for n in ARM_JOINTS]
    qadr = [int(m.jnt_qposadr[j]) for j in arm_jids]
    dadr = [int(m.jnt_dofadr[j]) for j in arm_jids]
    lows = np.array([m.jnt_range[j][0] for j in arm_jids])
    highs = np.array([m.jnt_range[j][1] for j in arm_jids])
    plate = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'gripper_plate')

    c = np.array([math.cos(AZ), math.sin(AZ), 0.0])
    tcp_grasp = OBJECT - c * INSERT_DEPTH
    R = tool_rotation(AZ)
    for name, tcp in (('pre', tcp_grasp - c * BACKOFF),
                      ('grasp', tcp_grasp)):
        p_t = plate_from_tcp(tcp, R)
        q = np.array([d.qpos[a] for a in qadr], dtype=float)
        for it in range(500):
            d.qpos[qadr] = q
            mujoco.mj_forward(m, d)
            p = d.xpos[plate].copy()
            Rc = d.xmat[plate].reshape(3, 3).copy()
            ep = p_t - p
            Re = R @ Rc.T
            eR = 0.5 * np.array([Re[2, 1] - Re[1, 2],
                                 Re[0, 2] - Re[2, 0],
                                 Re[1, 0] - Re[0, 1]])
            jp = np.zeros((3, m.nv))
            jr = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, jr, p, plate)
            J = np.vstack([jp[:, dadr], jr[:, dadr]])
            e = np.concatenate([ep, eR])
            lam = 1e-3
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q + 0.4 * dq, lows + 0.02, highs - 0.02)
            if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(eR) < 1e-4:
                break
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        tcp_now = d.xpos[plate] + d.xmat[plate].reshape(3, 3) @ np.array(
            [0, 0, TCP_OFFSET])
        print(f'{name}: q={np.round(q, 4).tolist()}')
        print(f'  tcp_err={np.linalg.norm(tcp_now - tcp) * 1000:.2f} mm '
              f'ori_err={np.linalg.norm(eR):.4f} iters={it + 1}')
        print(f'  joint2+3={q[1] + q[2]:.3f} (firmware limit [-4.6,-1.57])')


if __name__ == '__main__':
    main()
