#!/usr/bin/env python3
"""生成供 RL 训练使用的独立 MJCF（替换掉 launch 里的占位符）。

训练场景固定使用一个已知可达的目标位姿；随机化在环境 reset 里做。
"""
import math
import os

TEMPLATE = '/home/cheng/learn_ws/src/rm_robot_mujoco/mjcf/scene.xml'
RM_SHARE = ('/home/cheng/learn_ws/install/rm_robot_description/share/'
            'rm_robot_description')
PKG_SHARE = ('/home/cheng/learn_ws/install/rm_robot_mujoco/share/'
             'rm_robot_mujoco')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scene_rl.xml')

# 目标杯初始位姿（杯口朝下）
OBJECT_POS = (0.0, -0.45, 0.225)
OBJECT_RPY = (math.pi, 0.0, 0.0)
# part4 工装（训练时不需要插入，但保留场景一致性）
PART4_POS = (0.0, 0.30, 0.20)
PART4_RPY = (0.0, 0.0, 0.0)
# 杯底到中心
OBJECT_HALF_HEIGHT = 0.075


def rpy_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def rpy_to_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def fmt(vals):
    return ' '.join(f'{v:.9f}' for v in vals)


def main():
    quat = rpy_to_quat(*PART4_RPY)
    quat_s = fmt(quat)
    R = rpy_to_matrix(*PART4_RPY)
    pin_local = (0.0, 0.0035, 0.0565)
    pin = tuple(PART4_POS[i] + sum(R[i][j] * pin_local[j] for j in range(3))
                for i in range(3))
    pin_s = fmt(pin)

    obj_quat = rpy_to_quat(*OBJECT_RPY)
    obj_quat_s = fmt(obj_quat)
    obj_pos_s = fmt(OBJECT_POS)

    table_h = OBJECT_POS[2] - OBJECT_HALF_HEIGHT
    table_pos_s = fmt((OBJECT_POS[0], OBJECT_POS[1], table_h / 2.0))
    table_half_h_s = f'{table_h / 2.0:.9f}'
    pin_vis_s = f'{table_h / 2.0 + 0.053:.9f}'
    pin_col_s = f'{table_h / 2.0 + 0.050:.9f}'

    text = open(TEMPLATE, 'r', encoding='utf-8').read()
    replacements = {
        '@RM@': RM_SHARE,
        '@PKG@': PKG_SHARE,
        '@PART4_POS@': fmt(PART4_POS),
        '@PART4_QUAT@': quat_s,
        '@PIN_TOP_POS@': pin_s,
        '@PIN_TOP_QUAT@': quat_s,
        '@PIN_TOP_QPOS@': f'{pin_s} {quat_s}',
        '@OBJECT_POS@': obj_pos_s,
        '@OBJECT_QUAT@': obj_quat_s,
        '@OBJECT_QPOS@': f'{obj_pos_s} {obj_quat_s}',
        '@TABLE_POS@': table_pos_s,
        '@TABLE_HALF_H@': table_half_h_s,
        '@TABLE_PIN_VIS_Z@': pin_vis_s,
        '@TABLE_PIN_COL_Z@': pin_col_s,
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    # 刚性夹持会把杯子拖着经过定位销/台面，接触约束可能暴涨；
    # 默认 14 MB 的 MuJoCo arena 会 stack overflow，这里加大到 128 MB。
    text = text.replace(
        '<compiler angle="radian" autolimits="true"/>',
        '<compiler angle="radian" autolimits="true"/>\n'
        '  <size memory="128M"/>')
    left = [k for k in replacements if k in text]
    if left:
        raise RuntimeError(f'未替换的占位符: {left}')

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'wrote {OUT}')
    print(f'object at {OBJECT_POS}, table top z={table_h:.3f}')


if __name__ == '__main__':
    main()
