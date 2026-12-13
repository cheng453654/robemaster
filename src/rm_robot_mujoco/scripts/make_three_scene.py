#!/usr/bin/env python3
"""生成三工位真实定位销场景：三个斜托板 + 定位销 + 三个独立杯子。"""
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
WS = os.path.dirname(os.path.dirname(PKG))
TEMPLATE = os.path.join(PKG, 'mjcf', 'scene.xml')
OUT = os.path.join(PKG, 'mjcf', 'scene_three_pins.xml')
RM = os.environ.get(
    'RM_DESCRIPTION_DIR',
    os.path.join(WS, 'install', 'rm_robot_description', 'share',
                 'rm_robot_description'))
MUJOCO = os.environ.get(
    'RM_MUJOCO_SHARE',
    os.path.join(WS, 'install', 'rm_robot_mujoco', 'share',
                 'rm_robot_mujoco'))
PLUGINS = os.path.join(PKG, 'config', 'mujoco_plugins_three.yaml')

# 工位：y 相同，x 和高度不同，倾斜 0/60/120°
TARGETS = [
    ((-0.30, -0.50, 0.20), 0.0),
    ((0.00, -0.50, 0.35), 60.0),
    ((0.30, -0.50, 0.45), 120.0),
]
PART4_POS = (2.0, 2.0, 0.20)
PIN_LOCAL = (0.0, 0.0035, 0.0565)
CUP_HALF = 0.075
PLATE_HALF_T = 0.010
PIN_CENTER = 0.050      # 销中心到杯口的距离（沿 -u）
PIN_HALF = 0.050        # 销半长（总长 100 mm）
PIN_COLLISION_R = 0.015
CUP_OUTER_R = 0.048     # 杯体外半径，用于摆 120° 杯的侧向支撑板
SHELF_HALF_T = 0.010


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def rpy_quat(r, p, y):
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr)


def quat_from_z(n):
    """把局部 z 轴转到 n 的四元数 (w,x,y,z)。"""
    z = (0.0, 0.0, 1.0)
    c = sum(z[i] * n[i] for i in range(3))
    v = (z[1] * n[2] - z[2] * n[1],
         z[2] * n[0] - z[0] * n[2],
         z[0] * n[1] - z[1] * n[0])
    if c < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    q = (1.0 + c, v[0], v[1], v[2])
    nq = math.sqrt(sum(x * x for x in q))
    return tuple(x / nq for x in q)


def fmt(v):
    return ' '.join(f'{x:.9f}' for x in v)


def load_template():
    text = open(TEMPLATE, encoding='utf-8').read()
    text = text.replace('@RM@', RM).replace('@PKG@', MUJOCO)
    text = text.replace(
        '<compiler angle="radian" autolimits="true"/>',
        '<compiler angle="radian" autolimits="true"/>\n'
        '  <size memory="128M"/>')
    # 手臂/手指只和环境(bit 4)碰撞，不再和可抓目标(bit 2)做窄相检测。
    # 刚性夹持由 set_free_joint_state 完成，不需要手指真实接触。
    text = text.replace('contype="1" conaffinity="6"',
                        'contype="1" conaffinity="4"')
    # 工装只和可抓目标(bit 2)碰撞，不和手臂(bit 1)碰撞。
    # 三个托板很大且倾斜，手臂从中间穿过时会卡住；这和无碰撞立柱
    # 一样，是仿真里的取放捷径，杯子本身仍然真实地压在托板/销上。
    pin_anchor = '    <!-- 台面/part4 定位销：低摩擦，让目标沿销滑动 -->'
    extra = '''    <default class="fixture_plate_collision">
      <geom group="3" contype="8" conaffinity="2"
            friction="1.0 0.05 0.001" solref="0.004 1" solimp="0.9 0.95 0.001"/>
    </default>

    <default class="fixture_pin_collision">
      <geom group="3" contype="8" conaffinity="2" condim="3"
            friction="0.05 0.005 0.0001" solref="0.004 1" solimp="0.9 0.95 0.001"/>
    </default>

'''
    text = text.replace(pin_anchor, extra + pin_anchor)

    # 取杯子 body，然后从模板里删掉单杯子/单台面
    s = text.index('<body name="str3d_object"')
    e = text.index('</body>', s) + len('</body>')
    cup_block = text[s:e]
    text = text[:s] + text[e:]

    s = text.index('<body name="table"')
    e = text.index('</body>', s) + len('</body>')
    text = text[:s] + text[e:]

    # part4 移到远处，保留 marker 插件
    q0 = rpy_quat(0, 0, 0)
    pin_top = tuple(PART4_POS[i] + PIN_LOCAL[i] for i in range(3))
    text = text.replace('@PART4_POS@', fmt(PART4_POS))
    text = text.replace('@PART4_QUAT@', fmt(q0))
    text = text.replace('@PIN_TOP_POS@', fmt(pin_top))
    text = text.replace('@PIN_TOP_QUAT@', fmt(q0))
    return text, cup_block


def make_cup(cup_block, idx, pos, tilt_deg):
    name = f'str3d_{idx}'
    R = Rx(math.pi + math.radians(tilt_deg))
    q = rpy_quat(math.pi + math.radians(tilt_deg), 0, 0)
    cup = cup_block
    cup = cup.replace('name="str3d_object"', f'name="{name}"')
    cup = cup.replace('name="str3d_free"', f'name="{name}_free"')
    cup = re.sub(r'name="str3d_(visual|\d{2})"',
                 lambda m: f'name="{name}_{m.group(1)}"', cup)
    cup = cup.replace('pos="@OBJECT_POS@" quat="@OBJECT_QUAT@"',
                      f'pos="{fmt(pos)}" quat="{fmt(q)}"')
    # 杯子有 65 个凸块碰撞体，手臂扫过时窄相碰撞会把仿真拖慢 6 倍。
    # 抓取是运动学刚性夹持，不需要手指-杯子碰撞；只保留杯子与
    # 工装/台面/销的碰撞（环境类 contype=4）。
    cup = cup.replace('class="object_collision"',
                      'class="object_collision" conaffinity="12"')
    return cup


def make_stand(idx, pos, tilt_deg):
    R = Rx(math.pi + math.radians(tilt_deg))
    u = (R[0][2], R[1][2], R[2][2])          # 杯轴（杯口方向）
    mouth = tuple(pos[i] + u[i] * CUP_HALF for i in range(3))
    normal = (-u[0], -u[1], -u[2])           # 托板法向 / 销方向
    plate_center = tuple(mouth[i] + u[i] * PLATE_HALF_T for i in range(3))
    pin_center = tuple(mouth[i] + normal[i] * PIN_CENTER for i in range(3))
    plate_q = quat_from_z(normal)
    x, y = pos[0], pos[1]
    # 立柱偏到杯子侧后方（-x），托板悬臂伸到杯子正下方，
    # 给夹爪从 +x/+y 方向接近留出空间。
    col_x = x - 0.08
    column_h = max(plate_center[2], 0.01)
    column_z = column_h / 2.0
    # 杯口朝上的 120° 杯无法靠杯口托板支撑（重力把它从销上拉走），
    # 在杯体最低点下面加一块水平托板，让杯子侧躺在托板上，销只做定位。
    shelf = ''
    if tilt_deg >= 100.0:
        g = (0.0, 0.0, -1.0)
        gu = sum(g[i] * u[i] for i in range(3))
        proj = tuple(g[i] - gu * u[i] for i in range(3))
        pn = math.sqrt(sum(v * v for v in proj)) or 1.0
        p_dn = tuple(v / pn for v in proj)
        low = tuple(pos[i] - u[i] * CUP_HALF + CUP_OUTER_R * p_dn[i]
                    for i in range(3))
        shelf = f'''
      <geom name="stand_{idx}_shelf" type="box"
            size="0.09 0.09 {SHELF_HALF_T:.6f}"
            pos="{low[0]:.6f} {low[1]:.6f} {low[2] - SHELF_HALF_T:.6f}"
            class="fixture_plate_collision" material="table_wood"/>'''
    return f'''
    <!-- 工位 {idx}: 倾斜托板 + 定位销 + 偏置立柱 -->
    <body name="stand_{idx}" pos="0 0 0">
      <!-- 立柱只做视觉支撑；碰撞关闭，避免挡夹爪 -->
      <geom name="stand_{idx}_column" type="box"
            size="0.03 0.03 {column_h / 2:.6f}"
            pos="{col_x:.6f} {y:.6f} {column_z:.6f}"
            contype="0" conaffinity="0" material="table_wood"/>{shelf}
      <geom name="stand_{idx}_plate" type="box"
            size="0.10 0.10 {PLATE_HALF_T:.6f}"
            pos="{fmt(plate_center)}" quat="{fmt(plate_q)}"
            class="fixture_plate_collision" material="table_wood"/>
      <geom name="stand_{idx}_pin_visual" type="cylinder"
            size="0.0195 {PIN_HALF:.3f}"
            pos="{fmt(pin_center)}" quat="{fmt(plate_q)}"
            contype="0" conaffinity="0" material="metal"/>
      <geom name="stand_{idx}_pin_collision" type="cylinder"
            size="{PIN_COLLISION_R:.3f} {PIN_HALF:.3f}"
            pos="{fmt(pin_center)}" quat="{fmt(plate_q)}"
            class="fixture_pin_collision"/>
    </body>
'''


def main():
    text, cup_block = load_template()
    stands, cups, qpos_cups = [], [], []
    for i, (pos, tilt) in enumerate(TARGETS, 1):
        R = Rx(math.pi + math.radians(tilt))
        q = rpy_quat(math.pi + math.radians(tilt), 0, 0)
        stands.append(make_stand(i, pos, tilt))
        cups.append(make_cup(cup_block, i, pos, tilt))
        qpos_cups.extend([*pos, *q])

    q0 = rpy_quat(0, 0, 0)
    pin_top = tuple(PART4_POS[i] + PIN_LOCAL[i] for i in range(3))
    pin_qpos = [*pin_top, *q0]
    arm_q = [0, 0, -1.70, 0, 1.5707963, 0, -0.9, 0.9]
    qpos = arm_q + qpos_cups + pin_qpos
    qvel = [0.0] * (8 + 3 * 6 + 6)

    text = text.replace('@OBJECT_QPOS@', '')
    text = text.replace('@PIN_TOP_QPOS@', fmt(pin_qpos))
    key_text = (
        f'<key name="home" qpos="{fmt(qpos)}" '
        f'qvel="{fmt(qvel)}" ctrl="0 0 -1.70 0 1.5707963 0 -0.9"/>')
    text = re.sub(r'<key name="home".*?/>', key_text, text, flags=re.S)

    insert = ''.join(stands) + ''.join(cups)
    marker = text.index('<body name="part4_object"')
    text = text[:marker] + insert + text[marker:]

    left = [p for p in ('@OBJECT', '@TABLE', '@PART4', '@PIN_TOP')
            if p in text]
    if left:
        raise RuntimeError(f'未替换占位符: {left}')
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(text)

    with open(PLUGINS, 'w', encoding='utf-8') as f:
        f.write(
            '/**:\n'
            '  ros__parameters:\n'
            '    mujoco_plugins:\n'
            '      free_joint_state_publisher:\n'
            '        type: "mujoco_ros2_control_plugins/'
            'FreeJointStatePublisherPlugin"\n'
            '        frame_id: ""\n'
            '        publish_rate: 50.0\n'
            '        body_names:\n'
            '          - str3d_1\n'
            '          - str3d_2\n'
            '          - str3d_3\n'
            '          - part4_pin_marker\n'
            '      external_wrench_plugin:\n'
            '        type: "mujoco_ros2_control_plugins/'
            'ExternalWrenchPlugin"\n')
    print('wrote', OUT)
    print('wrote', PLUGINS)


if __name__ == '__main__':
    main()
