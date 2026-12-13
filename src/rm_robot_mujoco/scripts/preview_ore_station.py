#!/usr/bin/env python3
"""取矿站 + 六个径向杯子的 MuJoCo 预览（不需要 ROS/launch）。

取矿站来自 SolidWorks STEP（mm）。这里用已经转换好的
`meshes/station/ore_station.stl`，按 docs/ore_station.md 里记录的变换
摆到机器人正前方，并把六个 str3d 杯按“杯底套轴肩、杯口朝外”的姿态
放到六根径向销上，渲染几张 PNG 方便检查。

依赖（用带 mujoco 的 Python，例如 rl_grasp/venv）：
    pip install mujoco matplotlib

用法：
    /home/cheng/learn_ws/rl_grasp/venv/bin/python \
        src/rm_robot_mujoco/scripts/preview_ore_station.py [输出目录]

输出目录默认是 `<包>/docs/preview/`，图片：
    overview.png  工装 + 机器人全景
    ring.png      六个径向销/杯子的正面
    top.png       俯视

如果 EGL 不可用，可试：
    MUJOCO_GL=glfw .../python preview_ore_station.py
"""
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.dirname(os.path.dirname(PKG))
RM = os.environ.get(
    'RM_DESCRIPTION_DIR',
    os.path.join(WS, 'install', 'rm_robot_description', 'share',
                 'rm_robot_description'))
MUJOCO_SHARE = os.environ.get(
    'RM_MUJOCO_SHARE',
    os.path.join(WS, 'install', 'rm_robot_mujoco', 'share',
                 'rm_robot_mujoco'))
SCENE_TEMPLATE = os.path.join(PKG, 'mjcf', 'scene.xml')
STATION_STL = os.path.join(PKG, 'meshes', 'station', 'ore_station.stl')

# 工装变换：STEP 里六个径向销的中心圆在 (x≈13202, y≈8175.7, z≈-1112) mm；
# 绕 z 转 -90° 让销朝 +y（机器人方向），并把中心放到世界 (0, -0.55, 0.45)。
STATION_POS = (-8.17568, 12.701, 1.562)
STATION_QUAT = (0.7071068, 0.0, 0.0, -0.7071068)   # wxyz, Rz(-90°)

# 六根径向销：轴线在 y-z 平面（STEP 原生坐标）内，每 60° 一根。
# 轴肩 r≈45 mm 在径向 72..100 mm，细轴 r≈16 mm 伸到 178 mm。
ARM_ANGLES_DEG = (28.5, 88.5, 148.5, 208.5, 268.5, 328.5)
ARM_PLANE_Y = -0.5013          # 径向臂所在平面（世界 y）
RING_CENTER_Z = 0.45           # 销中心圆的世界高度
CUP_CENTER_RADIUS = 0.175      # 杯心到销中心的径向距离（m）


def build_scene_xml(out_xml):
    if not os.path.isfile(SCENE_TEMPLATE):
        raise SystemExit(f'找不到 {SCENE_TEMPLATE}')
    if not os.path.isfile(STATION_STL):
        raise SystemExit(f'找不到 {STATION_STL}')
    text = open(SCENE_TEMPLATE, encoding='utf-8').read()
    rep = {
        '@RM@': RM,
        '@PKG@': MUJOCO_SHARE,
        '@TABLE_POS@': '5 5 0',
        '@TABLE_HALF_H@': '0.075',
        '@TABLE_PIN_VIS_Z@': '0.053',
        '@TABLE_PIN_COL_Z@': '0.05',
        '@OBJECT_POS@': '5 5 0.2',
        '@OBJECT_QUAT@': '0 1 0 0',
        '@OBJECT_QPOS@': '5 5 0.2 0 1 0 0',
        '@PART4_POS@': '2 2 0.2',
        '@PART4_QUAT@': '1 0 0 0',
        '@PIN_TOP_POS@': '2 2.0035 0.2565',
        '@PIN_TOP_QUAT@': '1 0 0 0',
        '@PIN_TOP_QPOS@': '2 2.0035 0.2565 1 0 0 0',
    }
    for key, val in rep.items():
        text = text.replace(key, val)
    text = text.replace(
        '<global azimuth="120" elevation="-20"/>',
        '<global azimuth="120" elevation="-20" '
        'offwidth="1280" offheight="960"/>')

    asset = ('    <mesh name="ore_station" '
             f'file="{STATION_STL}" scale="0.001 0.001 0.001"/>\n  </asset>')
    text = text.replace('  </asset>', asset, 1)

    station = (
        '\n    <!-- 取矿站：六根径向销，每根有 90 mm 轴肩和 32 mm 细轴 -->\n'
        f'    <body name="ore_station" pos="{" ".join(map(str, STATION_POS))}" '
        f'quat="{" ".join(map(str, STATION_QUAT))}">\n'
        '      <geom name="ore_station_visual" type="mesh" mesh="ore_station" '
        'class="visual"/>\n'
        '    </body>')
    text = text.replace('  </worldbody>', station + '\n  </worldbody>', 1)

    cups = []
    for i, adeg in enumerate(ARM_ANGLES_DEG):
        th = math.radians(adeg)
        cx = CUP_CENTER_RADIUS * math.cos(th)
        cz = RING_CENTER_Z + CUP_CENTER_RADIUS * math.sin(th)
        # 杯底（局部 +z）朝销中心；杯口（局部 -z）朝外。
        phi = -(th + math.pi / 2.0)
        qw, qy = math.cos(phi / 2.0), math.sin(phi / 2.0)
        cups.append(
            f'    <body name="cup_{i}" pos="{cx:.6f} {ARM_PLANE_Y:.6f} '
            f'{cz:.6f}" quat="{qw:.7f} 0 {qy:.7f} 0">\n'
            '      <geom type="mesh" mesh="str3d_visual" class="visual"/>\n'
            '    </body>')
    text = text.replace('  </worldbody>', '\n'.join(cups) + '\n  </worldbody>',
                        1)

    with open(out_xml, 'w', encoding='utf-8') as f:
        f.write(text)
    return out_xml


def render(model, data, outdir):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    r = mujoco.Renderer(model, 960, 1280)
    views = [
        ('overview', (0.0, -0.55, 0.45), 1.6, -60.0, -18.0),
        ('ring', (0.0, -0.50, 0.45), 0.85, -90.0, -8.0),
        ('top', (0.0, -0.70, 0.20), 4.0, 0.0, -89.0),
    ]
    for name, lookat, dist, az, el in views:
        cam.lookat[:] = lookat
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        r.update_scene(data, cam)
        img = r.render()
        path = os.path.join(outdir, f'{name}.png')
        plt.imsave(path, img)
        print('saved', path)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        PKG, 'docs', 'preview')
    os.makedirs(outdir, exist_ok=True)
    xml = os.path.join(outdir, 'ore_station_preview.xml')
    build_scene_xml(xml)

    os.environ.setdefault('MUJOCO_GL', 'egl')
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    print(f'nq={model.nq} ngeom={model.ngeom} nmesh={model.nmesh}')
    render(model, data, outdir)


if __name__ == '__main__':
    main()
