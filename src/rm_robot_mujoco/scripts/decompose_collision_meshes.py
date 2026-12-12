#!/usr/bin/python3
"""用 CoACD 把需要接触的网格拆成凸多面体，供 MuJoCo 做精确碰撞。

MuJoCo 的 mesh 碰撞只支持凸体，直接拿原始网格会把凹腔/凹槽填成凸包。
这个脚本生成 `meshes/collision/` 下的凸分解件，`mjcf/scene.xml` 里
用它们拼出目标、手指、夹爪平板和 part4 的碰撞体。

依赖（mujoco_ros2_control 自带的转换脚本会建好这个 venv）：

    source /opt/ros/humble/setup.bash
    /opt/ros/humble/lib/mujoco_ros2_control/robot_description_to_mjcf.sh --install-only
    source ~/.ros/ros2_control/.venv/bin/activate

然后运行：

    python3 src/rm_robot_mujoco/scripts/decompose_collision_meshes.py

参数是按当前模型调过的：
  - Str3D 空心杯：64 片 / threshold 0.03，保留杯腔；
  - 手指：每块 3~6 片 / threshold 0.02；
  - 夹爪平板：每块 10 片 / threshold 0.03；
  - part4：6 片 / threshold 0.02（scene 里立柱最终用略小圆柱，见注释）。
"""

import json
import os
import time

import numpy as np
import trimesh
import coacd

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESC_ROOT = os.path.normpath(os.path.join(PKG_ROOT, '..', 'rm_robot_description'))
OUT = os.path.join(PKG_ROOT, 'meshes', 'collision')

MANIFEST = {}


def decompose(src, subdir, prefix, max_hulls, threshold, preprocess=50):
    outdir = os.path.join(OUT, subdir)
    os.makedirs(outdir, exist_ok=True)
    mesh = trimesh.load(src, force='mesh')
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    t0 = time.time()
    parts = coacd.run_coacd(
        coacd.Mesh(verts, faces), threshold=threshold,
        max_convex_hull=max_hulls, preprocess_resolution=preprocess)
    names = []
    for i, (pv, pf) in enumerate(parts):
        name = f'{prefix}_{i:02d}.obj'
        trimesh.Trimesh(vertices=np.asarray(pv), faces=np.asarray(pf)).export(
            os.path.join(outdir, name))
        names.append(name)
    MANIFEST[f'{subdir}/{prefix}'] = names
    print(f'{subdir}/{prefix}: {len(names)} parts, {time.time() - t0:.1f}s')


def main():
    os.makedirs(OUT, exist_ok=True)
    meshes = os.path.join(DESC_ROOT, 'meshes')
    models = os.path.join(DESC_ROOT, 'models')

    # 1) 手指（STL，单位 mm；scene 里 mesh scale=0.001）
    for prefix, src, max_hulls in [
        ('finger1_a', 'part_003_-_-2.stl', 4),
        ('finger1_b', 'part_008_-_-2.stl', 6),
        ('finger1_c', 'part_006_-_-2.stl', 4),
        ('finger2_a', 'part_005_-_-2.stl', 4),
        ('finger2_b', 'part_004_-_-2.stl', 4),
        ('finger2_c', 'part_007_-_-2.stl', 6),
    ]:
        decompose(os.path.join(meshes, src), 'fingers', prefix, max_hulls, 0.02)

    # 2) 夹爪平板（STL，单位 mm）
    for prefix, src in [('plate_068', 'part_068_-.stl'),
                        ('plate_069', 'part_069_-.stl')]:
        decompose(os.path.join(meshes, src), 'plate', prefix, 10, 0.03)

    # 3) part4 工装（OBJ，单位 m）
    decompose(
        os.path.join(models, 'part4_object', 'meshes', 'part4_collision.obj'),
        'part4', 'part4_collision', 6, 0.02)

    # 4) Str3D 空心杯（OBJ，单位 m）——片数多一些，尽量保留杯腔
    decompose(
        os.path.join(models, 'str3d_object', 'meshes', 'Str3D_collision.obj'),
        'str3d', 'str3d', 64, 0.03, preprocess=60)

    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(MANIFEST, f, indent=2)
    print(f'manifest written to {OUT}/manifest.json')


if __name__ == '__main__':
    main()
