#!/usr/bin/env python3
"""Build self-contained Isaac Sim assets for the RM robot + ore station pick task.

Generates under src/rm_robot_isaac/assets/:
  1. my_robot_isaac.urdf  (expanded from rm_robot_description/urdf/my_robot.urdf.xacro,
                           mimic tag removed so both gripper fingers have independent
                           symmetric PhysX joint drives)
  2. my_robot_usd/        (Isaac Sim URDFImporter USD output with fixed base)
  3. finger_coacd/        (exact CoACD convex hull decomposition of gripper_link1 and
                           gripper_link2 in their local link frames, preserving the
                           concave inner jaw geometry)
  4. ore_pins/            (exact 6 radial pin meshes extracted from ore_station.stl
                           for zero-error static triangleMesh collision)

Usage:
    OMNI_KIT_ACCEPT_EULA=YES /home/cheng453654/isaacsim/venv/bin/python \
        src/rm_robot_isaac/build_assets.py
"""
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
WS_SRC = os.path.dirname(HERE)
ASSETS = os.path.join(HERE, 'assets')

XACRO_PATH = os.path.join(WS_SRC, 'rm_robot_description', 'urdf', 'my_robot.urdf.xacro')
DESC_DIR = os.path.join(WS_SRC, 'rm_robot_description')
MESH_DIR = os.path.join(DESC_DIR, 'meshes')
STATION_STL = os.path.join(WS_SRC, 'rm_robot_mujoco', 'meshes', 'station', 'ore_station.stl')
CUP_OBJ = os.path.join(DESC_DIR, 'models', 'str3d_object', 'meshes', 'Str3D_bbox_center.obj')

# Finger visual mesh definitions (verbatim from gripper.urdf.xacro)
FINGER_DEFS = {
    'gripper_link1': (
        (-0.9243301, -0.046692101, 0.50397024),
        (-3.1415927, -1.0471975, 0.0),
        ['part_003_-_-2.stl', 'part_008_-_-2.stl', 'part_006_-_-2.stl'],
    ),
    'gripper_link2': (
        (-0.85913931, -0.046692101, 0.50397024),
        (-3.1415927, -1.0471975, 0.0),
        ['part_005_-_-2.stl', 'part_004_-_-2.stl', 'part_007_-_-2.stl'],
    ),
}

# Station radial pin geometry in STL native mm frame
RING_Y_MM = 8175.68
RING_Z_MM = -1112.0
ANGLES_DEG = (28.5, 88.5, 148.5, 208.5, 268.5, 328.5)
T_MIN_MM, T_MAX_MM = 40.0, 195.0
X_MIN_MM, X_MAX_MM = 13100.0, 13300.0
WEDGE_DEG = 30.0


def build_urdf():
    os.makedirs(ASSETS, exist_ok=True)
    cmd = f'source /opt/ros/jazzy/setup.bash && xacro "{XACRO_PATH}" use_gazebo:=false'
    urdf_xml = subprocess.check_output(['bash', '-lc', cmd], text=True)
    urdf_xml = urdf_xml.replace('package://rm_robot_description', DESC_DIR)
    # Remove <mimic .../> so both gripper_joint1 and gripper_joint2 have symmetric PhysX drives
    urdf_xml = re.sub(r'<mimic[^/]*/>', '', urdf_xml)
    # Match gripper_joint2 limits symmetrically to -gripper_joint1 ([-1.163, 0.110] -> [-0.110, 1.163])
    urdf_xml = urdf_xml.replace(
        '<limit effort="10" lower="-1.57" upper="1.57" velocity="5"/>',
        '<limit effort="10" lower="-0.110" upper="1.163" velocity="5"/>',
    )
    urdf_xml = urdf_xml.replace(
        '<limit lower="-1.57" upper="1.57" effort="10" velocity="5"/>',
        '<limit lower="-0.110" upper="1.163" effort="10" velocity="5"/>',
    )
    out_path = os.path.join(ASSETS, 'my_robot_isaac.urdf')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(urdf_xml)
    print(f'[assets] Wrote {out_path}')
    return out_path


def build_finger_coacd():
    import coacd

    out_dir = os.path.join(ASSETS, 'finger_coacd')
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}

    for link_name, (xyz, rpy, files) in FINGER_DEFS.items():
        T = np.eye(4)
        T[:3, :3] = Rot.from_euler('xyz', rpy).as_matrix()
        T[:3, 3] = xyz

        parts_out = []
        idx = 0
        for fn in files:
            m = trimesh.load(os.path.join(MESH_DIR, fn), force='mesh')
            m.apply_scale(0.001)
            m.apply_transform(T)
            v = np.asarray(m.vertices, dtype=np.float64)
            f = np.asarray(m.faces, dtype=np.int32)
            hulls = coacd.run_coacd(
                coacd.Mesh(v, f),
                threshold=0.015,
                max_convex_hull=10,
                preprocess_resolution=50,
            )
            for pv, pf in hulls:
                fname = f'{link_name}_{idx:02d}.obj'
                trimesh.Trimesh(vertices=np.asarray(pv), faces=np.asarray(pf)).export(
                    os.path.join(out_dir, fname)
                )
                parts_out.append(fname)
                idx += 1
        manifest[link_name] = parts_out
        print(f'[assets] {link_name}: {len(parts_out)} CoACD convex hulls')

    man_path = os.path.join(out_dir, 'manifest.json')
    with open(man_path, 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=2)
    print(f'[assets] Wrote {man_path}')


def build_pin_meshes():
    out_dir = os.path.join(ASSETS, 'ore_pins')
    os.makedirs(out_dir, exist_ok=True)
    mesh = trimesh.load(STATION_STL, force='mesh')
    centroids = mesh.triangles_center
    manifest = {}

    for i, adeg in enumerate(ANGLES_DEG):
        a = math.radians(adeg)
        d = np.array([math.cos(a), math.sin(a)])
        p = np.array([-math.sin(a), math.cos(a)])
        rel = centroids[:, 1:3] - np.array([RING_Y_MM, RING_Z_MM])
        t = rel @ d
        s = rel @ p
        ang = np.arctan2(s, t)
        mask = (
            (centroids[:, 0] > X_MIN_MM)
            & (centroids[:, 0] < X_MAX_MM)
            & (t > T_MIN_MM)
            & (t < T_MAX_MM)
            & (np.abs(ang) <= math.radians(WEDGE_DEG))
        )
        idx = np.where(mask)[0]
        arm = trimesh.Trimesh(
            vertices=mesh.vertices.copy(), faces=mesh.faces[idx].copy(), process=True
        )
        fname = f'pin_{i}.obj'
        arm.export(os.path.join(out_dir, fname))
        manifest[f'pin_{i}'] = fname
        print(f'[assets] pin_{i} ({adeg}°): {len(arm.faces)} faces')

    man_path = os.path.join(out_dir, 'manifest.json')
    with open(man_path, 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=2)
    print(f'[assets] Wrote {man_path}')


def build_robot_usd(urdf_path):
    import shutil
    from isaacsim import SimulationApp

    app = SimulationApp({'headless': True})
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    out_dir = os.path.join(ASSETS, 'my_robot_usd')
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cfg = URDFImporterConfig(
        urdf_path=urdf_path,
        usd_path=out_dir,
        merge_fixed_joints=False,
        merge_mesh=False,
        collision_from_visuals=False,
        collision_type='Convex Decomposition',
        allow_self_collision=False,
        fix_base=True,
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
    )
    imp = URDFImporter(cfg)
    out_usd = imp.import_urdf()
    print(f'[assets] Imported robot USD: {out_usd}')
    app.close()


def build_cup_hulls(n_sectors=18):
    """Build exact convex decomposition of Str3D_bbox_center.obj (38 hulls).

    Preserves the exact 20.5 mm inner bore (chord 20.19 mm -> +1.19 mm real
    clearance over the 19.0 mm pin shaft), exact 65.0 mm neck, 95.0 mm mouth
    flange, and 80.0 mm beveled bottom collar without CoACD bore shrinkage.
    """
    out_dir = os.path.join(ASSETS, 'cup_hulls')
    os.makedirs(out_dir, exist_ok=True)
    cup = trimesh.load(CUP_OBJ, force='mesh')
    v = cup.vertices
    hulls = []

    # Mouth rim & step (solid cap z in [-75, -31] mm)
    v_cap_a = v[v[:, 2] <= -0.0445]
    hulls.append(('mouth_rim', trimesh.Trimesh(vertices=v_cap_a).convex_hull))
    v_cap_b = v[(v[:, 2] >= -0.0455) & (v[:, 2] <= -0.0305)]
    hulls.append(('mouth_step', trimesh.Trimesh(vertices=v_cap_b).convex_hull))

    # Hollow neck (z in [-31, +40] mm) & hollow beveled bottom collar (z in [+40, +75] mm)
    dtheta = 2.0 * math.pi / n_sectors
    for k in range(n_sectors):
        a0 = k * dtheta
        a1 = (k + 1) * dtheta
        pts_neck = []
        for z in (-0.031, 0.040):
            for r in (0.0205, 0.0325):
                for a in (a0, a1):
                    pts_neck.append([r * math.cos(a), r * math.sin(a), z])
        hulls.append((f'neck_{k:02d}', trimesh.Trimesh(vertices=np.array(pts_neck)).convex_hull))

        pts_bot = []
        for z, r_in, r_out in [
            (0.040, 0.0205, 0.0375),
            (0.050, 0.0205, 0.0400),
            (0.0703, 0.0205, 0.0400),
            (0.0750, 0.0298, 0.0350),
        ]:
            for r in (r_in, r_out):
                for a in (a0, a1):
                    pts_bot.append([r * math.cos(a), r * math.sin(a), z])
        hulls.append((f'bot_{k:02d}', trimesh.Trimesh(vertices=np.array(pts_bot)).convex_hull))

    names = []
    for hname, hm in hulls:
        fname = f'{hname}.obj'
        hm.export(os.path.join(out_dir, fname))
        names.append(fname)
    man_path = os.path.join(out_dir, 'manifest.json')
    with open(man_path, 'w', encoding='utf-8') as fh:
        json.dump({'cup_hulls': names}, fh, indent=2)
    print(f'[assets] Built {len(names)} exact cup convex hulls -> {man_path}')


def main():
    urdf_path = build_urdf()
    build_finger_coacd()
    build_pin_meshes()
    build_cup_hulls()
    build_robot_usd(urdf_path)
    print('[assets] All assets built successfully.')


if __name__ == '__main__':
    main()
