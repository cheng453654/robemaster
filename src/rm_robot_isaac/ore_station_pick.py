#!/usr/bin/env python3
"""Physical ore-station cup pick-and-place simulation in Isaac Sim.

Physics & constraint compliance:
  - All 6 cups are dynamic rigid bodies from t = 0 (never kinematic, never welded,
    never teleported).
  - Arm & gripper move strictly via PhysX angular joint drives (PD position +
    velocity targets clamped to URDF effort limits).
  - Accurate collision geometry:
      * Cups: 38-piece exact convex decomposition preserving 20.5 mm bore & outer contour.
      * Station pins: 6 exact static triangle meshes extracted from ore_station.stl.
      * Gripper fingers: 30 CoACD convex hulls per finger preserving the concave jaw.
  - Per-cup 10 N body-frame magnetic force holds all 6 cups on their radial pins;
    extraction physically overcomes the magnet force and detaches to 0 N once clear.

Usage:
  # Stage 2 default (pick 4 cups: place 3 on configurable ground slots, hold 4th in hand)
  OMNI_KIT_ACCEPT_EULA=YES /home/cheng453654/isaacsim/venv/bin/python \\
      src/rm_robot_isaac/ore_station_pick.py --gui --camera auto

  # Stage 2 headless verification + screenshots
  OMNI_KIT_ACCEPT_EULA=YES /home/cheng453654/isaacsim/venv/bin/python \\
      src/rm_robot_isaac/ore_station_pick.py --shots /tmp/isaac_stage2_shots

  # Stage 1 single-cup mode
  OMNI_KIT_ACCEPT_EULA=YES /home/cheng453654/isaacsim/venv/bin/python \\
      src/rm_robot_isaac/ore_station_pick.py --cups 0 --gui --slow 2.0 --pause 1.5
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import kinematics as kin

WS_SRC = os.path.dirname(HERE)
ASSETS = os.path.join(HERE, 'assets')
ROBOT_USD = os.path.join(ASSETS, 'my_robot_usd', 'my_robot_isaac', 'my_robot_isaac.usda')
FINGER_COACD_DIR = os.path.join(ASSETS, 'finger_coacd')
PIN_MESH_DIR = os.path.join(ASSETS, 'ore_pins')

STATION_STL = os.path.join(WS_SRC, 'rm_robot_mujoco', 'meshes', 'station', 'ore_station.stl')
CUP_OBJ = os.path.join(WS_SRC, 'rm_robot_description', 'models', 'str3d_object', 'meshes', 'Str3D_bbox_center.obj')
CUP_COLL_DIR = os.path.join(ASSETS, 'cup_hulls')
CUP_COLL_MANIFEST = os.path.join(CUP_COLL_DIR, 'manifest.json')

DEFAULT_CONFIG = os.path.join(HERE, 'config', 'place_targets.yaml')

PHYSICS_DT = 1.0 / 120.0
RENDER_STEPS_GUI = 2  # 60 FPS rendering at 120 Hz physics

# Magnet model parameters (body-frame force along cup local +Z toward station)
MAGNET_FORCE_N = 10.0
MAGNET_FULL_AXIAL_M = 0.015   # Full 10 N while axial pull <= 15 mm
MAGNET_ZERO_AXIAL_M = 0.045   # Smoothly drops to 0 N by 45 mm axial pull
MAGNET_MAX_PERP_M = 0.050     # Drops to 0 N if off-axis by > 50 mm


def parse_args():
    ap = argparse.ArgumentParser(description='Isaac Sim physical ore-station pick-and-place')
    ap.add_argument('--config', type=str, default=DEFAULT_CONFIG,
                    help='YAML config for ground placement slots and 4th-cup hold pose')
    ap.add_argument('--cups', type=str, default='',
                    help='Comma-separated cup indices (0..5). Omit to use default_cups from config (0,5,2,3)')
    ap.add_argument('--hold-last', dest='hold_last', action='store_true', default=None,
                    help='Keep the final picked cup held in the gripper instead of placing on ground')
    ap.add_argument('--no-hold-last', dest='hold_last', action='store_false',
                    help='Place all picked cups on ground slots (disable hold-last)')
    ap.add_argument('--gui', action='store_true', help='Open Isaac Sim graphical window')
    ap.add_argument('--slow', type=float, default=1.0,
                    help='GUI wall-clock slowdown factor (e.g. 2.0 = half speed)')
    ap.add_argument('--pause', type=float, default=0.0,
                    help='GUI pause duration (seconds) at key phase transitions')
    ap.add_argument('--speed', type=float, default=1.0,
                    help='Motion trajectory speed multiplier (default 1.0)')
    ap.add_argument('--camera', choices=['auto', 'overview', 'closeup'], default='auto',
                    help='GUI viewport camera mode')
    ap.add_argument('--shots', type=str, default='',
                    help='Directory to save phase verification PNG screenshots')
    ap.add_argument('--no-hold', action='store_true',
                    help='Exit immediately after completion instead of keeping GUI window open')
    return ap.parse_args()


def _quat_wxyz_to_mat(q):
    return Rot.from_quat([float(q[1]), float(q[2]), float(q[3]), float(q[0])]).as_matrix()


def compute_magnet_forces(cup_pos, cup_quat, seat_pos, pin_axes, detached_flags):
    """Compute per-cup body-frame magnetic forces (6, 3) along cup local +Z.

    Once a cup separates beyond MAGNET_ZERO_AXIAL_M or off-axis > MAGNET_MAX_PERP_M,
    it is marked detached and receives 0 N permanently (e.g. during transport and on ground).
    """
    forces_body = np.zeros((6, 3), dtype=np.float32)
    mags = np.zeros(6, dtype=float)
    for i in range(6):
        if detached_flags[i]:
            continue
        rel = cup_pos[i] - seat_pos[i]
        d = pin_axes[i]
        s_axial = float(np.dot(rel, d))
        r_perp = float(np.linalg.norm(rel - s_axial * d))
        R_cup = _quat_wxyz_to_mat(cup_quat[i])
        # Cup local +Z points along -d_axis when properly seated on pin
        align = float(np.dot(R_cup[:, 2], -d))

        if s_axial >= MAGNET_ZERO_AXIAL_M or r_perp >= MAGNET_MAX_PERP_M or align < 0.65:
            detached_flags[i] = True
            continue

        if s_axial <= MAGNET_FULL_AXIAL_M:
            f = MAGNET_FORCE_N
        else:
            frac = 1.0 - (s_axial - MAGNET_FULL_AXIAL_M) / (MAGNET_ZERO_AXIAL_M - MAGNET_FULL_AXIAL_M)
            f = MAGNET_FORCE_N * max(0.0, min(1.0, frac))
        forces_body[i, 2] = f
        mags[i] = f
    return forces_body, mags


def main():
    args = parse_args()
    cfg = kin.load_place_config(args.config)
    place_slots = cfg['place_slots']
    hold_pose = cfg['hold_pose']

    if args.cups.strip():
        target_cups = [int(x.strip()) for x in args.cups.split(',') if x.strip() != '']
    else:
        target_cups = list(cfg['default_cups'])

    if len(target_cups) == 0:
        raise ValueError('No target cups specified')
    if len(set(target_cups)) != len(target_cups):
        raise ValueError(f'Duplicate cup indices in {target_cups}')
    for c in target_cups:
        if c < 0 or c > 5:
            raise ValueError(f'Invalid cup index {c}; must be 0..5')

    if args.hold_last is not None:
        hold_last = args.hold_last
    elif not args.cups.strip():
        hold_last = cfg['hold_last']
    else:
        hold_last = (len(target_cups) == len(place_slots) + 1)

    num_place = len(target_cups) - (1 if hold_last else 0)
    if num_place > len(place_slots):
        raise ValueError(
            f'Need {num_place} ground place slots for cups={target_cups} (hold_last={hold_last}), '
            f'but config only defines {len(place_slots)} slots.'
        )

    if not os.path.exists(ROBOT_USD):
        raise FileNotFoundError(f'Missing {ROBOT_USD}. Run build_assets.py first.')

    # -----------------------------------------------------------------------
    # 1. Pre-plan all trajectory segments (analytical FK + numerical IK)
    # -----------------------------------------------------------------------
    print(f'[plan] Config: {args.config} ({len(place_slots)} ground slots, hold_last={hold_last})')
    print(f'[plan] Target cups: {target_cups} (place={target_cups[:num_place]}, '
          f'hold={target_cups[-1] if hold_last else None}, speed={args.speed:.2f}x) ...')
    t0_plan = time.time()
    segments = []
    # Brief initial settle so all 6 cups seat cleanly under 10 N magnet, then move
    # directly into the first cup's pre-grasp (no redundant intermediate full stop).
    q_zero = np.zeros(6, dtype=float)
    g_zero = np.zeros(2, dtype=float)
    segments.append(kin._joint_segment(
        q_zero, q_zero, g_zero, g_zero, 0.12, PHYSICS_DT,
        name='init: settle_cups_on_pins', pause_after=False, camera_mode='overview'
    ))
    q_cur = q_zero.copy()
    for idx, cup_idx in enumerate(target_cups):
        is_last = (idx == len(target_cups) - 1)
        g_init = g_zero if idx == 0 else None
        if hold_last and is_last:
            cup_segs, q_cur = kin.plan_cup_pick_and_hold(
                cup_idx, (hold_pose[0], hold_pose[1]), q_cur, PHYSICS_DT,
                speed=args.speed, hold_duration=1.0, via_ready=(idx > 0), g_start=g_init
            )
            segments.extend(cup_segs)
        else:
            slot_pos, slot_yaw, _ = place_slots[idx]
            cup_segs, q_cur = kin.plan_cup_pick_and_place(
                cup_idx, (slot_pos, slot_yaw), q_cur, PHYSICS_DT,
                speed=args.speed, return_ready=is_last, via_ready=(idx > 0), g_start=g_init
            )
            segments.extend(cup_segs)

    if not hold_last:
        # Final post-release rest check (0.6s) to confirm placed cups stay flat & stationary
        segments.append(kin._joint_segment(
            q_cur, q_cur, kin.GRIP_OPEN, kin.GRIP_OPEN, 0.60, PHYSICS_DT,
            name='final: verify_rest_on_ground', pause_after=False, camera_mode='overview'
        ))
    total_steps = sum(len(s.q_traj) for s in segments)
    print(f'[plan] Done in {time.time() - t0_plan:.2f}s: {len(segments)} phases, '
          f'{total_steps} physics steps ({total_steps * PHYSICS_DT:.2f}s sim time)')

    # -----------------------------------------------------------------------
    # 2. Launch Isaac Sim & build physical scene
    # -----------------------------------------------------------------------
    from isaacsim import SimulationApp
    app = SimulationApp({
        'headless': not args.gui,
        'window_width': 1280,
        'window_height': 720,
    })

    import omni.usd
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim

    omni.usd.get_context().open_stage(ROBOT_USD)
    stage = omni.usd.get_context().get_stage()
    for _ in range(10):
        app.update()
    stage.GetPrimAtPath('/my_robot').GetVariantSet('Physics').SetVariantSelection('physx')
    for _ in range(10):
        app.update()

    # Configure PhysX scene for stable high-friction contact
    scene_prim = stage.GetPrimAtPath('/physicsScene')
    if not scene_prim.IsValid():
        UsdPhysics.Scene.Define(stage, '/physicsScene')
        scene_prim = stage.GetPrimAtPath('/physicsScene')
    px_scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
    px_scene.CreateEnableStabilizationAttr(True)
    px_scene.CreateEnableCCDAttr(True)
    px_scene.CreateBounceThresholdAttr(0.05)

    def make_visual_mat(name, color, roughness=0.45):
        m = UsdShade.Material.Define(stage, f'/Materials/{name}')
        sh = UsdShade.Shader.Define(stage, f'/Materials/{name}/Shader')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(color)
        sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
        return m

    def make_phys_mat(name, mu_s, mu_d, restitution=0.0, combine='multiply'):
        m = UsdShade.Material.Define(stage, f'/Materials/{name}')
        pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        pm.CreateStaticFrictionAttr(mu_s)
        pm.CreateDynamicFrictionAttr(mu_d)
        pm.CreateRestitutionAttr(restitution)
        pxm = PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim())
        pxm.CreateFrictionCombineModeAttr(combine)
        pxm.CreateRestitutionCombineModeAttr('min')
        return m

    def add_mesh(path, verts, faces, translate=None, orient_wxyz=None, scale=None):
        m = UsdGeom.Mesh.Define(stage, path)
        m.CreatePointsAttr([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts])
        m.CreateFaceVertexCountsAttr([3] * len(faces))
        m.CreateFaceVertexIndicesAttr(np.asarray(faces, np.int32).flatten().tolist())
        m.CreateSubdivisionSchemeAttr('none')
        xf = UsdGeom.Xformable(m.GetPrim())
        if translate is not None:
            xf.AddTranslateOp().Set(Gf.Vec3f(*[float(x) for x in translate]))
        if orient_wxyz is not None:
            xf.AddOrientOp().Set(Gf.Quatf(*[float(x) for x in orient_wxyz]))
        if scale is not None:
            xf.AddScaleOp().Set(Gf.Vec3f(*[float(x) for x in scale]))
        return m

    mat_station_vis = make_visual_mat('station_vis', (0.50, 0.53, 0.57), roughness=0.55)
    mat_floor_vis = make_visual_mat('floor_vis', (0.42, 0.44, 0.47), roughness=0.85)
    mat_cup_target_vis = make_visual_mat('cup_target_vis', (0.95, 0.42, 0.08), roughness=0.35)
    mat_cup_other_vis = make_visual_mat('cup_other_vis', (0.14, 0.40, 0.82), roughness=0.35)
    mat_slot_vis = make_visual_mat('slot_vis', (0.18, 0.68, 0.32), roughness=0.70)

    # Physics materials (MULTIPLY combine mode on all surfaces):
    #   Finger x Cup = 3.0 x 1.0 = 3.0 static (rock-solid no-slip grasp)
    #   Pin    x Cup = 0.15 x 1.0 = 0.15 static (smooth metal pin extraction)
    #   Floor  x Cup = 0.85 x 1.0 = 0.85 static (stable ground rest)
    phys_finger = make_phys_mat('PhysFinger', mu_s=3.0, mu_d=2.5, combine='multiply')
    phys_cup = make_phys_mat('PhysCup', mu_s=1.0, mu_d=0.9, combine='multiply')
    phys_pin = make_phys_mat('PhysPin', mu_s=0.15, mu_d=0.12, combine='multiply')
    phys_floor = make_phys_mat('PhysFloor', mu_s=0.85, mu_d=0.75, combine='multiply')

    # Floor (top surface strictly at z = 0.0)
    floor = UsdGeom.Cube.Define(stage, '/floor')
    floor.CreateSizeAttr(4.0)
    fxf = UsdGeom.Xformable(floor.GetPrim())
    fxf.AddTranslateOp().Set(Gf.Vec3f(0.0, 0.0, -0.02))
    fxf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 0.01))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat_floor_vis)
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(phys_floor, materialPurpose='physics')
    # Filter collision ONLY between the bolted fixed base_link pedestal (z_min = -3.1 mm)
    # and the ground plane it is mounted on; all moving links and cups retain full floor contact.
    floor_fp = UsdPhysics.FilteredPairsAPI.Apply(floor.GetPrim())
    floor_fp.CreateFilteredPairsRel().AddTarget(Sdf.Path('/my_robot/Geometry/base_link'))

    # Subtle visual markers on the ground for active placement slots (non-colliding thin discs)
    for s_idx in range(num_place):
        sp, _, _ = place_slots[s_idx]
        mk = UsdGeom.Cylinder.Define(stage, f'/markers/slot{s_idx}')
        mk.CreateRadiusAttr(0.065)
        mk.CreateHeightAttr(0.001)
        mk.CreateAxisAttr('Z')
        mxf = UsdGeom.Xformable(mk.GetPrim())
        mxf.AddTranslateOp().Set(Gf.Vec3f(float(sp[0]), float(sp[1]), 0.0005))
        UsdShade.MaterialBindingAPI.Apply(mk.GetPrim()).Bind(mat_slot_vis)

    # Ore station visual + 6 exact static triangle-mesh pins
    st_xf = UsdGeom.Xform.Define(stage, '/ore_station')
    sx = UsdGeom.Xformable(st_xf.GetPrim())
    sx.AddTranslateOp().Set(Gf.Vec3f(*[float(v) for v in kin.STATION_POS]))
    sx.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in kin.STATION_QUAT_WXYZ]))
    sx.AddScaleOp().Set(Gf.Vec3f(0.001, 0.001, 0.001))

    st_mesh = trimesh.load(STATION_STL, force='mesh')
    vis_st = add_mesh('/ore_station/visual',
                      np.asarray(st_mesh.vertices, np.float32),
                      np.asarray(st_mesh.faces, np.int32))
    UsdShade.MaterialBindingAPI.Apply(vis_st.GetPrim()).Bind(mat_station_vis)

    pin_manifest = json.load(open(os.path.join(PIN_MESH_DIR, 'manifest.json')))
    pin_tri_total = 0
    for i in range(6):
        pmesh = trimesh.load(os.path.join(PIN_MESH_DIR, pin_manifest[f'pin_{i}']), force='mesh')
        pin_tri_total += len(pmesh.faces)
        pm_usd = add_mesh(f'/ore_station/pin_{i}_col',
                          np.asarray(pmesh.vertices, np.float32),
                          np.asarray(pmesh.faces, np.int32))
        UsdPhysics.CollisionAPI.Apply(pm_usd.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(pm_usd.GetPrim()).CreateApproximationAttr('none')
        px_col = PhysxSchema.PhysxCollisionAPI.Apply(pm_usd.GetPrim())
        px_col.CreateContactOffsetAttr(0.0005)
        px_col.CreateRestOffsetAttr(0.0)
        UsdGeom.Imageable(pm_usd.GetPrim()).MakeInvisible()
        UsdShade.MaterialBindingAPI.Apply(pm_usd.GetPrim()).Bind(phys_pin, materialPurpose='physics')
    print(f'[scene] Loaded 6 exact static triangle-mesh pins ({pin_tri_total} tris total)')

    # 6 dynamic cups with exact 38-piece convex hull decomposition
    cup_vis = trimesh.load(CUP_OBJ, force='mesh')
    cup_vis_v = np.asarray(cup_vis.vertices, np.float32)
    cup_vis_f = np.asarray(cup_vis.faces, np.int32)
    cup_coll_names = json.load(open(CUP_COLL_MANIFEST))['cup_hulls']
    cup_coll_meshes = [
        (cn[:-4], trimesh.load(os.path.join(CUP_COLL_DIR, cn), force='mesh'))
        for cn in cup_coll_names
    ]

    seat_positions = np.zeros((6, 3), dtype=float)
    pin_axes = np.zeros((6, 3), dtype=float)
    for i in range(6):
        pos, q_wxyz, d_axis = kin.cup_pin_geometry(i)
        seat_positions[i] = pos
        pin_axes[i] = d_axis
        cpath = f'/cups/cup{i}'
        cxf = UsdGeom.Xform.Define(stage, cpath)
        cx = UsdGeom.Xformable(cxf.GetPrim())
        cx.AddTranslateOp().Set(Gf.Vec3f(*[float(v) for v in pos]))
        cx.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in q_wxyz]))

        cvis = add_mesh(f'{cpath}/visual', cup_vis_v, cup_vis_f)
        UsdShade.MaterialBindingAPI.Apply(cvis.GetPrim()).Bind(
            mat_cup_target_vis if i in target_cups else mat_cup_other_vis
        )

        for cname, cm in cup_coll_meshes:
            cm_usd = add_mesh(f'{cpath}/col_{cname}',
                              np.asarray(cm.vertices, np.float32),
                              np.asarray(cm.faces, np.int32))
            UsdPhysics.CollisionAPI.Apply(cm_usd.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(cm_usd.GetPrim()).CreateApproximationAttr('convexHull')
            px_col = PhysxSchema.PhysxCollisionAPI.Apply(cm_usd.GetPrim())
            px_col.CreateContactOffsetAttr(0.0005)
            px_col.CreateRestOffsetAttr(0.0)
            UsdGeom.Imageable(cm_usd.GetPrim()).MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(cm_usd.GetPrim()).Bind(phys_cup, materialPurpose='physics')

        rb = UsdPhysics.RigidBodyAPI.Apply(cxf.GetPrim())
        rb.CreateKinematicEnabledAttr().Set(False)  # ALL 6 cups dynamic from t=0!
        UsdPhysics.MassAPI.Apply(cxf.GetPrim()).CreateMassAttr(kin.CUP_MASS)
        px_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(cxf.GetPrim())
        px_rb.CreateSolverPositionIterationCountAttr(32)
        px_rb.CreateSolverVelocityIterationCountAttr(4)
        px_rb.CreateLinearDampingAttr(0.25)
        px_rb.CreateAngularDampingAttr(0.45)
    print(f'[scene] Loaded 6 dynamic cups x {len(cup_coll_meshes)} exact convex hulls each')

    # Replace coarse single-hull URDFImporter finger colliders with exact CoACD hulls
    finger_manifest = json.load(open(os.path.join(FINGER_COACD_DIR, 'manifest.json')))
    finger_hulls_added = 0
    for link_name in ('gripper_link1', 'gripper_link2'):
        lpath = (f'/my_robot/Geometry/base_link/link1/link2/link3/link4/link5/'
                 f'gripper_plate/gripper_base_link/{link_name}')
        lprim = stage.GetPrimAtPath(lpath)
        if not lprim.IsValid():
            raise RuntimeError(f'Missing finger link prim: {lpath}')
        # Deactivate only the coarse URDFImporter collision instances (keep visual instances intact)
        for child in lprim.GetChildren():
            if child.IsInstance():
                proto = child.GetPrototype()
                if proto and any(
                    pp.HasAPI(UsdPhysics.CollisionAPI) or pp.HasAPI(UsdPhysics.MeshCollisionAPI)
                    for pp in Usd.PrimRange(proto)
                ):
                    child.SetActive(False)
        # Attach exact CoACD convex hulls preserving the concave jaw interior
        for fn in finger_manifest[link_name]:
            fm = trimesh.load(os.path.join(FINGER_COACD_DIR, fn), force='mesh')
            fm_usd = add_mesh(f'{lpath}/coacd_{fn[:-4]}',
                              np.asarray(fm.vertices, np.float32),
                              np.asarray(fm.faces, np.int32))
            UsdPhysics.CollisionAPI.Apply(fm_usd.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(fm_usd.GetPrim()).CreateApproximationAttr('convexHull')
            px_col = PhysxSchema.PhysxCollisionAPI.Apply(fm_usd.GetPrim())
            px_col.CreateContactOffsetAttr(0.0015)
            px_col.CreateRestOffsetAttr(0.0)
            UsdGeom.Imageable(fm_usd.GetPrim()).MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(fm_usd.GetPrim()).Bind(phys_finger, materialPurpose='physics')
            finger_hulls_added += 1
    print(f'[scene] Attached {finger_hulls_added} exact CoACD finger collision hulls (high friction)')

    # Set realistic geared-motor rotor reflected inertia (armature) on all revolute joints
    # so tiny distal link inertias (link5/gripper ~0.0002 kg*m^2) do not chatter under contact.
    armature_map = dict(zip(
        kin.ALL_JOINT_NAMES,
        [0.05, 0.08, 0.08, 0.03, 0.03, 0.025, 0.01, 0.01],
    ))
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/my_robot')):
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in armature_map:
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr().Set(
                float(armature_map[prim.GetName()])
            )

    # Configure articulation root solver & self-collision
    art_root = stage.GetPrimAtPath('/my_robot/Geometry/base_link')
    px_art = PhysxSchema.PhysxArticulationAPI.Apply(art_root)
    px_art.CreateEnabledSelfCollisionsAttr(False)
    px_art.CreateSolverPositionIterationCountAttr(32)
    px_art.CreateSolverVelocityIterationCountAttr(4)

    # Studio lighting (balanced contrast so robot, fingers, pins, and cups are crisp)
    dome = UsdLux.DomeLight.Define(stage, '/Lights/Dome')
    dome.CreateIntensityAttr(650.0)
    key_light = UsdLux.DistantLight.Define(stage, '/Lights/Key')
    key_light.CreateIntensityAttr(1100.0)
    kxf = UsdGeom.Xformable(key_light.GetPrim())
    kxf.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 35.0, 0.0))

    # Brighten very dark robot materials slightly for better visual inspection of gripper contact
    for prim in stage.Traverse():
        if prim.GetTypeName() == 'Shader':
            sp = str(prim.GetPath())
            if '/my_robot/' in sp:
                c_attr = prim.GetAttribute('inputs:diffuseColor')
                if c_attr and c_attr.Get() is not None:
                    c = c_attr.Get()
                    if (c[0] + c[1] + c[2]) / 3.0 < 0.25:
                        c_attr.Set(Gf.Vec3f(0.32, 0.34, 0.38))

    # -----------------------------------------------------------------------
    # 3. Configure GUI camera BEFORE world.reset() so no un-magnetized physics
    #    steps run prior to phase 00, then initialize PhysX World.
    # -----------------------------------------------------------------------
    OVERVIEW_EYE = (0.95, 1.30, 1.05) if num_place > 1 else (1.32, 0.85, 0.96)
    OVERVIEW_TGT = (0.00, -0.15, 0.24) if num_place > 1 else (0.14, -0.18, 0.24)

    def set_gui_cam(mode, cup_idx=0):
        if not args.gui:
            return
        from isaacsim.core.utils.viewports import set_camera_view
        if mode == 'closeup':
            pc, _, _ = kin.cup_pin_geometry(cup_idx)
            side = 0.85 if pc[0] >= 0.0 else -0.85
            eye = np.array([side, 0.38, 0.78])
            set_camera_view(eye=tuple(eye), target=tuple(pc))
        else:
            set_camera_view(eye=OVERVIEW_EYE, target=OVERVIEW_TGT)

    if args.gui:
        for _ in range(5):
            app.update()
        set_gui_cam('overview' if args.camera != 'closeup' else 'closeup', target_cups[0])
        print(f'[gui] Window ready (slow={args.slow}x, pause={args.pause}s, camera={args.camera})')

    # Keep rendering_dt == PHYSICS_DT so world.step(render=True) always executes
    # strictly 1 physics substep per trajectory sample k (never 2 substeps per render!).
    world = World(physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT)
    world.reset()

    art = Articulation(prim_paths_expr='/my_robot/Geometry/base_link', name='arm')
    art.initialize()
    dof_names = list(art.dof_names)
    dof_order = [dof_names.index(n) for n in kin.ALL_JOINT_NAMES]

    def to_dof(v8):
        out = np.zeros(len(dof_names), dtype=np.float32)
        for i, j in enumerate(dof_order):
            out[j] = float(v8[i])
        return out.reshape(1, -1)

    # Inertia-matched critically damped implicit PhysX PD drives strictly clamped to URDF
    # effort limits; symmetric 4.5 N*m gripper effort limit guarantees balanced clamping.
    kp_8 = np.array([2400.0, 3600.0, 3200.0, 800.0, 1000.0, 600.0, 45.0, 45.0], dtype=np.float32)
    kd_8 = np.array([140.0, 220.0, 200.0, 50.0, 65.0, 38.0, 6.0, 6.0], dtype=np.float32)
    eff_8 = np.array([28.0, 48.0, 48.0, 12.5, 28.0, 12.5, 4.5, 4.5], dtype=np.float32)
    art.set_gains(kps=to_dof(kp_8), kds=to_dof(kd_8))
    art.set_max_efforts(to_dof(eff_8))

    cups_view = RigidPrim(prim_paths_expr='/cups/cup.*', name='cups')
    cups_view.initialize()
    # Map prim index order reliably (RigidPrim regex order should be cup0..cup5, verify!)
    cup_paths = list(cups_view.prim_paths)
    cup_idx_map = [int(p.split('cup')[-1]) for p in cup_paths]
    inv_cup_map = [cup_idx_map.index(i) for i in range(6)]
    if cup_idx_map != list(range(6)):
        print(f'[warn] RigidPrim cup order = {cup_idx_map}, remapping to 0..5')

    def get_cups_state():
        p_raw, q_raw = cups_view.get_world_poses()
        return p_raw[inv_cup_map], q_raw[inv_cup_map]

    def apply_cups_body_forces(forces_0_to_5):
        f_ordered = forces_0_to_5[cup_idx_map]
        cups_view.apply_forces(f_ordered, is_global=False)

    # -----------------------------------------------------------------------
    # 4. Screenshot helper
    # -----------------------------------------------------------------------
    shot_cams = None
    if args.shots:
        os.makedirs(args.shots, exist_ok=True)
        import omni.replicator.core as rep
        from PIL import Image

        pc0, _, _ = kin.cup_pin_geometry(target_cups[0])
        cam_ov = rep.create.camera(position=OVERVIEW_EYE, look_at=OVERVIEW_TGT)
        cam_cu = rep.create.camera(
            position=(0.85, 0.72, 0.78) if num_place > 1 else (1.05, 0.65, 0.82),
            look_at=tuple(float(v) for v in (kin.RING_CENTER if num_place > 1 else pc0)),
            focal_length=35.0 if num_place > 1 else 48.0,
        )
        rp_ov = rep.create.render_product(cam_ov, (1024, 640))
        rp_cu = rep.create.render_product(cam_cu, (1024, 640))
        ann_ov = rep.AnnotatorRegistry.get_annotator('rgb')
        ann_cu = rep.AnnotatorRegistry.get_annotator('rgb')
        ann_ov.attach([rp_ov])
        ann_cu.attach([rp_cu])
        shot_cams = (Image, ann_ov, ann_cu)
        print(f'[shots] Saving verification screenshots to {args.shots}')

    shot_counter = [0]

    def save_shot(tag):
        if shot_cams is None:
            return
        Image, ann_ov, ann_cu = shot_cams
        # Render directly without pausing PhysX timeline so contact/sleep state is untouched
        for _ in range(3):
            world.render()
        for prefix, ann in [('overview', ann_ov), ('closeup', ann_cu)]:
            data = ann.get_data()
            if data is not None and data.size > 0:
                img = Image.fromarray(data[:, :, :3])
                fname = os.path.join(args.shots, f'{shot_counter[0]:02d}_{prefix}_{tag}.png')
                img.save(fname)
        shot_counter[0] += 1

    # -----------------------------------------------------------------------
    # 5. Main physics simulation loop
    # -----------------------------------------------------------------------
    detached_flags = [False] * 6
    sim_step = 0
    t_wall_start = time.time()

    # Tracking metrics per picked cup & full-run arm jitter diagnostics
    active_cup_idx = target_cups[0]
    grasp_rel_pos = None   # cup position in jaw frame right after clamp settle
    max_slip_mm = {}
    peak_magnet_pull = {}
    placed_rest_pos = {}   # cup pos right after release_settle (to check zero later drift)
    hold_start_pos = None  # 4th cup pos at start of hold_verify (to check static hold drift)
    qd_res_sq_sum = np.zeros(6, dtype=float)
    qd_res_count = 0
    qd_res_peak = 0.0
    next_frame_t = time.perf_counter()

    if args.shots:
        # Warmup 2 steps with magnet so initial shot is clean
        for _ in range(2):
            cp, cq = get_cups_state()
            fb, _ = compute_magnet_forces(cp, cq, seat_positions, pin_axes, detached_flags)
            apply_cups_body_forces(fb)
            world.step(render=False)
        save_shot('00_initial')

    for seg_i, seg in enumerate(segments):
        # Parse active cup index from segment name if present
        if seg.name.startswith('cup'):
            active_cup_idx = int(seg.name.split(':')[0][3:])

        if args.gui and args.camera == 'auto':
            set_gui_cam(seg.camera_mode, active_cup_idx)

        print(f'[phase {seg_i:02d}] {seg.name} ({len(seg.q_traj)*PHYSICS_DT:.2f}s)')

        for k in range(len(seg.q_traj)):
            q_tgt = seg.q_traj[k]
            qd_tgt = seg.qd_traj[k]

            # Real PhysX joint drive commands ONLY (never set_joint_positions!)
            art.set_joint_position_targets(to_dof(q_tgt))
            art.set_joint_velocity_targets(to_dof(qd_tgt))

            # Real per-cup 10 N body-frame magnetic force
            cp, cq = get_cups_state()
            fb, mags = compute_magnet_forces(cp, cq, seat_positions, pin_axes, detached_flags)
            apply_cups_body_forces(fb)

            do_render = args.gui and (sim_step % RENDER_STEPS_GUI == 0)
            world.step(render=do_render)
            sim_step += 1

            # Track arm velocity residual RMS (quantitative jitter metric)
            qd_act = art.get_joint_velocities()[0][dof_order][:6]
            qd_res = qd_act - qd_tgt[:6]
            qd_res_sq_sum += qd_res * qd_res
            qd_res_count += 1
            qd_res_peak = max(qd_res_peak, float(np.max(np.abs(qd_res))))

            # Track magnet force overcome during pull-off
            if 'pull_off_pin' in seg.name:
                peak_magnet_pull[active_cup_idx] = max(
                    peak_magnet_pull.get(active_cup_idx, 0.0), float(mags[active_cup_idx])
                )

            # Track cup slip relative to gripper jaw during pull/lift/transport/lower/hold
            if grasp_rel_pos is not None and any(
                tag in seg.name for tag in (
                    'pull_off_pin', 'lift_clear', 'transport_and_level',
                    'lower_to_ground', 'move_to_hold', 'hold_verify',
                )
            ):
                q_act = art.get_joint_positions()[0][dof_order]
                T_jaw = kin.fk_jaw(q_act[:6])
                p_cup_now = cp[active_cup_idx]
                p_rel_now = T_jaw[:3, :3].T @ (p_cup_now - T_jaw[:3, 3])
                slip = float(np.linalg.norm(p_rel_now - grasp_rel_pos) * 1000.0)
                max_slip_mm[active_cup_idx] = max(max_slip_mm.get(active_cup_idx, 0.0), slip)

            if args.gui and do_render and args.slow > 0.0:
                frame_period = (PHYSICS_DT * RENDER_STEPS_GUI) * args.slow
                next_frame_t += frame_period
                now_t = time.perf_counter()
                if next_frame_t > now_t:
                    time.sleep(next_frame_t - now_t)
                elif now_t - next_frame_t > 0.1:
                    next_frame_t = now_t

        # End-of-phase diagnostics
        q_act = art.get_joint_positions()[0][dof_order]
        cp, cq = get_cups_state()
        T_jaw = kin.fk_jaw(q_act[:6])
        q_err_vec = q_act[:6] - seg.q_traj[-1, :6]
        arm_err = float(np.max(np.abs(q_err_vec)))
        cpos = cp[active_cup_idx]
        print(f'           arm_err={arm_err:.4f} rad {np.round(q_err_vec, 3)} | '
              f'grip=({q_act[6]:+.3f},{q_act[7]:+.3f}) | '
              f'cup{active_cup_idx}=({cpos[0]:+.3f},{cpos[1]:+.3f},{cpos[2]:+.3f}) | '
              f'detached={detached_flags[active_cup_idx]}')

        if 'init: settle_cups_on_pins' in seg.name:
            disps = [np.linalg.norm(cp[i] - seat_positions[i]) * 1000.0 for i in range(6)]
            print(f'           [settle check] 6 cups disp (mm): {[round(d, 2) for d in disps]}')

        if 'align_settle' in seg.name:
            align_off = T_jaw[:3, :3].T @ (cp[active_cup_idx] - T_jaw[:3, 3])
            print(f'           [align check] jaw->cup local offset (mm): '
                  f'{np.round(align_off * 1000.0, 2)}')

        if 'clamp_settle' in seg.name:
            grasp_rel_pos = T_jaw[:3, :3].T @ (cp[active_cup_idx] - T_jaw[:3, 3])
            max_slip_mm[active_cup_idx] = 0.0
            print(f'           [clamp check] jaw->cup local offset (mm): '
                  f'{np.round(grasp_rel_pos * 1000.0, 2)}')

        if 'release_cup' in seg.name:
            grasp_rel_pos = None

        if 'release_settle' in seg.name:
            placed_rest_pos[active_cup_idx] = cp[active_cup_idx].copy()

        if 'move_to_hold' in seg.name:
            hold_start_pos = cp[active_cup_idx].copy()

        # Capture verification screenshots at key stages
        if args.shots and (
            ('clamp_settle' in seg.name)
            or ('pull_off_pin' in seg.name)
            or ('release_settle' in seg.name)
            or ('move_to_hold' in seg.name)
            or ('hold_verify' in seg.name)
            or ('final:' in seg.name)
            or (len(target_cups) == 1 and seg.pause_after)
        ):
            clean_tag = seg.name.replace(':', '_').replace(' ', '_')
            save_shot(clean_tag)

        # Optional GUI pause at key transitions (render viewport without advancing physics or resetting PhysX)
        if args.gui and args.pause > 0.0 and seg.pause_after:
            print(f'           [pause] Holding {args.pause:.1f}s for inspection ...')
            t_end = time.time() + args.pause
            while time.time() < t_end and app.is_running():
                world.render()
                time.sleep(0.02)
            next_frame_t = time.perf_counter()

    # -----------------------------------------------------------------------
    # 6. Final verification summary
    # -----------------------------------------------------------------------
    wall_s = time.time() - t_wall_start
    sim_s = sim_step * PHYSICS_DT
    cp, cq = get_cups_state()
    q_final = art.get_joint_positions()[0][dof_order]
    T_jaw_final = kin.fk_jaw(q_final[:6])
    qd_res_rms = np.sqrt(qd_res_sq_sum / max(1, qd_res_count))

    print('\n' + '=' * 76)
    print(f'SIMULATION COMPLETE | sim={sim_s:.2f}s | wall={wall_s:.2f}s | RTF={sim_s/wall_s:.2f}x')
    print(f'  [JITTER ] arm qd_res_rms={np.round(qd_res_rms, 4).tolist()} rad/s | '
          f'max_rms={float(np.max(qd_res_rms)):.4f} | peak={qd_res_peak:.2f} rad/s')
    print('=' * 76)
    all_ok = True
    for s_idx, c_idx in enumerate(target_cups):
        p = cp[c_idx]
        R_c = _quat_wxyz_to_mat(cq[c_idx])
        axis_tilt_deg = abs(math.degrees(math.asin(np.clip(R_c[2, 2], -1.0, 1.0))))
        slip = max_slip_mm.get(c_idx, float('nan'))
        mag_pk = peak_magnet_pull.get(c_idx, 0.0)

        if hold_last and s_idx == len(target_cups) - 1:
            jaw_dist_mm = float(np.linalg.norm(p - T_jaw_final[:3, 3]) * 1000.0)
            hold_drift_mm = (
                float(np.linalg.norm(p - hold_start_pos) * 1000.0)
                if hold_start_pos is not None else float('nan')
            )
            ok = (
                detached_flags[c_idx]
                and mag_pk >= 9.0
                and p[2] >= 0.25
                and jaw_dist_mm <= 45.0
                and hold_drift_mm <= 10.0
            )
            all_ok = all_ok and ok
            print(f'  [HELD    cup{c_idx}] status={"PASS" if ok else "FAIL"} | '
                  f'pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) | jaw_dist={jaw_dist_mm:.1f}mm | '
                  f'hold_drift={hold_drift_mm:.2f}mm | max_slip={slip:.1f}mm | '
                  f'peak_mag={mag_pk:.1f}N')
        else:
            target_slot, _, slot_name = place_slots[s_idx]
            xy_err_mm = float(np.linalg.norm(p[:2] - target_slot[:2]) * 1000.0)
            post_drift_mm = (
                float(np.linalg.norm(p - placed_rest_pos[c_idx]) * 1000.0)
                if c_idx in placed_rest_pos else 0.0
            )
            ok = (
                detached_flags[c_idx]
                and mag_pk >= 9.0
                and 0.035 <= p[2] <= 0.060
                and axis_tilt_deg <= 12.0
                and xy_err_mm <= 40.0
                and post_drift_mm <= 15.0
            )
            all_ok = all_ok and ok
            print(f'  [PLACED  cup{c_idx}] status={"PASS" if ok else "FAIL"} ({slot_name}) | '
                  f'pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) | xy_err={xy_err_mm:.1f}mm | '
                  f'tilt={axis_tilt_deg:.2f}° | drift={post_drift_mm:.1f}mm | '
                  f'slip={slip:.1f}mm | mag={mag_pk:.1f}N')

    for i in range(6):
        if i in target_cups:
            continue
        disp = float(np.linalg.norm(cp[i] - seat_positions[i]) * 1000.0)
        ok_other = (not detached_flags[i]) and disp < 10.0
        all_ok = all_ok and ok_other
        print(f'  [STATION cup{i}] status={"PASS" if ok_other else "FAIL"} | '
              f'seat_disp={disp:.2f}mm | detached={detached_flags[i]}')
    print('=' * 76)

    if args.gui and not args.no_hold:
        print('[gui] Simulation finished. Window stays open — press Ctrl-C or close window to exit.')
        try:
            while app.is_running():
                world.render()
                time.sleep(0.02)
        except KeyboardInterrupt:
            pass

    world.stop()
    app.close()
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
