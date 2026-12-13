#!/usr/bin/env python3
"""快速取放：从定位销上取下杯子 → 抬起 → 平放到台面固定位置。

复用 moveit_grasp_demo.py 的 MoveIt/刚性夹持/位姿工具，但：
  - 规划器改用 RRTConnect，速度/加速度缩放 1.0；
  - 去掉大部分固定等待、重复对准和 3 倍慢放；
  - 每个阶段打印耗时，最后打印总节拍。
"""
import copy
import importlib.util
import json
import math
import os
import time

import numpy as np
import rclpy
import toppra as ta
from toppra.algorithm import TOPPRA
from toppra.constraint import (
    JointAccelerationConstraint, JointVelocityConstraint)

DEMO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'moveit_grasp_demo.py')
spec = importlib.util.spec_from_file_location('mgd', DEMO_PATH)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

# 平放目标：杯子局部 z 轴（杯轴）水平指向世界 +x
PLACE_RPY = (math.pi, -math.pi / 2.0, 0.0)
# 固定平放点：机械臂右侧放置台 (0.2, 0.3)，台面高 0.15 m，
# 杯子平躺中心 = 0.15 + 0.0474。
PLACE_POS = (0.2, 0.3, 0.1974)
PRE_PLACE_DZ = 0.06
LIFT_DZ = 0.115
TOPPRA_VMAX = 3.0       # rad/s
TOPPRA_AMAX = 20.0      # rad/s^2
TOPPRA_POINTS = 40
PRE_GRASP_HIGH_DZ = 0.10
RETREAT_DZ = 0.04


def tool_rotation_cup(cup_axis, azimuth):
    """侧抓姿态：工具 z 轴垂直于杯轴，闭合轴绕杯壁。

    直立杯（杯轴竖直）时和 demo.tool_rotation() 完全一致；
    倾斜杯时工具姿态跟着杯轴旋转，避免手指伸进杯口。
    """
    u = demo.normalize(cup_axis)
    if u is None:
        return demo.tool_rotation(azimuth), None
    a0 = (math.cos(azimuth), math.sin(azimuth), 0.0)
    proj = tuple(a0[i] - demo.dot(a0, u) * u[i] for i in range(3))
    a = demo.normalize(proj)
    if a is None or demo.norm(a) < 0.15:
        b0 = (-math.sin(azimuth), math.cos(azimuth), 0.0)
        proj = tuple(b0[i] - demo.dot(b0, u) * u[i] for i in range(3))
        a = demo.normalize(proj)
    if a is None:
        return demo.tool_rotation(azimuth), None
    up = (-u[0], -u[1], -u[2])       # 杯底/封闭端方向
    c = demo.normalize(demo.cross(a, up))
    if c is None:
        return demo.tool_rotation(azimuth), None
    e = demo.cross(a, c)
    phi = math.atan2(-demo.CLOSE_TOOL[1], demo.CLOSE_TOOL[0])
    cp, sp = math.cos(phi), math.sin(phi)
    xp = tuple(cp * c[i] + sp * e[i] for i in range(3))
    yp = tuple(-sp * c[i] + cp * e[i] for i in range(3))
    R = [[xp[i], yp[i], a[i]] for i in range(3)]
    return R, a


class FastPlaceDemo(demo.MujocoGraspDemo):
    def __init__(self):
        super().__init__()
        self.traj_records = []
        self.declare_parameter('toppra_vmax', TOPPRA_VMAX)
        self.declare_parameter('toppra_amax', TOPPRA_AMAX)
        self.declare_parameter('ik_speed', 3.0)
        self.declare_parameter('cycles', 1)

    def _record_traj(self, tag, joint_names, points):
        try:
            rec = {
                'tag': tag,
                'joint_names': list(joint_names),
                'positions': [[float(v) for v in p.positions] for p in points],
                'times': [
                    p.time_from_start.sec
                    + p.time_from_start.nanosec * 1e-9 for p in points],
            }
            self.traj_records.append(rec)
            with open('/tmp/fast_place_trajs.json', 'w') as f:
                json.dump(self.traj_records, f)
        except Exception as exc:
            self.get_logger().warn(f'记录轨迹失败: {exc}')

    def _toppra_retime(self, trajectory):
        """把 MoveIt 给的关节路径重新做时间最优参数化。"""
        try:
            jt = trajectory.joint_trajectory
            pts = jt.points
            if len(pts) < 2:
                return
            q = np.array([[float(v) for v in p.positions] for p in pts])
            keep = [0]
            for i in range(1, len(q)):
                if np.linalg.norm(q[i] - q[keep[-1]]) > 1e-9:
                    keep.append(i)
            q = q[keep]
            if len(q) < 2:
                return
            ss = np.concatenate([[0.0], np.cumsum(
                np.linalg.norm(np.diff(q, axis=0), axis=1))])
            if ss[-1] < 1e-6:
                return
            path = ta.SplineInterpolator(ss, q)
            dof = q.shape[1]
            vmax = float(self.get_parameter('toppra_vmax').value)
            amax = float(self.get_parameter('toppra_amax').value)
            vlim = np.array([[-vmax, vmax]] * dof)
            alim = np.array([[-amax, amax]] * dof)
            algo = TOPPRA(
                [JointVelocityConstraint(vlim),
                 JointAccelerationConstraint(alim)],
                path, solver_wrapper='seidel')
            tr = algo.compute_trajectory(0, 0)
            if tr is None:
                return
            new_pts = []
            for i in range(TOPPRA_POINTS):
                t = tr.duration * i / (TOPPRA_POINTS - 1)
                pt = demo.JointTrajectoryPoint()
                pt.positions = [float(v) for v in tr.eval(t)]
                pt.time_from_start.sec = int(t)
                pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
                new_pts.append(pt)
            jt.points = new_pts
            self.get_logger().info(
                f'[TOPP-RA] 轨迹重定时: {len(pts)} -> {TOPPRA_POINTS} 点, '
                f'{float(pts[-1].time_from_start.sec) + pts[-1].time_from_start.nanosec * 1e-9:.2f}s'
                f' -> {tr.duration:.2f}s')
        except Exception as exc:
            self.get_logger().warn(f'TOPP-RA 失败，保留原轨迹: {exc}')

    def execute_trajectory(self, trajectory, tag, timeout=180.0):
        self._toppra_retime(trajectory)
        jt = trajectory.joint_trajectory
        # MoveIt 执行前会用 /joint_states 校验轨迹首点（容差 0.01 rad）。
        # 上一段刚结束时机械臂还在收敛，规划用的起始状态会略旧，
        # 直接执行会被判 CONTROL_FAILED(-4)；把首点锚到当前状态。
        if jt.points:
            cur = [self.joint_positions.get(n) for n in jt.joint_names]
            if all(v is not None for v in cur):
                dev = max(abs(float(a) - float(b))
                          for a, b in zip(cur, jt.points[0].positions))
                if dev < 0.2:
                    jt.points[0].positions = [float(v) for v in cur]
                    jt.points[0].time_from_start.sec = 0
                    jt.points[0].time_from_start.nanosec = 0
                    if dev > 0.005:
                        self.get_logger().info(
                            f'[start-anchor] {tag}: 首点对齐当前状态 '
                            f'{dev:.3f} rad')
        self._record_traj(tag, jt.joint_names, jt.points)
        return super().execute_trajectory(trajectory, tag, timeout=timeout)

    def move_pose(self, pose, tag, pos_tol=0.005, rot_tol=0.02,
                  vel_scale=1.0):
        goal = demo.MoveGroup.Goal()
        goal.request.group_name = 'arm'
        goal.request.planner_id = 'RRTConnect'
        goal.request.num_planning_attempts = 3
        goal.request.allowed_planning_time = 3.0
        goal.request.max_velocity_scaling_factor = vel_scale
        goal.request.max_acceleration_scaling_factor = vel_scale
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints = [
            self._pose_constraints(pose, pos_tol, rot_tol)]
        goal.planning_options.plan_only = False
        goal.planning_options.look_around = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 1
        goal.planning_options.planning_scene_diff.is_diff = True

        self.get_logger().info(f'[fast] {tag}')
        res = self._call_action(self.move_client, goal)
        if res is None:
            return self._fail(f'{tag}: MoveGroup 无结果/被拒绝')
        code = res.result.error_code.val
        if code != demo.MOVEIT_SUCCESS:
            return self._fail(f'{tag}: MoveIt 失败 error_code={code}')
        return True

    def _world_objects(self, obj_pose):
        objs = super()._world_objects(obj_pose)
        # 这个任务不用 part4，把它从规划场景里去掉，转移路径会更干净。
        objs = [o for o in objs if o.id != 'part4']
        table = demo.CollisionObject()
        table.header.frame_id = 'base_link'
        table.id = 'place_table'
        table.operation = demo.CollisionObject.ADD
        table.primitives = [self._box((0.40, 0.40, 0.15))]
        table.primitive_poses = [self._pose(*PLACE_POS[:2], 0.075)]
        return objs + [table]

    def _stage(self, tag, t0):
        dt = time.time() - t0
        self.get_logger().info(f'[TIME] {tag}: {dt:.2f} s')
        return dt

    def send_gripper_async(self, target, duration=0.3):
        """发送夹爪目标但不等待结果，让夹爪和机械臂运动重叠。"""
        goal = demo.FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [demo.GRIPPER_JOINT]
        current = self.joint_positions.get(demo.GRIPPER_JOINT, 0.0)
        p0 = demo.JointTrajectoryPoint()
        p0.positions = [float(current)]
        p1 = demo.JointTrajectoryPoint()
        p1.positions = [float(target)]
        p1.time_from_start.sec = int(duration)
        p1.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points = [p0, p1]
        goal.goal_time_tolerance.sec = 2
        self.gripper_client.send_goal_async(goal)

    def move_ik(self, pose, tag, speed=None):
        """用 IK 直接给关节目标，跳过 MoveIt 规划（固定场景快速路径）。"""
        if speed is None:
            speed = float(self.get_parameter('ik_speed').value)
        cur = [self.joint_positions.get(n, 0.0) for n in demo.ARM_JOINTS]
        q = self._solve_plate_ik(pose, cur)
        if q is None:
            # 单种子落到错误分支时，搜索离当前关节最近的合法 IK 分支。
            rng = demo.random.Random(20261212)
            best = None
            for _ in range(300):
                seed = [rng.uniform(lo, hi) for lo, hi in demo.ARM_JOINT_LIMITS]
                cand = self._solve_plate_ik(pose, seed)
                if cand is None:
                    continue
                span = max(abs(a - b) for a, b in zip(cand, cur))
                if best is None or span < best[0]:
                    best = (span, cand)
            if best is not None:
                q = best[1]
        if q is None:
            self.get_logger().warn(f'{tag}: IK 无解，回退 MoveIt')
            return self.move_pose(pose, tag, rot_tol=0.02, vel_scale=1.0)
        span = max(abs(a - b) for a, b in zip(q, cur))
        duration = max(0.45, span / speed + 0.15)
        p0 = demo.JointTrajectoryPoint()
        p0.positions = [float(v) for v in cur]
        p1 = demo.JointTrajectoryPoint()
        p1.positions = [float(v) for v in q]
        p1.time_from_start.sec = int(duration)
        p1.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        self._record_traj(tag, demo.ARM_JOINTS, [p0, p1])
        self.get_logger().info(
            f'[fast-IK] {tag}: duration={duration:.2f}s')
        return self._move_joints_jtc(q, tag, duration=duration)

    def place_flat(self, obj0):
        """把夹着的杯子平放到台面固定位置。"""
        if self.grasp_relative is None:
            return self._fail('没有刚性夹持相对位姿，无法平放')
        d, R_rel = self.grasp_relative

        place = PLACE_POS
        cur = [self.joint_positions.get(n, 0.0) for n in demo.ARM_JOINTS]
        R_place = demo.mat_mul(
            demo.rpy_to_matrix(math.pi, -math.pi / 2.0, 0.0),
            demo.rpy_to_matrix(0.0, 0.0, math.pi))
        R_plate = demo.mat_mul(R_place, demo.mat_t(R_rel))
        p_plate = tuple(
            place[i] - demo.mat_vec(R_plate, d)[i] for i in range(3))
        plate_place = demo.pose_from(p_plate, R_plate)
        plate_pre = demo.pose_from(
            (p_plate[0], p_plate[1], p_plate[2] + PRE_PLACE_DZ), R_plate)
        self.get_logger().info(
            f'平放目标: 杯心=({place[0]:+.3f}, {place[1]:+.3f}, '
            f'{place[2]:.3f})，|d|={demo.norm(d):.3f} m，'
            f'plate=({p_plate[0]:+.3f}, {p_plate[1]:+.3f}, '
            f'{p_plate[2]:+.3f})')

        t = time.time()
        if not self.move_ik(plate_pre, '平放上方'):
            return False
        self.spin_for(0.15)  # 等实际关节状态追上 IK 目标
        p_act, _ = self.plate_frame_now()
        pre_t = plate_pre.position
        self.get_logger().info(
            f'平放上方实际 plate=({p_act[0]:+.3f}, {p_act[1]:+.3f}, '
            f'{p_act[2]:.3f})，目标=({pre_t.x:+.3f}, {pre_t.y:+.3f}, '
            f'{pre_t.z:.3f})')
        self._stage('移动到平放上方', t)

        t = time.time()
        # 倾斜抓取时手指可能卡在杯口里，直接在台面上张爪会卡住。
        # 在平放位上方 3 cm 松爪，让杯子落到位。
        plate_release = copy.deepcopy(plate_place)
        plate_release.position.z += 0.03
        self.send_gripper_async(demo.GRIPPER_OPEN, 0.25)
        # 最后这段笛卡尔下降在低速控制器上容易 -4，改用 IK 关节移动。
        if not self.move_ik(plate_release, '下降到松爪位'):
            return False
        p_act, R_act = self.plate_frame_now()
        cup_pred = tuple(
            p_act[i] + demo.mat_vec(R_act, d)[i] for i in range(3))
        self.get_logger().info(
            f'松爪位实际 plate=({p_act[0]:+.3f}, {p_act[1]:+.3f}, '
            f'{p_act[2]:.3f})，按刚性变换预测杯心='
            f'({cup_pred[0]:+.3f}, {cup_pred[1]:+.3f}, {cup_pred[2]:.3f})，'
            f'目标杯心=({place[0]:+.3f}, {place[1]:+.3f}, {place[2]:.3f})')
        self._stop_kinematic_grasp()
        self.send_gripper(demo.GRIPPER_OPEN, 0.3)
        self.wait_gripper(demo.GRIPPER_OPEN, 0.10, 1.0)
        self.spin_for(0.35)
        self._stage('松爪+落位', t)

        plate_out = copy.deepcopy(plate_release)
        plate_out.position.z += RETREAT_DZ
        t = time.time()
        if not self.move_cartesian([plate_out], '退出', time_scale=0.65):
            return False
        self._stage('退出', t)

        self.spin_for(0.2)
        if self.object_position is None:
            return self._fail('没有目标实时位姿')
        err = math.dist(self.object_position, place)
        R_obj = demo.quat_to_mat(self.object_quat)
        axis = (R_obj[0][2], R_obj[1][2], R_obj[2][2])
        self.get_logger().info(
            f'最终目标=({self.object_position[0]:+.4f}, '
            f'{self.object_position[1]:+.4f}, '
            f'{self.object_position[2]:.4f})，距目标 {err * 1000:.1f} mm，'
            f'杯轴=({axis[0]:+.2f}, {axis[1]:+.2f}, {axis[2]:+.2f})')
        return err < 0.03 and abs(axis[2]) < 0.3

    def _detach_target(self):
        co = demo.CollisionObject()
        co.header.frame_id = 'gripper_plate'
        co.id = 'str3d_object'
        co.operation = demo.CollisionObject.REMOVE
        att = demo.AttachedCollisionObject()
        att.link_name = 'gripper_plate'
        att.object = co
        scene = demo.PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [att]
        req = demo.ApplyPlanningScene.Request()
        req.scene = scene
        fut = self.scene_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        return fut.result() is not None and fut.result().success

    def reset_for_next(self):
        """循环取放：杯子放回销上、机械臂回 home。"""
        self._stop_kinematic_grasp()
        self._detach_target()
        self.send_gripper_async(demo.GRIPPER_OPEN, 0.2)
        self.spin_for(0.05)
        R_obj = demo.rpy_to_matrix(math.pi, 0.0, 0.0)
        self._kinematic_write((0.0, -0.3, 0.2007), R_obj)
        self.spin_for(0.15)
        if not self._move_joints_jtc(
                [0.0, 0.0, -1.70, 0.0, 1.5707963, 0.0],
                '回 home', duration=1.5):
            return False
        self.spin_for(0.15)
        return True

    def run(self):
        t_start = time.time()
        if not self.wait_ready():
            return False
        obj0 = self.object_position
        if obj0 is None:
            return self._fail('没有目标位姿')
        self.get_logger().info(
            f'目标初始: ({obj0[0]:+.4f}, {obj0[1]:+.4f}, {obj0[2]:.4f})')

        if not self._apply_scene(self._world_objects(obj0)):
            return self._fail('添加 planning scene 失败')

        # 抓取姿态按杯轴旋转；不同方位角的可达性不同，
        # 选一个 pre-high/pre/grasp 都有 IK 的方位角。
        R_obj = demo.quat_to_mat(self.object_quat)
        cup_axis = demo.mat_vec(R_obj, (0.0, 0.0, 1.0))
        cur = [self.joint_positions.get(n, 0.0) for n in demo.ARM_JOINTS]
        # 只用当前位姿做种子会漏掉可达分支（高倾斜杯尤其明显），
        # 补几个随机种子；执行时 move_ik 也会搜索最近的合法分支。
        rng = demo.random.Random(20261212)
        ik_seeds = [cur] + [
            [rng.uniform(lo, hi) for lo, hi in demo.ARM_JOINT_LIMITS]
            for _ in range(8)]

        def ik_ok(pose):
            return any(self._solve_plate_ik(pose, s) is not None
                       for s in ik_seeds)

        chosen = None
        cand_base = (-90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90)
        preferred = getattr(self, 'preferred_az', None)
        if preferred is not None and float(preferred) in cand_base:
            cand_list = [int(preferred)] + [
                x for x in cand_base if x != int(preferred)]
        else:
            cand_list = list(cand_base)
        for high_dz in (PRE_GRASP_HIGH_DZ, 0.03):
            if chosen is not None:
                break
            for cand_deg in cand_list:
                az_c = math.radians(cand_deg)
                R_c, a_c = tool_rotation_cup(cup_axis, az_c)
                if a_c is None:
                    continue
                tcp_g = tuple(
                    obj0[i] - a_c[i] * demo.INSERT_DEPTH
                    + (demo.GRASP_Z_OFFSET if i == 2 else 0.0)
                    for i in range(3))
                tcp_p = tuple(
                    tcp_g[i] - a_c[i] * demo.PRE_GRASP_BACKOFF
                    for i in range(3))
                tcp_ph = (tcp_p[0], tcp_p[1], tcp_p[2] + high_dz)
                pl_g = demo.plate_pose_from_tcp(tcp_g, R_c)
                pl_p = demo.plate_pose_from_tcp(tcp_p, R_c)
                pl_ph = demo.plate_pose_from_tcp(tcp_ph, R_c)
                # 还要检查这个抓取姿态下的平放位/平放上方是否可达，
                # 否则抓取成功但放到一半会失败。
                place = getattr(self, 'place_target', PLACE_POS)
                R_place = demo.mat_mul(
                    demo.rpy_to_matrix(math.pi, -math.pi / 2.0, 0.0),
                    demo.rpy_to_matrix(0.0, 0.0, math.pi))
                R_rel = demo.mat_mul(demo.mat_t(R_c), R_obj)
                p_g = (pl_g.position.x, pl_g.position.y, pl_g.position.z)
                d_g = demo.mat_vec(
                    demo.mat_t(R_c),
                    tuple(obj0[i] - p_g[i] for i in range(3)))
                R_pp = demo.mat_mul(R_place, demo.mat_t(R_rel))
                p_pp = tuple(
                    place[i] - demo.mat_vec(R_pp, d_g)[i] for i in range(3))
                pl_place = demo.pose_from(p_pp, R_pp)
                pl_place_pre = demo.pose_from(
                    (p_pp[0], p_pp[1], p_pp[2] + PRE_PLACE_DZ), R_pp)
                # 平放时腕部不能落到放置台面(0.15)以下，否则会被
                # 台面碰撞挡住、杯子在高处松手。
                if (ik_ok(pl_ph) and ik_ok(pl_p) and ik_ok(pl_g)
                        and ik_ok(pl_place) and ik_ok(pl_place_pre)
                        and pl_place.position.z >= 0.20):
                    chosen = (cand_deg, high_dz, R_c, a_c, tcp_g, tcp_p,
                              tcp_ph, pl_g, pl_p, pl_ph)
                    break
        if chosen is None:
            az_deg = -30.0
            az = math.radians(az_deg)
            R, a = tool_rotation_cup(cup_axis, az)
            tcp_grasp = tuple(
                obj0[i] - a[i] * demo.INSERT_DEPTH
                + (demo.GRASP_Z_OFFSET if i == 2 else 0.0)
                for i in range(3))
            tcp_pre = tuple(
                tcp_grasp[i] - a[i] * demo.PRE_GRASP_BACKOFF
                for i in range(3))
            tcp_pre_high = (tcp_pre[0], tcp_pre[1],
                            tcp_pre[2] + PRE_GRASP_HIGH_DZ)
            plate_grasp = demo.plate_pose_from_tcp(tcp_grasp, R)
            plate_pre = demo.plate_pose_from_tcp(tcp_pre, R)
            plate_pre_high = demo.plate_pose_from_tcp(tcp_pre_high, R)
        else:
            (az_deg, high_dz, R, a, tcp_grasp, tcp_pre, tcp_pre_high,
             plate_grasp, plate_pre, plate_pre_high) = chosen
            self.get_logger().info(f'预抓取高度 {high_dz:.2f} m')
        self.get_logger().info(
            f'杯轴=({cup_axis[0]:+.2f}, {cup_axis[1]:+.2f}, '
            f'{cup_axis[2]:+.2f})，方位角={az_deg}°，'
            f'接近方向=({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f})')
        plate_grasp = demo.plate_pose_from_tcp(tcp_grasp, R)
        plate_pre = demo.plate_pose_from_tcp(tcp_pre, R)
        plate_pre_high = demo.plate_pose_from_tcp(tcp_pre_high, R)

        t = time.time()
        self.send_gripper_async(demo.GRIPPER_OPEN, 0.2)
        self.spin_for(0.02)
        self._stage('张开夹爪（异步）', t)

        t = time.time()
        if not self.move_ik(plate_pre_high, '预抓取上方'):
            return False
        self.spin_for(0.15)  # 等 /joint_states 追上，避免笛卡尔起点误差
        self._stage('移动到预抓取上方', t)

        if not self._remove_target():
            return self._fail('移除 planning scene 目标失败')
        t = time.time()
        # 夹爪在笛卡尔抓取过程中同步闭合，不再等机械臂停稳。
        self.send_gripper_async(demo.GRIPPER_CLOSE, 0.35)
        if not self.move_cartesian_chunked(
                [plate_pre, plate_grasp], '抓取路径', time_scale=0.85):
            return False
        self.spin_for(0.10)
        if not self._start_kinematic_grasp():
            return False
        if not self._attach_target():
            return False
        self._stage('笛卡尔抓取+闭爪', t)

        t = time.time()
        plate_lift = copy.deepcopy(plate_grasp)
        plate_lift.position.z += LIFT_DZ
        # 低速控制器下笛卡尔抬升也会 -4，改用 IK 关节移动。
        if not self.move_ik(plate_lift, '竖直抬升'):
            return False
        self._stage('竖直抬升', t)

        if not self.place_flat(obj0):
            return self._fail('平放失败')
        self._stage('平放阶段', t_start)
        self.get_logger().info(
            f'✅ 总节拍 {time.time() - t_start:.2f} s（含启动等待）')
        return True


def main():
    rclpy.init()
    node = FastPlaceDemo()
    try:
        cycles = int(node.get_parameter('cycles').value)
        for i in range(max(1, cycles)):
            if i > 0:
                node.get_logger().info(f'--- 第 {i + 1} 轮 ---')
                t_cycle = time.time()
                if not node.reset_for_next():
                    break
            else:
                t_cycle = None
            ok = node.run()
            if t_cycle is not None:
                node.get_logger().info(
                    f'[TIME] 含复位的整轮：{time.time() - t_cycle:.2f} s')
            node.get_logger().info('完成' if ok else '失败')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
