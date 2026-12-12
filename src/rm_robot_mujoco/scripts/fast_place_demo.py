#!/usr/bin/env python3
"""快速取放：从定位销上取下杯子 → 抬起 → 平放到台面固定位置。

复用 moveit_grasp_demo.py 的 MoveIt/刚性夹持/位姿工具，但：
  - 规划器改用 RRTConnect，速度/加速度缩放 1.0；
  - 去掉大部分固定等待、重复对准和 3 倍慢放；
  - 每个阶段打印耗时，最后打印总节拍。
"""
import copy
import importlib.util
import math
import os
import time

import rclpy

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
PRE_PLACE_DZ = 0.09
LIFT_DZ = 0.13


class FastPlaceDemo(demo.MujocoGraspDemo):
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
        table.primitives = [self._box((0.20, 0.20, 0.15))]
        table.primitive_poses = [self._pose(*PLACE_POS[:2], 0.075)]
        return objs + [table]

    def _stage(self, tag, t0):
        dt = time.time() - t0
        self.get_logger().info(f'[TIME] {tag}: {dt:.2f} s')
        return dt

    def move_ik(self, pose, tag, speed=3.0):
        """用 IK 直接给关节目标，跳过 MoveIt 规划（固定场景快速路径）。"""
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
        self.get_logger().info(
            f'[fast-IK] {tag}: duration={duration:.2f}s')
        return self._move_joints_jtc(q, tag, duration=duration)

    def place_flat(self, obj0):
        """把夹着的杯子平放到台面固定位置。"""
        if self.grasp_relative is None:
            return self._fail('没有刚性夹持相对位姿，无法平放')
        d, R_rel = self.grasp_relative

        # 台面高度由目标初始中心反推：杯底在 z0-0.075。
        place = PLACE_POS
        # 在当前抓取相对位姿下，杯轴 +x、绕自身轴滚 180° 的平放姿态
        # 有合法 IK；不滚 180° 的版本腕部不可达。
        roll = math.pi
        R_place = demo.mat_mul(
            demo.rpy_to_matrix(math.pi, -math.pi / 2.0, 0.0),
            demo.rpy_to_matrix(0.0, 0.0, roll))
        R_plate = demo.mat_mul(R_place, demo.mat_t(R_rel))
        p_plate = tuple(
            place[i] - demo.mat_vec(R_plate, d)[i] for i in range(3))
        plate_place = demo.pose_from(p_plate, R_plate)
        plate_pre = demo.pose_from(
            (p_plate[0], p_plate[1], p_plate[2] + PRE_PLACE_DZ), R_plate)

        cur = [self.joint_positions.get(n, 0.0) for n in demo.ARM_JOINTS]
        ik_pre = self._solve_plate_ik(plate_pre, cur)
        ik_place = self._solve_plate_ik(plate_place, cur)
        self.get_logger().info(
            f'平放目标: 杯心=({place[0]:+.3f}, {place[1]:+.3f}, '
            f'{place[2]:.3f})，IK pre={"ok" if ik_pre else "none"} '
            f'place={"ok" if ik_place else "none"}')

        t = time.time()
        if not self.move_ik(plate_pre, '平放上方'):
            return False
        self.spin_for(0.15)  # 等实际关节状态追上 IK 目标
        self._stage('移动到平放上方', t)

        t = time.time()
        if not self.move_cartesian([plate_place], '下降到平放位',
                                   time_scale=0.7):
            return False
        self._stage('下降到平放位', t)

        # 松开：先解除刚性夹持，再张爪，避免定时器继续锁住目标。
        t = time.time()
        self._stop_kinematic_grasp()
        self.send_gripper(demo.GRIPPER_OPEN, 0.25)
        self.spin_for(0.15)
        self._stage('松爪', t)

        plate_out = copy.deepcopy(plate_place)
        plate_out.position.z += 0.07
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

        # 目标高度较低时 -60° 的预抓取位姿不可达（IK 无解）；
        # -30° 在本场景 pre/grasp 都有合法解。
        az_deg = -30.0
        az = math.radians(az_deg)
        c = (math.cos(az), math.sin(az), 0.0)
        R = demo.tool_rotation(az)
        tcp_grasp = (obj0[0] - c[0] * demo.INSERT_DEPTH,
                     obj0[1] - c[1] * demo.INSERT_DEPTH,
                     obj0[2] + demo.GRASP_Z_OFFSET)
        tcp_pre = (tcp_grasp[0] - c[0] * demo.PRE_GRASP_BACKOFF,
                   tcp_grasp[1] - c[1] * demo.PRE_GRASP_BACKOFF,
                   tcp_grasp[2])
        tcp_pre_high = (tcp_pre[0], tcp_pre[1], tcp_pre[2] + 0.15)
        plate_grasp = demo.plate_pose_from_tcp(tcp_grasp, R)
        plate_pre = demo.plate_pose_from_tcp(tcp_pre, R)
        plate_pre_high = demo.plate_pose_from_tcp(tcp_pre_high, R)

        t = time.time()
        self.send_gripper(demo.GRIPPER_OPEN, 0.25)
        self.wait_gripper(demo.GRIPPER_OPEN, 0.10, 0.6)
        self._stage('张开夹爪', t)

        t = time.time()
        if not self.move_ik(plate_pre_high, '预抓取上方'):
            return False
        self.spin_for(0.15)  # 等 /joint_states 追上，避免笛卡尔起点误差
        self._stage('移动到预抓取上方', t)

        if not self._remove_target():
            return self._fail('移除 planning scene 目标失败')
        t = time.time()
        # 预抓取点 -> 抓取点合成一条笛卡尔路径，避免中间停顿。
        if not self.move_cartesian_chunked(
                [plate_pre, plate_grasp], '抓取路径', time_scale=0.85):
            return False
        self._stage('笛卡尔抓取', t)

        t = time.time()
        self.send_gripper(demo.GRIPPER_CLOSE, 0.35)
        self.spin_for(0.2)
        if not self._start_kinematic_grasp():
            return False
        if not self._attach_target():
            return False
        self._stage('闭合夹爪+刚性夹持', t)

        t = time.time()
        plate_lift = copy.deepcopy(plate_grasp)
        plate_lift.position.z += LIFT_DZ
        if not self.move_cartesian([plate_lift], '竖直抬升',
                                   time_scale=0.65):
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
        ok = node.run()
        node.get_logger().info('完成' if ok else '失败')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
