#!/usr/bin/python3
"""固定位姿水平侧夹演示。

用法：
  ros2 launch rm_robot_bringup grasp_demo.launch.py

物体放在机械臂右侧的台子上（世界坐标 (0, -0.45, 0.225)，台面高 0.15 m），
每次执行完全相同的动作：
  1. 张开夹爪
  2. 手臂到预抓取位（沿工具 z 轴后退 pre_grasp_backoff）
  3. 水平插入到抓取位（工具 z 轴保持水平，闭合轴水平）
  4. 分步闭合，检测到关节被挡住即视为夹住
  5. 夹住后直接竖直往上走一条笛卡尔直线（lift_height + post_lift_height
     下令 23 cm；软伺服会少走约 6 cm，实际抬升约 17 cm，口部脱出销尖）
  6. 姿态不变，平滑平移到别处（按 move_away 世界偏移走笛卡尔直线；方向
     选关节行程最小的 -x/-y，避开腕部奇异位形，末端不会中途下坠）
  7. 对比抓取前后物体位姿，打印结果

注意：
  * Gazebo 里 URDF 的 mimic 会丢失，gripper_joint1/2 是独立关节，
    所以每条夹爪轨迹都同时给两个关节、角度相反。
  * 抓取位姿用 KDL 在运行时解算，种子取标称解，保证每次同一分支。
  * 工具坐标系里闭合轴是 (0.506, 0.863, 0)，姿态解算时把它对齐到
    水平方向，保证是真正的“侧夹”而不是歪着夹。
"""

import math
import random
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from trajectory_msgs.msg import JointTrajectoryPoint

import PyKDL as kdl

# 运动学参数和 KDL 链放在 arm_kinematics.py 里，和手动控制面板
# （arm_gui.py）共用同一份，改 URDF 时不用两个文件对着改。
from arm_kinematics import (
    ARM_JOINTS, ARM_JOINT_NAMES, CLOSE_TOOL, GRIPPER_JOINT_NAMES,
    JOINT_SUM_LIMITS, NOMINAL_SEED, axis_angle_mat, build_chain,
    joints_within_limits, mat_axis_angle, mat_mul, mat_t, mat_vec,
    quat_to_mat, tool_rotation, tool_rotation_align)

# 固件联合限位是硬约束，IK 仍按严格值判断；解不出来就多撒种子找分支，
# 不通过放宽限位来“凑”一个解。
IK_SUM_TOLERANCE = 1e-6



class GraspDemo(Node):
    def __init__(self, name='grasp_demo'):
        super().__init__(name)

        self.declare_parameter('object_x', 0.0)
        # 新臂比旧臂长，目标从 y=-0.30 外移到 -0.45，避免肘部 joint3
        # 贴到 -3.1 限位。正常情况下以 Gazebo 实时位姿为准，这里只是兜底。
        self.declare_parameter('object_y', -0.45)
        # 抓取高度：物体腰部（外半径 32.5 mm 的直筒段）占世界 z 0.184~0.258。
        # TCP 取 0.225 时手指覆盖 0.212~0.238，整段仍落在直筒腰上，
        # 手指顶面离宽肩下沿（0.262）有 24 mm。实测夹住后物体会在爪里
        # 下滑约 7 mm，抬升中又被带歪几度，宽肩边沿正好落到手指顶面被顶住，
        # 越抬越楔死（抬升停在 0.297 就不动了）。往下放 10 mm 留出余量。
        self.declare_parameter('object_z', 0.225)
        self.declare_parameter('approach_azimuth_deg', -60.0)
        # 物体中段实际只有约 6 cm 宽（收腰），而 V 爪在离爪根 4~6 cm 处的
        # 开口是 11~13 cm，合拢到 -0.30 时仍有 7.5~8.7 cm —— 从两侧根本
        # 碰不到物体。必须把物体送到 V 口较窄的区段（离爪根 3~6 cm），
        # 让指尖越过物体中心，手指才能真正包住物体。
        # insert_depth 是 TCP 相对物体中心的沿轴距离（负值 = TCP 越过中心）。
        # 但插得太深（-0.04）时夹爪腕部的平板前沿离物体上方的宽肩只有
        # 4~5 mm：插入末段平板会蹭到宽肩，把物体推歪 16°、偏离定位销
        # 2 cm，抬升时口沿就卡在销顶。改成 -0.03 后平板离宽肩约 15 mm。
        self.declare_parameter('insert_depth', -0.03)      # TCP 到物体中心的沿轴距离
        self.declare_parameter('pre_grasp_backoff', 0.06)  # 预抓取后退距离
        # 从零位/待机位直接插值到预抓取位时，新机械臂的手臂会从物体/台面上方
        # 扫过去，实测 joint3/joint4 被挡在离目标 0.13/0.44 rad 的位置。
        # 先竖直抬到预抓取点上方这个高度，再竖直下降，避开这条扫掠路径。
        self.declare_parameter('pre_grasp_clearance', 0.22)
        # ---- 抓取校验（防止“夹空/夹偏”继续往下跑）----
        # 物体位姿超过这个秒数没更新就不用（位姿桥接断了要比用旧数据好）
        self.declare_parameter('object_pose_max_age', 1.0)
        # 物体倾斜超过这个角度就告警（夹爪是竖直侧夹，歪太多夹不正）
        self.declare_parameter('object_tilt_tolerance_deg', 15.0)
        # 抓取位 TCP 到位容差：超过就补发关节目标，两次仍不到就中止
        self.declare_parameter('grasp_tcp_tolerance', 0.008)
        # 物体中心偏离工具轴线（垂直于接近方向）的容差：超了夹爪包不住
        self.declare_parameter('grasp_align_tolerance', 0.006)
        # 插销长 106 mm（销顶世界 z=0.256），物体口部在 0.150，竖直抬升至少
        # 要 0.106 m 杯口才完全离开销子。这里总共抬 0.15 m，留 4 cm 余量再横移。
        # 之前写的 0.23 m 是在给"软伺服下蹲"打折，真正原因是 joint3（肘）的
        # 力矩上限只有 10 N·m：拎着 0.4 kg 物体，肘关节静力矩从 8.6 N·m 一路
        # 涨到 10.3 N·m，一到限值就再也抬不上去（实测每次停在 0.11 m 左右，
        # 正好是销尖刚从杯口出来的高度，所以横移时杯口是擦着销顶过去的）。
        # 现在 arm.urdf.xacro 里 effort 按实机电机下限填 12.5 N·m，
        # 走多少到多少，不需要再加补偿量。
        self.declare_parameter('lift_height', 0.13)        # 夹住后竖直抬升
        self.declare_parameter('post_lift_height', 0.02)   # 追加一小段，总行程 0.15
        self.declare_parameter('post_lift_duration', 1.0)
        # 横移方向选关节行程最小的 (-x, -y)：这条直线上 joint4/joint6 几乎
        # 不需要转（合计 0.02/0.11 rad）。原来的 +x 0.20 m 恰好贴着腕部
        # 奇异位形（joint5≈0）走，IK 要求手腕滚约 100°（joint4 +1.8 rad、
        # joint6 −1.7 rad），软伺服跟不上，横移中末端会瞬间下沉约 10 cm。
        self.declare_parameter('move_away_dx', -0.10)
        self.declare_parameter('move_away_dy', -0.10)
        self.declare_parameter('move_away_dz', 0.0)
        self.declare_parameter('move_away_duration', 6.0)
        # TCP 到 gripper_plate 坐标系原点的距离。
        # gripper_base_link 安装在 plate 顶面（mount z≈0.0944 m），
        # 所以 0.105 + 0.0944。
        self.declare_parameter('tcp_offset', 0.1994)
        self.declare_parameter('open_angle', -0.90)
        # 物体中段只有 6 cm 宽，要夹到它必须把爪合过 -0.30（关节上限 0.110）
        self.declare_parameter('close_min_angle', 0.05)
        # 闭合分两段：先快速合到 -0.30（实测接触在 -0.11 附近，留 0.19 rad
        # ≈ 1~2 cm 余量，不会撞到物体），再用小步长慢慢逼近、检测接触。
        # 之前从 -0.90 起每步 0.04 rad、每步 0.8 s 轨迹 + 0.5 s 等待，
        # 光夹爪闭合就要 25 s 以上，太慢。
        self.declare_parameter('close_fast_angle', -0.30)   # 快速闭合到的预备角
        self.declare_parameter('close_fast_duration', 0.8)
        self.declare_parameter('close_step', 0.03)          # 逼近接触的步长
        self.declare_parameter('close_step_duration', 0.25) # 每步轨迹时长
        self.declare_parameter('close_settle', 0.15)        # 每步后等待（伺服时间常数约 0.1 s）
        self.declare_parameter('move_duration', 6.0)
        self.declare_parameter('insert_duration', 4.0)
        self.declare_parameter('lift_duration', 6.0)
        self.declare_parameter('settle_time', 0.6)
        self.declare_parameter('stall_threshold', 0.02)
        self.declare_parameter('squeeze_extra', 0.08)      # 接触后再多闭合的量（增大夹持力）
        self.declare_parameter('squeeze_duration', 0.8)
        # 抬升时横向是否跟随物体：试过跟随（True），销子的推力变成整体平移，
        # 杯子被推着横移 40 mm 后卡在销子侧面，反而更糟，默认关。
        self.declare_parameter('lift_follow_object', False)
        self.declare_parameter('lift_follow_limit', 0.02)
        # 姿态闭环修正默认关：按约定“夹住后认为目标不会松动”，不再在抬升
        # 过程中转手腕（实测这个修正会让杯子歪角一路涨，反而引入变量）。
        self.declare_parameter('lift_align_object', False)
        self.declare_parameter('lift_align_gain', 0.8)
        self.declare_parameter('debug_track_csv', True)   # 记录物体位姿到 /tmp/obj_pose.csv
        # 诊断用：不闭合夹爪，空手做同样的插入/抬升，用来区分“手臂自身
        # 带不动”和“物体在销上卡住”。
        self.declare_parameter('debug_skip_grip', False)
        # 轨迹速度倍率：1.0 = 下面各 *_duration 调好的原始速度；
        # 0.5 = 一半速度，2.0 = 两倍速度。实现方式是所有轨迹时长除以这个
        # 倍率（JointTrajectoryController 没有“速度”参数，它严格按轨迹里的
        # time_from_start 执行）。运行时可以随时改，下一条轨迹生效：
        #   ros2 param set /arm_task speed_scale 0.5
        # 仿真里默认直接用 3 倍速；上限 5 倍，再高容易丢跟踪/夹持失效。
        self.declare_parameter('speed_scale', 3.0)
        # 插入摆臂分支搜索次数。规划时间不压缩，找不到解就多试。
        self.declare_parameter('insert_ik_attempts', 300)
        # 高速抬升时物体物理响应会滞后于手臂，check_grasped 等物体位姿
        # 跟上来的最长时间（秒）。
        self.declare_parameter('object_settle_timeout', 4.0)

        # ---- 插入（把夹住的目标套到 part4 立柱上）用的参数，见 insert()
        self.declare_parameter('insert_x', 0.0)          # 立柱轴线（世界坐标）
        self.declare_parameter('insert_y', 0.30)
        self.declare_parameter('insert_swing_z', 0.62)    # 横摆时 TCP 的高度
        self.declare_parameter('insert_above_z', 0.60)    # 立柱正上方开始下降的高度
        self.declare_parameter('insert_final_z', 0.4450)  # 套到底时的 TCP 高度
        self.declare_parameter('insert_azimuth_deg', 90.0)
        self.declare_parameter('insert_swing_duration', 8.0)
        self.declare_parameter('insert_down_duration', 5.0)
        self.declare_parameter('insert_retreat', 0.08)
        # 工装可能被挪动/旋转，插入点优先取 fixture_pose.py 实时发布的
        # /fixture_pin_top（相对 base_link 的立柱顶面中心 + 轴线姿态）。
        # 所有 dz 都是沿立柱轴线量的（倾斜时也成立），不是世界 z：
        #   横摆高度 = 柱顶 + (pin_final_dz + pin_approach_dz) · a_z
        #            （立柱竖直时就是原来的 pin_swing_dz = 0.1635）
        #   摆臂点   = 套到底点 + pin_approach_dz（沿轴线退出去，"圆柱正前方"）
        #   套到底   = 物体中心相对柱顶的轴向位置（-0.0115 → 口部离底板约 3 mm）
        # 拿不到实时位姿时退回写死的 insert_x/y + insert_final_z。
        self.declare_parameter('use_fixture_pose', True)
        # 保留参数兼容旧配置；横摆高度已改为按轴线计算，见 insert()
        self.declare_parameter('pin_swing_dz', 0.1635)
        self.declare_parameter('pin_final_dz', -0.0115)  # 套到底：物体中心 - 柱顶（轴向）
        self.declare_parameter('pin_approach_dz', 0.175)  # 摆臂点 - 套到底点（轴向）
        # 下降前的对准门限：物体中心到立柱轴线的横向距离、口部方向与
        # -轴线的夹角。对不准就补发关节目标重试，重试后仍超限就中止。
        self.declare_parameter('insert_align_tolerance', 0.005)
        self.declare_parameter('insert_align_angle_deg', 5.0)
        self.declare_parameter('insert_align_iterations', 3)
        # 套到底的验证：横向偏差和轴向深度
        self.declare_parameter('insert_seat_lateral_tol', 0.006)
        self.declare_parameter('insert_seat_depth_tol', 0.012)

        self.obj_x = self.get_parameter('object_x').value
        self.obj_y = self.get_parameter('object_y').value
        self.obj_z = self.get_parameter('object_z').value
        self.azimuth = math.radians(self.get_parameter('approach_azimuth_deg').value)
        self.insert_depth = self.get_parameter('insert_depth').value
        self.backoff = self.get_parameter('pre_grasp_backoff').value
        self.pre_grasp_clearance = self.get_parameter('pre_grasp_clearance').value
        self.lift_height = self.get_parameter('lift_height').value
        self.tcp_offset = self.get_parameter('tcp_offset').value
        self.open_angle = self.get_parameter('open_angle').value
        self.close_min = self.get_parameter('close_min_angle').value
        self.close_fast = self.get_parameter('close_fast_angle').value
        self.close_fast_duration = self.get_parameter('close_fast_duration').value
        self.close_step = self.get_parameter('close_step').value
        self.close_step_duration = self.get_parameter('close_step_duration').value
        self.close_settle = self.get_parameter('close_settle').value
        self.move_duration = self.get_parameter('move_duration').value
        self.insert_duration = self.get_parameter('insert_duration').value
        self.lift_duration = self.get_parameter('lift_duration').value
        self.settle_time = self.get_parameter('settle_time').value
        self.stall_threshold = self.get_parameter('stall_threshold').value
        self.squeeze_extra = self.get_parameter('squeeze_extra').value
        self.squeeze_duration = self.get_parameter('squeeze_duration').value
        self.follow_object = self.get_parameter('lift_follow_object').value
        self.follow_limit = self.get_parameter('lift_follow_limit').value
        self.align_object = self.get_parameter('lift_align_object').value
        self.align_gain = self.get_parameter('lift_align_gain').value
        self.post_lift_height = self.get_parameter('post_lift_height').value
        self.post_lift_duration = self.get_parameter('post_lift_duration').value
        self.move_away = (self.get_parameter('move_away_dx').value,
                          self.get_parameter('move_away_dy').value,
                          self.get_parameter('move_away_dz').value)
        self.move_away_duration = self.get_parameter('move_away_duration').value

        # 最近一次失败的具体原因，arm_task 会把它放进 /task_status，
        # 图形面板和命令行都能直接看到，而不是只有一句“失败”。
        self.last_failure = None
        self.joint_positions = {}
        self.object_pose = None
        self.object_quat = None
        self.object_pose_time = None      # 收到位姿的墙钟时刻（判新鲜度用）

        self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 10)
        # Gazebo 模型位姿（通过 ros_gz_bridge 桥接为 tf2_msgs/TFMessage）
        self.create_subscription(
            TFMessage, '/world/rm_robot_world/pose/info', self._pose_cb, 10)
        # part4 工装相对机械臂的实时位姿，由 fixture_pose.py 定时发布
        self.fixture_pin = None      # ((x, y, z), (qx, qy, qz, qw))
        self.create_subscription(
            PoseStamped, '/fixture_pin_top', self._fixture_pin_cb, 10)

        self.arm_client = ActionClient(
            self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.gripper_client = ActionClient(
            self, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory')
        self.list_client = self.create_client(
            ListControllers, '/controller_manager/list_controllers')

        self.skip_grip = self.get_parameter('debug_skip_grip').value
        self._track_fh = None
        if self.get_parameter_or('debug_track_csv', None) is not None:
            self._track_fh = open('/tmp/obj_pose.csv', 'w')
            self._track_fh.write(
                't,x,y,z,qx,qy,qz,qw,tcp_x,tcp_y,tcp_z,'
                'r00,r01,r02,r10,r11,r12,r20,r21,r22\n')
            # 同时记录机械臂关键连杆位姿，用来定位“是谁碰到了物体”
            self._tf_fh = open('/tmp/tf_log.csv', 'w')
            self._tf_fh.write('t,link,x,y,z,qx,qy,qz,qw\n')
            self.create_subscription(TFMessage, '/tf', self._tf_cb, 50)
        else:
            self._tf_fh = None
        self.chain = build_chain(self.tcp_offset)
        self.fk = kdl.ChainFkSolverPos_recursive(self.chain)
        self.ik = kdl.ChainIkSolverPos_LMA(self.chain, 1e-7, 1000, 1e-10)

    # ------------------------------------------------------------------ 回调
    def _joint_state_cb(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.joint_positions[name] = pos

    def _fixture_pin_cb(self, msg):
        p = msg.pose.position
        q = msg.pose.orientation
        self.fixture_pin = ((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))

    def _pose_cb(self, msg):
        for tr in msg.transforms:
            cid = tr.child_frame_id.lstrip('/')
            if 'str3d_object' in cid:
                p = tr.transform.translation
                q = tr.transform.rotation
                self.object_pose = (p.x, p.y, p.z)
                self.object_quat = (q.x, q.y, q.z, q.w)
                self.object_pose_time = time.monotonic()
                if self._track_fh is not None:
                    if self.fk is not None:
                        tcp, R = self.tcp_frame_now()
                    else:
                        tcp, R = (0.0, 0.0, 0.0), [[0.0] * 3] * 3
                    self._track_fh.write(
                        f'{self.get_clock().now().nanoseconds*1e-9:.3f},'
                        f'{p.x:.5f},{p.y:.5f},{p.z:.5f},'
                        f'{q.x:.5f},{q.y:.5f},{q.z:.5f},{q.w:.5f},'
                        f'{tcp[0]:.5f},{tcp[1]:.5f},{tcp[2]:.5f},'
                        + ','.join(f'{R[i][j]:.5f}' for i in range(3) for j in range(3))
                        + '\n')

    def _tf_cb(self, msg):
        if self._tf_fh is None:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        for tr in msg.transforms:
            name = tr.child_frame_id.lstrip('/')
            if name not in ('gripper_plate', 'gripper_base_link',
                            'gripper_link1', 'gripper_link2', 'link5', 'link6'):
                continue
            p = tr.transform.translation
            q = tr.transform.rotation
            self._tf_fh.write(
                f'{t:.3f},{name},{p.x:.5f},{p.y:.5f},{p.z:.5f},'
                f'{q.x:.5f},{q.y:.5f},{q.z:.5f},{q.w:.5f}\n')

    # ------------------------------------------------------------------ 工具
    def _fail(self, reason):
        """记录失败原因并返回 False，供 insert() 的各条退出路径共用。"""
        self.last_failure = reason
        self.get_logger().error(f'失败原因：{reason}')
        return False

    def wait_for_ready(self, timeout=120.0):
        start = time.time()
        while time.time() - start < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            have_state = all(n in self.joint_positions for n in ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES)
            if (have_state and self.arm_client.server_is_ready()
                    and self.gripper_client.server_is_ready()
                    and self.controllers_active()):
                return True
        self.get_logger().error('等待控制器 / joint_states 超时')
        return False

    def controllers_active(self):
        if not self.list_client.service_is_ready():
            return False
        fut = self.list_client.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(self, fut, timeout_sec=2.0)
        res = fut.result()
        if res is None:
            return False
        active = {c.name for c in res.controller if c.state == 'active'}
        return {'arm_controller', 'gripper_controller'} <= active

    def spin_for(self, seconds):
        """在等待时继续处理回调（关节状态、物体位姿）。"""
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def solve_ik(self, position, rotation, seed, quiet=False):
        pos = kdl.Vector(*position)
        frame = kdl.Frame(
            kdl.Rotation(*[rotation[i][j] for i in range(3) for j in range(3)]), pos)
        q_init = kdl.JntArray(6)
        for i in range(6):
            q_init[i] = seed[i]
        q_out = kdl.JntArray(6)
        self.ik.CartToJnt(q_init, frame, q_out)
        q = [q_out[i] for i in range(6)]
        got = kdl.Frame()
        self.fk.JntToCart(q_out, got)
        err_p = math.sqrt(sum((got.p[i] - pos[i]) ** 2 for i in range(3)))
        rot_err = (got.M.Inverse() * frame.M)
        ang = math.acos(max(-1.0, min(1.0, (rot_err[0, 0] + rot_err[1, 1] + rot_err[2, 2] - 1) / 2)))
        for i, (name, _, _, _, (lo, hi)) in enumerate(ARM_JOINTS):
            if q[i] < lo - 1e-6 or q[i] > hi + 1e-6:
                if not quiet:
                    self.get_logger().error(
                        f'IK 结果超出 {name} 限位: {q[i]:.3f} not in [{lo}, {hi}]')
                return None
        # 固件联合限位（主要防 link3 射线向上）
        for (a, b), (lo, hi) in JOINT_SUM_LIMITS.items():
            s = q[a] + q[b]
            if s < lo - IK_SUM_TOLERANCE or s > hi + IK_SUM_TOLERANCE:
                if not quiet:
                    self.get_logger().error(
                        f'IK 结果超出联合限位: {ARM_JOINT_NAMES[a]} + '
                        f'{ARM_JOINT_NAMES[b]} = {s:.3f} not in [{lo}, {hi}]')
                return None
        if err_p > 1e-3 or ang > 1e-2:
            if not quiet:
                self.get_logger().error(f'IK 不收敛: pos_err={err_p:.4f} rot_err={ang:.4f}')
            return None
        return q

    def solve_ik_search(self, position, rotation, prefer, tries=300):
        """先按 prefer 分支解；解不出来（超限/不收敛）再随机撒种子找合法分支。

        整臂从 -y 一侧摆到 +y 一侧时，IK 从"当前位形"出发会收敛到一个
        关节 6 超限的分支（手腕要滚 3.6 rad），必须换分支才走得通。
        这里返回离 prefer 最近的那条合法解，动作幅度最小。
        """
        q = self.solve_ik(position, rotation, prefer, quiet=True)
        if q is not None:
            return q
        rng = random.Random(20261116)
        best = None
        for _ in range(tries):
            seed = [rng.uniform(lo, hi) for _, _, _, _, (lo, hi) in ARM_JOINTS]
            q = self.solve_ik(position, rotation, seed, quiet=True)
            if q is None:
                continue
            span = max(abs(a - b) for a, b in zip(q, prefer))
            if best is None or span < best[0]:
                best = (span, q)
        return None if best is None else best[1]

    def tcp_now(self):
        """用当前实测关节角做正解，返回 TCP 位置（核对臂到底走到哪了）。"""
        q = kdl.JntArray(6)
        for i, name in enumerate(ARM_JOINT_NAMES):
            q[i] = self.joint_positions.get(name, 0.0)
        frame = kdl.Frame()
        self.fk.JntToCart(q, frame)
        return (frame.p.x(), frame.p.y(), frame.p.z())

    def tcp_frame_now(self):
        """实测关节角下的 TCP 完整位姿 (位置, 3x3 旋转矩阵行优先)。"""
        q = kdl.JntArray(6)
        for i, name in enumerate(ARM_JOINT_NAMES):
            q[i] = self.joint_positions.get(name, 0.0)
        frame = kdl.Frame()
        self.fk.JntToCart(q, frame)
        m = [[frame.M[i, j] for j in range(3)] for i in range(3)]
        return (frame.p.x(), frame.p.y(), frame.p.z()), m

    def speed_scale(self):
        """当前轨迹速度倍率（限制在 0.1~3 之间，防止误设成 0 或过大）。"""
        try:
            s = float(self.get_parameter('speed_scale').value)
        except Exception:
            return 1.0
        return max(0.1, min(5.0, s))

    def duration(self, base):
        """把调好的基础时长按速度倍率换算成实际下发的时长。"""
        return base / self.speed_scale()

    def send_arm_goal(self, target, duration, quiet=False):
        duration = self.duration(duration)
        current = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        points = [
            (0.0, current),
            (0.25 * duration, [c + 0.1 * (t - c) for c, t in zip(current, target)]),
            (0.75 * duration, [c + 0.9 * (t - c) for c, t in zip(current, target)]),
            (duration, target),
        ]
        return self._send_trajectory(
            self.arm_client, ARM_JOINT_NAMES, points, 'arm', quiet=quiet)

    def plan_cartesian_line(self, p_start, p_end, rot, seed, step=0.004):
        """沿直线 p_start→p_end 采样 TCP 路点并逐个求 IK（位姿全程不变）。

        关节空间直接插值到抬升目标时，TCP 走的是弧线、手腕还会转：
        物体被带着摆，细口就会在销上咬死。采样成 4 mm 一串路点后，
        控制器在每个路点间做关节插值，实际 TCP 轨迹就是直线。
        """
        n = max(8, int(round(math.dist(p_start, p_end) / step)))
        qs = []
        q_seed = list(seed)
        for k in range(1, n + 1):
            s = k / n
            p = tuple(p_start[i] + s * (p_end[i] - p_start[i]) for i in range(3))
            q = self.solve_ik(p, rot, q_seed)
            if q is None:
                return None
            qs.append(q)
            q_seed = q
        return qs

    def send_cartesian_line(self, p_start, p_end, rot, duration, seed, tag):
        duration = self.duration(duration)
        qs = self.plan_cartesian_line(p_start, p_end, rot, seed)
        if qs is None:
            self.get_logger().error(f'{tag}: 直线路点 IK 失败')
            return False
        current = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        points = [(0.0, current)]
        for k, q in enumerate(qs):
            u = (k + 1) / len(qs)
            t = duration * (3.0 * u * u - 2.0 * u * u * u)   # smoothstep：两端加减速
            points.append((t, q))
        return self._send_trajectory(self.arm_client, ARM_JOINT_NAMES, points, tag)

    def lift_closed_loop(self, rot, lift, duration, seed, rate=10.0,
                         ki=0.6, clip=0.03):
        """闭环抬升：竖直方向按实测 TCP 追踪，横向上跟随物体（可关）。

        竖直方向：gz_ros2_control 的位置指令接口是速度伺服，带载时手腕会
        软下去，实测 TCP 在 120 mm 行程里会横向漂 5~11 mm，所以每 0.1 s
        用正解测一次真实 TCP，把误差积分补偿到目标点上。

        水平方向默认不锁死，而是“跟着物体走”：物体和销子紧配（单边
        0.8 mm），抬升中销子会顶杯口；如果手臂把腰部按在固定点上，这个
        推力就变成了绕手指接触线的力矩，杯子会纯滚动地歪掉（实测 11°，
        而同期手腕只歪 3°，也就是说歪主要发生在爪子里）。让手臂随物体
        平移，销子的推力就只让杯子整体平移，不再产生歪的力矩。
        物体位姿取自 /world/.../pose/info（50 Hz），横向跟随限幅
        lift_follow_limit，避免异常时跟着跑飞。

        竖直基准取“抬升起点实测 TCP”，而不是标称抓取点：抓取时手臂
        本身就有几毫米静差，若按标称点硬拉回来，等于在物体还套在销上时
        横向推它一下，反而容易咬死。
        """
        p0 = self.tcp_now()
        x0, y0, z0 = p0
        steps = max(1, int(round(duration * rate)))
        corr = [0.0, 0.0, 0.0]
        q = list(seed)
        obj0 = self.object_pose
        follow = self.follow_object and obj0 is not None
        lat = (x0 - obj0[0], y0 - obj0[1]) if follow else None
        align = self.align_object and self.object_quat is not None
        R_obj0 = quat_to_mat(self.object_quat) if align else None
        self.get_logger().info(
            f'    闭环抬升起点 TCP=({x0:.4f}, {y0:.4f}, {z0:.4f})，'
            f'{steps} 步、{rate:.0f} Hz，横向'
            + (f'跟随物体（限幅 {self.follow_limit * 1000:.0f} mm）'
               if follow else '锁定起点')
            + ('，按物体姿态闭环修正夹爪朝向' if align else ''))
        for k in range(1, steps + 1):
            z_des = z0 + lift * k / steps
            p = self.tcp_now()
            obj = self.object_pose
            if follow and obj is not None:
                # 横向跟随：目标 = 物体当前位置 + 抓取时保持的相对偏移
                x_des = obj[0] + lat[0]
                y_des = obj[1] + lat[1]
                x_des = max(x0 - self.follow_limit, min(x0 + self.follow_limit, x_des))
                y_des = max(y0 - self.follow_limit, min(y0 + self.follow_limit, y_des))
                corr[0] = x_des - x0
                corr[1] = y_des - y0
                corr[2] = max(-clip, min(clip, corr[2] + ki * (z_des - p[2])))
            else:
                err = (x0 - p[0], y0 - p[1], z_des - p[2])
                for i in range(3):
                    corr[i] = max(-clip, min(clip, corr[i] + ki * err[i]))
            target = (x0 + corr[0], y0 + corr[1], z_des + corr[2])
            rot_cmd = rot
            cup_tilt = 0.0
            if align and self.object_quat is not None:
                # R_rel：物体相对抓取起始姿态的旋转。要让物体回到起始姿态，
                # 夹爪要反向滚 R_rel^T（物体在爪子里 1:1 跟随夹爪转动）。
                R_rel = mat_mul(quat_to_mat(self.object_quat), mat_t(R_obj0))
                axis, ang = mat_axis_angle(R_rel)
                cup_tilt = math.degrees(ang)
                # 反向滚：轴不变、角度取负再乘增益
                R_fix = axis_angle_mat(axis, -ang * self.align_gain)
                rot_cmd = mat_mul(R_fix, rot)
            q_new = self.solve_ik(target, rot_cmd, q)
            if q_new is None:
                self.get_logger().warn(f'    闭环抬升第 {k}/{steps} 步 IK 失败')
                return False
            q = q_new
            self.send_arm_goal(q, 1.0 / rate, quiet=True)
            self.spin_for(0.02)
            if k % 10 == 0 or k == steps:
                p = self.tcp_now()
                obj = self.object_pose
                objxy = (f'物体=({obj[0]:+.4f}, {obj[1]:+.4f}) '
                         if obj is not None else '')
                self.get_logger().info(
                    f'    第 {k:2d}/{steps} 步：TCP=({p[0]:+.4f}, {p[1]:+.4f}, '
                    f'{p[2]:.4f})，{objxy}横向偏差 '
                    f'{math.hypot(p[0] - x0, p[1] - y0) * 1000:.1f} mm，'
                    f'物体歪 {cup_tilt:.2f}°')
        return True

    def send_gripper_goal(self, joint1_angle, duration):
        duration = self.duration(duration)
        current = [self.joint_positions[n] for n in GRIPPER_JOINT_NAMES]
        target = [joint1_angle, -joint1_angle]
        points = [(0.0, current), (duration, target)]
        return self._send_trajectory(self.gripper_client, GRIPPER_JOINT_NAMES, points, 'gripper')

    def _send_trajectory(self, client, names, points, tag, quiet=False):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(names)
        for t, positions in points:
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in positions]
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            goal.trajectory.points.append(pt)
        goal.goal_time_tolerance.sec = 2

        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        handle = fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().warn(f'{tag}: 轨迹目标被拒绝')
            return False
        result_fut = handle.get_result_async()
        # 夹住物体时仿真会变慢（网格接触 + GUI 渲染），轨迹时长按仿真时间
        # 算、这里按墙钟等，必须留足倍率。实测无 GUI 时约 0.4~0.5 倍实时。
        rclpy.spin_until_future_complete(
            self, result_fut, timeout_sec=10.0 * float(points[-1][0]) + 10.0)
        if result_fut.result() is None:
            self.get_logger().warn(f'{tag}: 轨迹执行超时')
            return False
        code = result_fut.result().result.error_code
        if code != 0 and not quiet:
            # 夹爪夹紧时到不了目标位置是预期行为，由调用者判断
            self.get_logger().info(f'{tag}: 轨迹返回 error_code={code}（夹爪夹紧时属正常）')
        return code == 0

    def wait_settle(self, seconds=None):
        self.spin_for(seconds if seconds is not None else self.settle_time)

    def wait_tcp(self, target, tol=0.002, timeout=8.0):
        """闭环等待 TCP 真正到达 target（用实测关节角正解，不信轨迹结束时间）。

        gz 的位置指令接口最终是速度伺服，轨迹时间结束时手臂往往还差一截，
        固定等待多少秒都不可靠（实测两次差 29 mm 和 52 mm）。这里直接看
        TCP 误差，收敛不了再由调用者补发一条关节目标。
        """
        # 轨迹时长按 speed_scale 缩放，等待时间跟着一起缩放，否则低速时
        # 会误报“没到位”。
        end = time.time() + timeout / self.speed_scale()
        while time.time() < end:
            if math.dist(self.tcp_now(), target) < tol:
                return True
            self.spin_for(0.05)
        p = self.tcp_now()
        self.get_logger().warn(
            f'    TCP 未到位：目标 ({target[0]:.4f}, {target[1]:.4f}, {target[2]:.4f})，'
            f'实测 ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})，差 {math.dist(p, target) * 1000:.1f} mm')
        return False

    def wait_gripper(self, joint1_angle, tol=0.05, timeout=4.0):
        """等夹爪两指真正到达目标角度（用关节反馈，不信轨迹时间）。

        insert() 插到底后要"张开就退"，如果手指实际还没张开就后撤，
        手指和目标之间的摩擦会把目标从立柱上带下来。
        """
        target2 = -joint1_angle
        end = time.time() + timeout / self.speed_scale()
        while time.time() < end:
            a = self.joint_positions.get('gripper_joint1')
            b = self.joint_positions.get('gripper_joint2')
            if a is not None and b is not None \
                    and abs(a - joint1_angle) < tol and abs(b - target2) < tol:
                return True
            self.spin_for(0.03)
        a = self.joint_positions.get('gripper_joint1')
        b = self.joint_positions.get('gripper_joint2')
        self.get_logger().warn(
            f'    夹爪未完全张开（joint1={a}, joint2={b}，目标 '
            f'{joint1_angle:.2f}/{target2:.2f}），后撤时可能蹭到目标')
        return False

    def live_object_pose(self):
        """物体的实时世界位姿（Gazebo 真值，不是视觉估计）。

        位姿桥接断了或者数据太旧就返回 None，调用方退回标称参数——
        用 1 秒前的旧位姿去抓，比用标称点更危险。
        """
        if self.object_pose is None or self.object_pose_time is None:
            return None
        max_age = self.get_parameter('object_pose_max_age').value
        if time.monotonic() - self.object_pose_time > max_age:
            return None
        return self.object_pose

    def object_tilt(self):
        """物体轴线相对竖直方向的夹角（度）。物体在世界上是绕 x 翻了 180°
        放置的，所以取 |R[2][2]|——完全竖直时它是 1。"""
        if self.object_quat is None:
            return None
        R = quat_to_mat(self.object_quat)
        return math.degrees(math.acos(max(-1.0, min(1.0, abs(R[2][2])))))

    def cup_frame(self):
        """物体中心 C 和口部朝向 m（世界系/base_link 系）。

        物体模型局部 +z 端是杯口，所以 m = 姿态矩阵第 3 列。物体直立、
        口朝下时 m=(0,0,-1)。
        """
        if self.object_pose is None or self.object_quat is None:
            return None, None
        R = quat_to_mat(self.object_quat)
        return self.object_pose, (R[0][2], R[1][2], R[2][2])

    def grasp_offsets(self):
        """实测“物体相对 TCP”的刚性偏移，全部在工具坐标系里：
            d_tool = 物体中心 - TCP
            v_tool = 口部方向
        用实时物体位姿 + 当前关节正解反算，不假设夹持理想（抓取时物体
        会下滑几毫米、可能歪几度，写死的偏移会把这几毫米一路带进插孔）。
        没有实时位姿时退回理想侧夹的标称偏移。
        """
        p_cur, R_cur = self.tcp_frame_now()
        if self.live_object_pose() is not None:
            C, m = self.cup_frame()
            d_tool = mat_vec(mat_t(R_cur),
                             tuple(C[i] - p_cur[i] for i in range(3)))
            v_tool = mat_vec(mat_t(R_cur), m)
        else:
            d_tool = (0.0, 0.0, self.insert_depth)
            v_tool = mat_vec(mat_t(tool_rotation(self.azimuth)), (0.0, 0.0, -1.0))
        return p_cur, R_cur, d_tool, v_tool

    # ------------------------------------------------------------------ 主流程
    # run() = grasp() + move_away() + check_grasped()（原来的完整演示）。
    # 图形界面（arm_task.py 服务）只调用 grasp() 和 insert()，其中 grasp()
    # 停在"夹着物体、竖直抬起"的状态，紧接着就能 insert()。
    def grasp(self):
        """步骤 1~5：张开 -> 预抓取位 -> 水平插入 -> 合爪 -> 竖直抬起。"""
        if not self.wait_for_ready():
            return False

        self.get_logger().info('机械臂初始关节角: ' +
                               ', '.join(f'{n}={self.joint_positions[n]:.3f}' for n in ARM_JOINT_NAMES))
        self.object_before = self.object_pose
        before = self.object_before
        self.get_logger().info(f'抓取前物体位姿: {before}')

        # 工具 z 轴水平指向 azimuth，水平侧夹
        rot = tool_rotation(self.azimuth)
        cx = math.cos(self.azimuth)
        cy = math.sin(self.azimuth)

        # 目标点：TCP = 物体中心 - 插入方向 * insert_depth。
        # 物体中心优先取 Gazebo 实时位姿（pose/info 真值，50 Hz）：
        # 台面上的物体每次被碰一下都会挪几毫米，写死的标称点就对不上了。
        live = self.live_object_pose()
        if live is not None:
            obj = live
            tilt = self.object_tilt()
            self.get_logger().info(
                f'抓取点按物体实时位姿计算：({obj[0]:+.4f}, {obj[1]:+.4f}, {obj[2]:+.4f})'
                + (f'，轴线倾角 {tilt:.1f}°' if tilt is not None else ''))
            tol_tilt = self.get_parameter('object_tilt_tolerance_deg').value
            if tilt is not None and tilt > tol_tilt:
                self.get_logger().warn(
                    f'    物体倾斜 {tilt:.1f}°（容差 {tol_tilt:.0f}°），夹爪是竖直侧夹，可能夹歪')
        else:
            obj = (self.obj_x, self.obj_y, self.obj_z)
            self.get_logger().warn(
                f'没有新鲜的物体位姿（pose/info 没数据或超过 '
                f'{self.get_parameter("object_pose_max_age").value:.1f} s），'
                f'退回标称抓取点 ({obj[0]:+.3f}, {obj[1]:+.3f}, {obj[2]:.3f})')
        tcp_grasp = (obj[0] - cx * self.insert_depth,
                     obj[1] - cy * self.insert_depth,
                     obj[2])
        tcp_pre = (tcp_grasp[0] - cx * self.backoff,
                   tcp_grasp[1] - cy * self.backoff,
                   tcp_grasp[2])
        tcp_lift = (tcp_grasp[0], tcp_grasp[1], tcp_grasp[2] + self.lift_height)

        # 新版机械臂的零位作为 IK 种子。不过零位附近 LMA 会收敛到
        # joint3 超限的分支，所以先搜索一个合法分支，再以它为种子解
        # 预抓取/抬升，保证三个点落在同一条解分支上。
        seed = list(NOMINAL_SEED)
        q_grasp = self.solve_ik_search(tcp_grasp, rot, seed)
        if q_grasp is None:
            self.get_logger().error(
                '抓取位 IK 无合法解（所有分支都超出关节限位）')
            return False
        q_pre = self.solve_ik_search(tcp_pre, rot, q_grasp)
        q_lift = self.solve_ik_search(tcp_lift, rot, q_grasp)
        # 预抓取点上方一个安全高度，先到这里再竖直下降，避免从零位直接
        # 插值到预抓取位时手臂扫过物体/台面（新臂比旧臂长，原路径会撞）。
        tcp_pre_high = (tcp_pre[0], tcp_pre[1],
                        tcp_pre[2] + self.pre_grasp_clearance)
        q_pre_high = self.solve_ik_search(tcp_pre_high, rot, q_grasp)
        if q_grasp is None or q_pre is None or q_lift is None:
            return False
        self.get_logger().info(f'抓取 TCP: {tuple(round(v, 3) for v in tcp_grasp)}')
        self.get_logger().info('抓取关节角: ' + ', '.join(f'{v:.3f}' for v in q_grasp))
        self.get_logger().info('预抓取关节角: ' + ', '.join(f'{v:.3f}' for v in q_pre))
        self.get_logger().info('抬升关节角: ' + ', '.join(f'{v:.3f}' for v in q_lift))

        # 1. 张开夹爪
        self.get_logger().info(f'[1/7] 张开夹爪到 {self.open_angle:.2f} rad')
        self.send_gripper_goal(self.open_angle, 2.0)
        self.wait_settle(0.5)

        # 2. 到预抓取位：先从上方接近，再竖直下降
        if q_pre_high is not None:
            self.get_logger().info(
                f'[2/7] 手臂先到预抓取点上方 z={tcp_pre_high[2]:.3f}')
            if not self.send_arm_goal(q_pre_high, self.move_duration):
                self.get_logger().error('预抓取上方运动失败')
                return False
            self.wait_tcp(tcp_pre_high, 0.02, 8.0)
            self.get_logger().info('[2.5/7] 竖直下降到预抓取位')
        else:
            self.get_logger().warn(
                '    预抓取上方 IK 无解，直接从当前位置去预抓取位')
        if not self.send_arm_goal(q_pre, self.move_duration):
            self.get_logger().error('预抓取位运动失败')
            return False
        self.wait_tcp(tcp_pre, 0.02, 8.0)
        self.wait_settle()

        # 3. 水平插入（笛卡尔直线，工具姿态全程不变）
        if self.skip_grip:
            # 诊断：不插入、不夹，直接在预抓取位（离物体 6 cm）做空手抬升
            self.get_logger().warn('[3/7] 诊断模式：跳过插入，预抓取位空手抬升')
        else:
            self.get_logger().info('[3/7] 水平插入到抓取位')
            # 起点用“实测 TCP”，不是标称预抓取点：手臂走完关节轨迹后总有几
            # 毫米静差，从实测点插进去，误差不会一路累积到抓取位。
            p_start = self.tcp_now()
            start_err = math.dist(p_start, tcp_pre)
            if start_err > 0.02:
                self.get_logger().error(
                    f'预抓取位偏差 {start_err * 1000:.0f} mm（>20 mm），'
                    '手臂没到位，插入路径会撞到东西，中止')
                return False
            q_start = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
            if not self.send_cartesian_line(
                    p_start, tcp_grasp, rot, self.insert_duration, q_start, 'insert'):
                self.get_logger().error('插入运动失败')
                return False
            # 轨迹结束后手臂常还差几毫米，等它真正到位；不到位就补终点目标，
            # 连续两次都不到位说明这条分支走不过去，不能再合爪。
            if not self.wait_tcp(tcp_grasp, 0.002, 6.0):
                self.get_logger().warn('    插入到位偏慢，补发抓取位关节目标')
                self.send_arm_goal(q_grasp, 1.0)
                if not self.wait_tcp(tcp_grasp, 0.002, 8.0):
                    self.get_logger().warn('    仍未到位，再补发一次')
                    self.send_arm_goal(q_grasp, 1.5)
                    self.wait_tcp(tcp_grasp, 0.002, 8.0)

            actual = self.tcp_now()
            tcp_err = math.dist(actual, tcp_grasp)
            self.get_logger().info(
                '    插入后实测 TCP: (' + ', '.join(f'{v:.4f}' for v in actual) +
                ')，目标 (' + ', '.join(f'{v:.4f}' for v in tcp_grasp) +
                f')，差 {tcp_err * 1000:.1f} mm')
            tcp_tol = self.get_parameter('grasp_tcp_tolerance').value
            if tcp_err > tcp_tol:
                self.get_logger().error(
                    f'❌ 抓取位偏差 {tcp_err * 1000:.1f} mm 超过 {tcp_tol * 1000:.0f} mm，'
                    '合爪只会夹空/夹偏，中止')
                return False

            # 物体中心必须落在工具轴线上（垂直方向偏差 = 两指中线对不准），
            # 否则合爪时两指会一边空、一边把物体推走。
            obj_now = self.live_object_pose()
            if obj_now is not None:
                d = (obj_now[0] - actual[0], obj_now[1] - actual[1],
                     obj_now[2] - actual[2])
                along = d[0] * cx + d[1] * cy
                lateral = math.sqrt(max(0.0, d[0] * d[0] + d[1] * d[1]
                                        + d[2] * d[2] - along * along))
                align_tol = self.get_parameter('grasp_align_tolerance').value
                self.get_logger().info(
                    f'    物体中心相对工具轴线：沿轴 {along * 1000:.1f} mm，'
                    f'垂直 {lateral * 1000:.1f} mm（容差 {align_tol * 1000:.0f} mm）')
                if lateral > align_tol:
                    self.get_logger().error(
                        f'❌ 物体偏离工具轴线 {lateral * 1000:.1f} mm，'
                        '夹爪包不住物体，中止')
                    return False

        # 4. 闭合夹爪：先快速合到预备角，再小步逼近、检测接触
        #    张开是 -0.90，闭合方向是数值增大（趋向 0）
        if self.skip_grip:
            self.get_logger().warn('[4/7] 诊断模式：跳过闭合（空手抬升）')
            self.wait_settle(0.5)
        else:
            self.get_logger().info(
                f'[4/7] 闭合夹爪（快速合到 {self.close_fast:.2f} rad，再小步逼近）')
            self.send_gripper_goal(self.close_fast, self.close_fast_duration)
            self.wait_settle(0.2)
            contact_angle = None
            angle = self.close_fast
            while angle < self.close_min:
                angle = min(self.close_min, angle + self.close_step)
                self.send_gripper_goal(angle, self.close_step_duration)
                self.wait_settle(self.close_settle)
                measured = self.joint_positions.get('gripper_joint1', 0.0)
                error = angle - measured
                self.get_logger().info(
                    f'    指令 {angle:.3f}, 实测 {measured:.3f}, 误差 {error:.3f}')
                if error > self.stall_threshold:
                    contact_angle = measured
                    self.get_logger().info(f'    检测到接触，夹住于 {measured:.3f} rad')
                    break
            if contact_angle is None:
                # 夹爪一直合到底都没被挡住 = 两指之间没有物体。以前这里
                # 只警告然后继续抬升，结果就是“夹着空气上移”，白等两个
                # 周期才在 check_grasped 里判失败。
                self.get_logger().error(
                    '❌ 夹爪闭合到底都没有接触：物体不在两指之间（位置/姿态没对上），'
                    '中止，不抬升')
                return False
            else:
                # 接触后从最后一条指令角再往闭合方向多走 squeeze_extra，把位置环
                # 误差拉大以增加夹持力，否则 V 爪只是轻轻贴住物体，抬升会打滑。
                # 注意：这个夹爪闭合方向是角度增大（-0.90 → 0），所以是加不是减。
                squeeze_goal = min(0.05, angle + self.squeeze_extra)
                self.get_logger().info(
                    f'[4.5/7] 继续夹紧到 {squeeze_goal:.3f} rad（多闭合 {self.squeeze_extra:.2f}）')
                self.send_gripper_goal(squeeze_goal, self.squeeze_duration)
                self.wait_settle(0.6)
                gripped = self.joint_positions.get('gripper_joint1', 0.0)
                self.get_logger().info(f'    夹紧后实测 {gripped:.3f} rad')
                # 如果夹爪在“加力”后继续朝目标合过去，说明物体被推走了/滑了
                if gripped - contact_angle > 0.02:
                    self.get_logger().warn(
                        f'    夹紧后夹爪多走了 {gripped - contact_angle:.3f} rad，'
                        '物体可能在爪内滑动或被推开')
            self.wait_settle(0.5)

        # 5. 竖直抬升：夹住后直接走一条竖直笛卡尔直线，不做中途检测。
        #    下令 lift_height + post_lift_height = 0.23 m；软伺服带载会少走
        #    约 6 cm，实际约 0.17 m，杯口到 0.32，离销尖 0.256 留 6 cm。
        start_tcp = self.tcp_now()
        lift_total = self.lift_height + self.post_lift_height
        lift_target = (start_tcp[0], start_tcp[1], start_tcp[2] + lift_total)
        self.get_logger().info(
            f'[5/7] 竖直上移 {lift_total * 1000:.0f} mm（笛卡尔直线）')
        q_now = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        if not self.send_cartesian_line(
                start_tcp, lift_target, rot,
                self.lift_duration + self.post_lift_duration, q_now, 'lift'):
            self.get_logger().warn('    竖直上移规划失败')
        self.wait_settle(0.3)
        # 注意：这里必须显式返回 True，否则调用者（arm_task.dispatch）把
        # None 当成失败。抬升本身是否真把物体带起来，由 check_grasped()
        # 用物体位姿判定，不在这一步重复做。
        return True

    def move_away(self, rot=None):
        """平滑平移到别处：姿态不变，按世界坐标偏移走一条笛卡尔直线。"""
        if rot is None:
            rot = tool_rotation(self.azimuth)
        p_now = self.tcp_now()
        move_target = (p_now[0] + self.move_away[0],
                       p_now[1] + self.move_away[1],
                       p_now[2] + self.move_away[2])
        self.get_logger().info(
            f'[6/7] 平滑移动到别处 Δ=({self.move_away[0]:+.2f}, '
            f'{self.move_away[1]:+.2f}, {self.move_away[2]:+.2f}) m')
        q_now = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        if not self.send_cartesian_line(
                p_now, move_target, rot, self.move_away_duration, q_now, 'move_away'):
            self.get_logger().warn('    平移规划失败')
        self.wait_settle(0.3)

    def check_grasped(self):
        """看物体位姿，判断口部是否真正脱离了台上的插销。"""
        before = getattr(self, 'object_before', None)
        if before is not None:
            # 高速轨迹下手臂先到目标，物体可能还挂在销上/物理响应滞后，
            # 立即检查会把“正在抬起”误判成失败。给物体一点时间跟上。
            deadline = time.monotonic() + float(
                self.get_parameter('object_settle_timeout').value)
            while time.monotonic() < deadline:
                if self.object_pose is not None \
                        and self.object_pose[2] - before[2] >= 0.005:
                    break
                self.spin_for(0.05)
        after = self.object_pose
        self.get_logger().info(f'抓取后物体位姿: {after}')
        if before is None or after is None:
            self.get_logger().warn('没有收到物体位姿，无法自动判定（检查 pose/info 桥接）')
            return False
        dz = after[2] - before[2]
        # 插销总高 106 mm（销顶世界 z=0.256），物体口部在 z-0.075。只有口部
        # 高出销尖 5 mm 以上才算真正脱离插销被拿起来；只升 30~90 mm 时
        # 口部还在销顶/销边附近，属于挂着没拿起来。
        mouth = after[2] - 0.075
        clear = mouth - 0.256
        self.get_logger().info(
            f'    物体口部 z={mouth:.4f}，销尖 0.256，净空 {clear * 1000:+.1f} mm，'
            f'抬升 {dz * 1000:.0f} mm')
        if clear > 0.005:
            self.get_logger().info('✅ 抓取成功：物体口部已高出销尖 5 mm 以上，完全脱离插销')
            return True
        self.get_logger().error(
            '❌ 抓取失败：物体口部没有完全脱离插销（仍挂在销尖/销边上）')
        return False

    def run(self):
        """自动演示：抓取 -> 抬升 -> 移开 -> 判定。"""
        if not self.grasp():
            return False
        self.move_away()
        return self.check_grasped()

    def insert(self):
        """把夹着的目标沿立柱轴线套到 part4 的立柱上（立柱可以倾斜）。

        关键是"按杯口轴线而不是按 TCP 轴线"去对：侧夹时物体中心在 TCP
        后方，口部方向又垂直于工具 z 轴，所以立柱一歪，固定的竖直下降
        必定插偏。流程：

          1. 从 /fixture_pin_top 读柱顶 P 和轴线 a（朝上），套到底时
             物体中心应在 P + a·pin_final_dz；
          2. 用实测物体位姿反算"物体在爪里的刚性偏移"（d_tool 物体中心
             相对 TCP、v_tool 口部方向），构造手腕姿态 R_insert：把 v_tool
             对准 -a，工具 z 轴仍尽量保持方位角 insert_azimuth_deg；
          3. TCP 先退到 p_far = 套到底点沿 +a 退 pin_approach_dz 处
             （"圆柱朝向的正前方"），整臂摆过去；
          4. 用实测物体位姿闭环对准：位置和姿态没对上就补发修正目标，
             重试后仍对不上就中止，不带着偏差去插；
          5. 姿态不变，沿 -a 走一条笛卡尔直线直插到底，再用物体位姿
             验证是否真的套进去了；
          6. 插到底后立刻张开夹爪（用关节反馈确认两指真的张开），
             沿垂直于立柱轴线的方向（接近方向的反方向）直线后撤，
             最后再验证一次——手指没张开就后撤的话，摩擦会把目标
             从立柱上带下来。

        全部判定都基于 Gazebo 真值位姿 / 关节正解，不依赖"控制器说到了"
        或"时间到了"。
        """
        self.last_failure = None
        if not self.wait_for_ready():
            self.last_failure = '等待控制器 /joint_states 超时'
            return False

        # ---- 1. 立柱位姿：柱顶 P、轴线 a（单位向量，指向销尖）
        pin_dz = self.get_parameter('pin_final_dz').value
        approach_dz = self.get_parameter('pin_approach_dz').value
        az = math.radians(self.get_parameter('insert_azimuth_deg').value)

        if self.get_parameter('use_fixture_pose').value and self.fixture_pin is not None:
            P, q_pin = self.fixture_pin
            R_pin = quat_to_mat(q_pin)
            a = (R_pin[0][2], R_pin[1][2], R_pin[2][2])
            src = '实时位姿'
        else:
            if self.get_parameter('use_fixture_pose').value:
                self.get_logger().warn(
                    '还没收到 /fixture_pin_top（fixture_pose 节点没起来？），'
                    '本次用标称立柱位姿')
            P = (self.get_parameter('insert_x').value,
                 self.get_parameter('insert_y').value,
                 self.get_parameter('insert_final_z').value - pin_dz)
            a = (0.0, 0.0, 1.0)
            src = '标称位姿'
        na = math.sqrt(sum(c * c for c in a)) or 1.0
        a = (a[0] / na, a[1] / na, a[2] / na)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, a[2]))))

        def along(v):
            """向量沿立柱轴线 a 的分量。"""
            return sum(v[i] * a[i] for i in range(3))

        def lateral(v):
            """向量垂直于立柱轴线的分量长度。"""
            d = along(v)
            return math.sqrt(max(0.0, sum(c * c for c in v) - d * d))

        C_des = tuple(P[i] + a[i] * pin_dz for i in range(3))
        C_far = tuple(P[i] + a[i] * (pin_dz + approach_dz) for i in range(3))
        m_des = (-a[0], -a[1], -a[2])          # 口部要朝立柱根部
        # 预抬高目标：沿立柱轴线退到接近点时的世界高度。
        # 立柱竖直时等于原来的 P.z + pin_swing_dz（pin_dz + approach_dz
        # 正好是 0.1635）；立柱倾斜时必须按轴线算——直接加世界 z 的话，
        # 销朝下时会算出一个手臂根本够不到的高度（例如 0.93 m）。
        z_swing = P[2] + (pin_dz + approach_dz) * a[2]
        self.get_logger().info(
            f'立柱（{src}）：柱顶 ({P[0]:+.4f}, {P[1]:+.4f}, {P[2]:.4f})，'
            f'轴线倾角 {tilt:.1f}°；套到底时物体中心应在 '
            f'({C_des[0]:+.4f}, {C_des[1]:+.4f}, {C_des[2]:.4f})')
        if tilt > 30.0:
            self.get_logger().warn(
                f'    立柱倾斜 {tilt:.0f}°，沿轴线的插入路径很陡，注意观察碰撞')

        # ---- 2. 抬到横摆高度（保持当前腕姿，笛卡尔竖直直线）
        p_cur, R_cur, d_tool, v_tool = self.grasp_offsets()
        q_now = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        # 销朝下时接近点可能比当前 TCP 还低，这时已经"够高"，不需要再抬
        p_high = (p_cur[0], p_cur[1], max(p_cur[2], z_swing))
        self.get_logger().info(
            f'[插入 1/5] 竖直抬到 z={p_high[2]:.3f}（当前 TCP z={p_cur[2]:.3f}）')
        if not self.send_cartesian_line(p_cur, p_high, R_cur, 3.0, q_now, 'raise'):
            self.get_logger().warn('    抬高规划失败')
        if not self.wait_tcp(p_high, 0.006, 8.0):
            self.get_logger().warn('    抬高没完全到位，补发关节目标')
            q_high = self.solve_ik_search(p_high, R_cur, q_now, tries=300)
            if q_high is None or not self.send_arm_goal(q_high, 1.5):
                return self._fail(
                    f'抬不到横摆高度 z={p_high[2]:.3f}：IK 无解或轨迹被控制器拒绝')
            if not self.wait_tcp(p_high, 0.008, 8.0):
                off = math.dist(self.tcp_now(), p_high)
                return self._fail(
                    f'抬不到横摆高度 z={p_high[2]:.3f}：TCP 仍差 {off * 1000:.1f} mm')

        # 抬升中物体可能在爪里又滑了一点，按最新状态重新反算夹持关系
        p_cur, R_cur, d_tool, v_tool = self.grasp_offsets()

        R_insert = tool_rotation_align(v_tool, m_des, az)
        if R_insert is None:
            self.get_logger().warn(
                '口部方向与工具 z 轴重合（姿态数据异常），退回固定腕姿')
            R_insert = tool_rotation(az)
        rd = mat_vec(R_insert, d_tool)
        p_final = tuple(C_des[i] - rd[i] for i in range(3))
        p_far = tuple(C_far[i] - rd[i] for i in range(3))

        # 摆臂目标必须在关节上可达，并且从 p_far 沿轴线一路降得到底。
        # 注意：不能拿"上一个解"当种子反复问——IK 会原样返回同一个解，
        # 换分支必须换种子。这里先试当前位形，再撒随机种子找其他分支，
        # 在所有"能降下去"的分支里选离当前关节角最近的。
        q_start = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        rng = random.Random(20261116)
        q_far = None
        best_span = None
        ik_fail = 0
        path_fail = 0
        attempts = int(self.get_parameter('insert_ik_attempts').value)
        for attempt in range(attempts):
            if attempt == 0:
                candidate = self.solve_ik_search(p_far, R_insert, q_start)
            else:
                seed = [rng.uniform(lo, hi) for _, _, _, _, (lo, hi) in ARM_JOINTS]
                candidate = self.solve_ik(p_far, R_insert, seed, quiet=True)
            if candidate is None:
                ik_fail += 1
                continue
            span = max(abs(x - y) for x, y in zip(candidate, q_start))
            if best_span is not None and span >= best_span:
                continue
            if self.plan_cartesian_line(p_far, p_final, R_insert, candidate) is None:
                path_fail += 1
                continue
            q_far, best_span = candidate, span
        if q_far is None:
            return self._fail(
                '找不到能沿立柱轴线插进去的合法位形：'
                f'p_far=({p_far[0]:+.3f}, {p_far[1]:+.3f}, {p_far[2]:+.3f})，'
                f'p_final=({p_final[0]:+.3f}, {p_final[1]:+.3f}, {p_final[2]:+.3f})；'
                f'{attempts} 个候选分支中 {ik_fail} 个在 p_far 处 IK 无解，'
                f'{path_fail} 个无法完成 p_far→p_final 的笛卡尔下降'
                '（关节限位/联合限位/碰撞约束）')

        self.get_logger().info(
            f'[插入 2/5] 摆到立柱正前方 ({p_far[0]:.3f}, {p_far[1]:.3f}, {p_far[2]:.3f})'
            f'（沿轴线退 {approach_dz * 1000:.0f} mm）')
        if not self.send_arm_goal(q_far, self.get_parameter('insert_swing_duration').value):
            return self._fail(
                f'摆臂到立柱正前方 ({p_far[0]:+.3f}, {p_far[1]:+.3f}, '
                f'{p_far[2]:+.3f}) 的轨迹被控制器拒绝')
        if not self.wait_tcp(p_far, 0.01, 12.0):
            self.get_logger().warn('    没到立柱正前方，补发一次关节目标')
            if not self.send_arm_goal(q_far, 2.0) \
                    or not self.wait_tcp(p_far, 0.012, 10.0):
                off = math.dist(self.tcp_now(), p_far)
                return self._fail(
                    f'摆臂两次都没到立柱正前方：TCP 离目标 '
                    f'({p_far[0]:+.3f}, {p_far[1]:+.3f}, {p_far[2]:+.3f}) '
                    f'仍差 {off * 1000:.0f} mm')

        # ---- 3. 闭环对准：用实测物体位姿检查"杯口轴线是否对准立柱轴线"
        lat_tol = self.get_parameter('insert_align_tolerance').value
        ang_tol = math.radians(self.get_parameter('insert_align_angle_deg').value)
        max_iter = int(self.get_parameter('insert_align_iterations').value)
        aligned = False
        for attempt in range(max_iter + 1):
            C_now = None
            if self.live_object_pose() is not None:
                C_now, m_now = self.cup_frame()
            if C_now is None:
                self.get_logger().warn(
                    '    没有实时物体位姿，跳过闭环对准（按标称夹持关系直插）')
                aligned = True
                break
            p_cur, R_cur = self.tcp_frame_now()
            d_tool = mat_vec(mat_t(R_cur),
                             tuple(C_now[i] - p_cur[i] for i in range(3)))
            v_tool = mat_vec(mat_t(R_cur), m_now)
            R_new = tool_rotation_align(v_tool, m_des, az)
            if R_new is not None:
                R_insert = R_new
            rd = mat_vec(R_insert, d_tool)
            p_far = tuple(C_far[i] - rd[i] for i in range(3))
            p_final = tuple(C_des[i] - rd[i] for i in range(3))

            dc = tuple(C_now[i] - C_far[i] for i in range(3))
            lat_err = lateral(dc)
            along_err = along(dc)
            cosang = sum(m_now[i] * m_des[i] for i in range(3))
            ang_err = math.acos(max(-1.0, min(1.0, cosang)))
            mouth_clear = along(tuple(C_now[i] - P[i] for i in range(3))) - 0.075
            self.get_logger().info(
                f'[插入 3/5] 对准检查 {attempt + 1}/{max_iter + 1}：'
                f'横向 {lat_err * 1000:.1f} mm，轴向 {along_err * 1000:+.1f} mm，'
                f'口部偏角 {math.degrees(ang_err):.1f}°，'
                f'口部离柱顶 {mouth_clear * 1000:.0f} mm')
            if lat_err <= lat_tol and ang_err <= ang_tol and mouth_clear >= 0.02:
                aligned = True
                break
            if attempt == max_iter:
                break
            q_cmd = self.solve_ik_search(
                p_far, R_insert,
                [self.joint_positions[n] for n in ARM_JOINT_NAMES])
            if q_cmd is None:
                self.get_logger().warn('    对准修正的 IK 无解')
                break
            self.get_logger().info('    补发对准修正（位置 + 腕姿）')
            self.send_arm_goal(q_cmd, 2.0)
            self.wait_tcp(p_far, 0.01, 8.0)
        if not aligned:
            # 注意：判定条件还有一条“口部必须高于柱顶 20 mm”。之前这里只报
            # 横向/偏角，物体已经被别的实例插到柱上（口部 -100 mm）时，
            # 日志会写成“横向/偏角超限”，看起来像 URDF/IK 问题，实际不是。
            return self._fail(
                f'对准失败：横向 {lat_err * 1000:.1f} mm / 容差 '
                f'{lat_tol * 1000:.0f} mm，口部偏角 {math.degrees(ang_err):.1f}° / '
                f'容差 {math.degrees(ang_tol):.1f}°，口部离柱顶 '
                f'{mouth_clear * 1000:.0f} mm / 需 ≥20 mm；直插会撞立柱')

        # ---- 4. 沿立柱轴线走笛卡尔直线直插（姿态全程不变）
        p_cur, R_cur = self.tcp_frame_now()
        q_now = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        if self.live_object_pose() is not None:
            C_now, m_now = self.cup_frame()
            d_tool = mat_vec(mat_t(R_cur),
                             tuple(C_now[i] - p_cur[i] for i in range(3)))
            p_final = tuple(C_des[i] - mat_vec(R_insert, d_tool)[i] for i in range(3))
        self.get_logger().info(
            f'[插入 4/5] 沿立柱轴线直插到物体中心 '
            f'({C_des[0]:+.3f}, {C_des[1]:+.3f}, {C_des[2]:.3f})')
        if not self.send_cartesian_line(
                p_cur, p_final, R_insert,
                self.get_parameter('insert_down_duration').value, q_now, 'insert_down'):
            return self._fail(
                '沿立柱轴线插入的笛卡尔路径规划失败：'
                f'起点 ({p_cur[0]:+.3f}, {p_cur[1]:+.3f}, {p_cur[2]:+.3f}) → '
                f'终点 ({p_final[0]:+.3f}, {p_final[1]:+.3f}, {p_final[2]:+.3f})'
                '，路点 IK 超限或轨迹被拒绝')
        if not self.wait_tcp(p_final, 0.004, 8.0):
            self.get_logger().warn('    没插到底，补发终点关节目标')
            q_final = self.solve_ik(p_final, R_insert, q_now)
            if q_final is None or not self.send_arm_goal(q_final, 1.5) \
                    or not self.wait_tcp(p_final, 0.005, 8.0):
                off = math.dist(self.tcp_now(), p_final)
                return self._fail(
                    f'降不到底：TCP 离目标仍差 {off * 1000:.0f} mm'
                    '（口沿多半卡在柱顶，已保持夹爪闭合等待处理）')

        # 套到底验证：用实测物体位姿看轴向深度、横向偏差、口部偏角
        seat_lat = self.get_parameter('insert_seat_lateral_tol').value
        seat_dep = self.get_parameter('insert_seat_depth_tol').value
        self.wait_settle(0.3)
        C_now, m_now = (None, None)
        for _ in range(10):
            if self.live_object_pose() is not None:
                C_now, m_now = self.cup_frame()
                break
            self.wait_settle(0.1)
        if C_now is not None:
            d = tuple(C_now[i] - P[i] for i in range(3))
            depth, off = along(d), lateral(d)
            cosang = sum(m_now[i] * m_des[i] for i in range(3))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
            self.get_logger().info(
                f'    套到底检查：轴向 {depth * 1000:+.1f} mm'
                f'（目标 {pin_dz * 1000:+.1f}），横向 {off * 1000:.1f} mm，'
                f'口部偏角 {ang:.1f}°')
            if off > seat_lat or depth > pin_dz + seat_dep \
                    or ang > math.degrees(ang_tol):
                return self._fail(
                    f'没套到底：横向 {off * 1000:.1f} mm / 容差 '
                    f'{seat_lat * 1000:.1f} mm，轴向 {depth * 1000:+.1f} mm / '
                    f'允许 ≤{(pin_dz + seat_dep) * 1000:+.1f} mm，'
                    f'口部偏角 {ang:.1f}° / 容差 {math.degrees(ang_tol):.1f}°'
                    '（口沿卡住或偏了，先不松爪）')
        else:
            self.get_logger().warn('    没有实时物体位姿，无法验证套入深度')

        # ---- 5. 插到底后立刻张开夹爪，确认张开后马上后撤
        # 不要"张开轨迹走完就退"：gz 的夹爪也是位置伺服，轨迹时间到了
        # 手指可能还夹着目标，后撤的摩擦力会把目标从立柱上带下来。
        # 这里直接用关节反馈确认两指真的张开，然后沿接近方向的反方向
        # （-工具 z）直线退出——这是进来的原路，不再贴着杯壁向上滑。
        self.get_logger().info(
            f'[插入 5/5] 插到底，张开夹爪到 {self.open_angle:.2f} rad 并立即后撤')
        self.send_gripper_goal(self.open_angle, 1.0)
        opened = self.wait_gripper(self.open_angle, 0.05, 3.0)
        if not opened:
            g1 = self.joint_positions.get('gripper_joint1')
            g2 = self.joint_positions.get('gripper_joint2')
            return self._fail(
                '夹爪没有确认张开，先不后撤（避免把目标带下来）：'
                f'目标 {self.open_angle:.3f}/{ -self.open_angle:.3f} rad，'
                f'实测 {g1}/{g2} rad；目标已插到底，磁铁会保持吸合')
        p_cur = self.tcp_now()
        q_now = [self.joint_positions[n] for n in ARM_JOINT_NAMES]
        retreat = self.get_parameter('insert_retreat').value
        # 后撤方向：垂直于立柱轴线的方向。工具 z 轴就是接近方向，侧夹时
        # 本来就和立柱轴线垂直；这里再把可能残留的轴向分量投影掉并归一化，
        # 保证是严格的"垂直于轴线"退出，不会沿杯壁滑动。
        z_tool = (R_insert[0][2], R_insert[1][2], R_insert[2][2])
        axial = sum(z_tool[i] * a[i] for i in range(3))
        z_perp = [z_tool[i] - axial * a[i] for i in range(3)]
        nz = math.sqrt(sum(c * c for c in z_perp))
        if nz < 1e-6:
            # 理论上侧夹不会出现（口部方向与工具 z 垂直），兜底取一个
            # 与立柱轴线垂直的水平方向
            ref = (1.0, 0.0, 0.0)
            z_perp = [ref[i] - sum(ref[j] * a[j] for j in range(3)) * a[i]
                      for i in range(3)]
            nz = math.sqrt(sum(c * c for c in z_perp)) or 1.0
        z_perp = [c / nz for c in z_perp]
        p_out = tuple(p_cur[i] - z_perp[i] * retreat for i in range(3))
        axis_ang = 90.0 - math.degrees(math.asin(max(-1.0, min(1.0, abs(
            sum(z_perp[i] * a[i] for i in range(3)))))))
        self.get_logger().info(
            f'    沿垂直于立柱轴线的方向后撤 {retreat * 1000:.0f} mm'
            f'（退出方向与轴线夹角 {axis_ang:.1f}°）')
        if not self.send_cartesian_line(p_cur, p_out, R_insert, 1.5, q_now, 'retreat'):
            self.get_logger().warn('    后撤规划失败')
        self.wait_settle(0.2)

        # ---- 判定：退出后物体应该留在立柱上（中心在轴线附近、套到位）
        C_now = None
        for _ in range(10):
            if self.live_object_pose() is not None:
                C_now = self.object_pose
                break
            self.wait_settle(0.1)
        if C_now is None:
            return self._fail(
                '没有收到新鲜的物体位姿，无法判定插入结果'
                '（检查 /world/rm_robot_world/pose/info 桥接和 object_pose_max_age）')
        d = tuple(C_now[i] - P[i] for i in range(3))
        depth, off = along(d), lateral(d)
        self.get_logger().info(
            f'    退出后物体中心 ({C_now[0]:+.3f}, {C_now[1]:+.3f}, {C_now[2]:+.3f})，'
            f'离立柱轴线 {off * 1000:.1f} mm，轴向 {depth * 1000:+.1f} mm')
        if off < 0.012 and depth < pin_dz + 0.02:
            self.get_logger().info('✅ 插入成功：目标已套在立柱上')
            return True
        return self._fail(
            f'退出后目标不在立柱上：离轴线 {off * 1000:.1f} mm'
            f'（要求 <12.0 mm），轴向 {depth * 1000:+.1f} mm'
            f'（要求 <{(pin_dz + 0.02) * 1000:+.1f} mm），'
            '多半没套进去或被后撤带走了')


def main():
    rclpy.init()
    node = GraspDemo()
    ok = False
    try:
        ok = node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
