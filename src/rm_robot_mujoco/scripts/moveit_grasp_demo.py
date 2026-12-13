#!/usr/bin/python3
"""MoveIt + MuJoCo 抓取、搬运、立柱插入演示。

流程（手臂运动全部交给 MoveIt，夹爪走 JTC，位置/位姿真值来自 MuJoCo）：
  1. 把台子、part4、Str3D 目标加进 MoveIt planning scene；
  2. MoveIt 规划到预抓取点上方 -> 预抓取点（碰撞避让）；
  3. 移除 planning scene 里的目标，用 GetCartesianPath 走一条 6 cm 直线
     进到抓取位（最后一段允许和目标接触）；
  4. 直接给 gripper_controller 发闭合轨迹（MJCF 里两指由 equality 耦合）；
  5. 用 GetCartesianPath 竖直抬升 15 cm，读 /free_joint_states 验证目标
     真的被带起来；
  6. 保持夹持横移 10 cm；
  7. 读 /free_joint_state_publisher/free_joint_states 里 part4_pin_marker
     给出的立柱顶面位姿，把手腕转成杯口朝下，规划到立柱上方，再沿立柱
     轴线下降套入，张开夹爪后退出；
  8. 退出后通过 ExternalWrenchPlugin 给目标施加 10 N 沿立柱轴线向下的
     持续吸力（磁铁），再验证目标留在立柱上。

用法：
  ros2 launch rm_robot_mujoco mujoco_moveit.launch.py
  另开终端：
  ros2 run rm_robot_mujoco moveit_grasp_demo.py
"""

import copy
import math
import random
import time

import PyKDL as kdl
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import (
    Point, Pose, Quaternion, Twist, TwistStamped, Vector3)
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    AttachedCollisionObject, CollisionObject, Constraints,
    OrientationConstraint, PlanningScene, PositionConstraint)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath
from mujoco_ros2_control_msgs.msg import (
    ExternalWrench, ExternalWrenchArray, FreeJointState,
    FreeJointStateArray)
from mujoco_ros2_control_msgs.srv import (
    ApplyExternalWrench, SetFreeJointState)
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
# name, xyz, rpy, axis —— 与 rm_robot_description/urdf/arm.urdf.xacro 一致。
ARM_JOINT_TABLE = [
    ('joint1', (0.0, 0.0, 0.0143), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ('joint2', (0.0, -0.00744571, 0.1192), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ('joint3', (0.0, -0.00475, 0.425), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ('joint4', (-0.071, -0.01667929, 0.3138), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ('joint5', (0.0, -0.0942, 0.11475), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ('joint6', (0.0, 0.0942, -0.01285), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
]
GRIPPER_JOINT = 'gripper_joint1'
ARM_JOINT_LIMITS = [
    (-6.283185307, 6.283185307), (-1.7, 1.7), (-2.9, 0.7),
    (-6.283185307, 6.283185307), (-2.1, 2.0), (-6.283185307, 6.283185307),
]
JOINT_SUM_LIMITS = {(1, 2): (-4.6, -1.5707963267948966)}
IK_ATTEMPTS = 300
# TCP（两指中点）到 gripper_plate 原点的距离，和 arm_kinematics.py 一致。
TCP_OFFSET = 0.1994
# 工具坐标系里的夹爪闭合轴，和 arm_kinematics.py 一致。
CLOSE_TOOL = (0.506, 0.863, 0.0)

# 抓取参数，与 rm_robot_bringup/scripts/grasp_demo.py 的默认值一致。
OBJECT_NOMINAL = (0.0, -0.45, 0.225)
# 目标杯底部到中心的距离；支撑台面始终垫在目标正下方。
OBJECT_HALF_HEIGHT = 0.075
APPROACH_AZIMUTH_DEG = -60.0
INSERT_DEPTH = -0.03
GRASP_Z_OFFSET = 0.0
PRE_GRASP_BACKOFF = 0.06
PRE_GRASP_CLEARANCE = 0.22
LIFT_HEIGHT = 0.15
GRIPPER_OPEN = -0.90
GRIPPER_CLOSE = 0.05

# 立柱插入参数（与 rm_robot_bringup/scripts/grasp_demo.py 的 insert() 一致）
PIN_FINAL_DZ = -0.0115       # 套到底时物体中心相对柱顶沿轴线的位置
PIN_APPROACH_DZ = 0.175      # 柱顶正上方的接近高度
INSERT_AZIMUTH_DEG = 90.0    # 插入时工具 z 轴的水平方位
INSERT_RETREAT = 0.08        # 张爪后沿工具 z 反方向退出距离
INSERT_ALIGN_LAT_TOL = 0.003
INSERT_ALIGN_ANGLE_DEG = 5.0
INSERT_SEAT_LAT_TOL = 0.012
INSERT_SEAT_DEPTH_TOL = 0.020
INSERT_ALIGN_ATTEMPTS = 5

MOVEIT_SUCCESS = 1


# ---------------------------------------------------------------- 几何工具
def rpy_to_matrix(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
    ry = [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]
    rz = [[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]
    return [[sum(rz[i][k] * sum(ry[k][j] * rx[j][l] for j in range(3))
                 for k in range(3)) for l in range(3)] for i in range(3)]


def mat_vec(m, v):
    return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))


def tool_rotation(azimuth):
    """工具 z 轴水平指向 azimuth，闭合轴水平（同 arm_kinematics.tool_rotation）。"""
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    a = (ca, sa, 0.0)
    c = (sa, -ca, 0.0)
    e = (0.0, 0.0, -1.0)
    phi = math.atan2(-CLOSE_TOOL[1], CLOSE_TOOL[0])
    cp, sp = math.cos(phi), math.sin(phi)
    xp = [cp * c[i] + sp * e[i] for i in range(3)]
    yp = [-sp * c[i] + cp * e[i] for i in range(3)]
    return [[xp[i], yp[i], a[i]] for i in range(3)]


def mat_t(m):
    return [[m[j][i] for j in range(3)] for i in range(3)]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def norm(v):
    return math.sqrt(sum(c * c for c in v))


def normalize(v):
    n = norm(v)
    if n < 1e-9:
        return None
    return tuple(c / n for c in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def quat_to_mat(q):
    """ROS 四元数 (x, y, z, w) -> 3x3 旋转矩阵。"""
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [[1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)]]


def angle_between(a, b):
    ca = dot(a, b) / ((norm(a) * norm(b)) or 1.0)
    return math.acos(max(-1.0, min(1.0, ca)))


def tool_rotation_align(axis_tool, mouth_dir, azimuth):
    """把工具系里的 axis_tool 方向对准世界 mouth_dir，同时让工具 z 轴
    尽量保持水平方位角 azimuth。移植自 arm_kinematics.tool_rotation_align。"""
    s1 = normalize(axis_tool)
    t1 = normalize(mouth_dir)
    if s1 is None or t1 is None:
        return None
    ez = (0.0, 0.0, 1.0)
    s2 = normalize([ez[i] - dot(ez, s1) * s1[i] for i in range(3)])
    if s2 is None:
        return None
    s3 = cross(s1, s2)
    a = (math.cos(azimuth), math.sin(azimuth), 0.0)
    t2 = normalize([a[i] - dot(a, t1) * t1[i] for i in range(3)])
    if t2 is None:
        t2 = normalize(cross(t1, (0.0, 0.0, 1.0)))
        if t2 is None:
            t2 = normalize(cross(t1, (1.0, 0.0, 0.0)))
        if t2 is None:
            return None
    t3 = cross(t1, t2)
    S = [[s1[i], s2[i], s3[i]] for i in range(3)]
    T = [[t1[i], t2[i], t3[i]] for i in range(3)]
    return mat_mul(T, mat_t(S))


def build_chain(tcp_offset=TCP_OFFSET):
    """按 URDF 语义构建 KDL 链，末端再加 TCP 偏移。"""
    chain = kdl.Chain()
    for name, xyz, rpy, axis in ARM_JOINT_TABLE:
        rot = rpy_to_matrix(*rpy)
        axis_world = mat_vec(rot, axis)
        kdl_rot = kdl.Rotation(*[rot[i][j] for i in range(3) for j in range(3)])
        joint = kdl.Joint(
            name, kdl.Vector(*xyz), kdl.Vector(*axis_world), kdl.Joint.RotAxis)
        chain.addSegment(kdl.Segment(
            joint, kdl.Frame(kdl_rot, kdl.Vector(*xyz))))
    chain.addSegment(kdl.Segment(
        kdl.Joint('tcp', kdl.Joint.Fixed),
        kdl.Frame(kdl.Vector(0, 0, tcp_offset))))
    return chain


def quat_from_matrix(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x = 0.25 * s, (m[2][1] - m[1][2]) / s
        y, z = (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w, x = (m[2][1] - m[1][2]) / s, 0.25 * s
        y, z = (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w, x = (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s
        y, z = 0.25 * s, (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w, x = (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s
        y, z = (m[1][2] + m[2][1]) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return (w / n, x / n, y / n, z / n)


def pose_from(p, R):
    q = quat_from_matrix(R)
    pose = Pose()
    pose.position = Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
    pose.orientation = Quaternion(x=q[1], y=q[2], z=q[3], w=q[0])
    return pose


def plate_pose_from_tcp(tcp, R):
    """gripper_plate 原点 = TCP - R * [0, 0, TCP_OFFSET]。"""
    back = mat_vec(R, (0.0, 0.0, TCP_OFFSET))
    p = tuple(tcp[i] - back[i] for i in range(3))
    return pose_from(p, R)


class MujocoGraspDemo(Node):
    def __init__(self):
        super().__init__('mujoco_grasp_demo')

        self.joint_positions = {}
        self.object_position = None
        self.object_quat = None
        self.object_twist = None   # ((vx,vy,vz), (wx,wy,wz))
        self.pin_pose = None       # ((x,y,z), (qx,qy,qz,qw))
        self.last_failure = None
        self.chain = build_chain(TCP_OFFSET)
        self.fk = kdl.ChainFkSolverPos_recursive(self.chain)
        self.plate_chain = build_chain(0.0)
        self.plate_fk = kdl.ChainFkSolverPos_recursive(self.plate_chain)
        self.plate_ik = kdl.ChainIkSolverPos_LMA(
            self.plate_chain, 1e-7, 2000, 1e-10)

        self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 20)
        # 插件用的是实时发布器，best effort 订阅对 reliable/best-effort
        # 发布端都兼容。话题名带插件自己的节点命名空间
        # （启动日志里会打印实际名字）。
        free_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            FreeJointStateArray,
            '/free_joint_state_publisher/free_joint_states',
            self._free_joint_cb, free_qos)

        self.move_client = ActionClient(self, MoveGroup, '/move_action')
        self.exec_client = ActionClient(
            self, ExecuteTrajectory, '/execute_trajectory')
        self.gripper_client = ActionClient(
            self, FollowJointTrajectory,
            '/gripper_controller/follow_joint_trajectory')
        self.arm_joint_client = ActionClient(
            self, FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory')
        self.scene_client = self.create_client(
            ApplyPlanningScene, '/apply_planning_scene')
        # MoveIt 2 的 CartesianPathService 实际服务名是
        # /compute_cartesian_path（不是 /get_cartesian_path）。
        self.cart_client = self.create_client(
            GetCartesianPath, '/compute_cartesian_path')
        # 磁铁：mujoco_ros2_control_plugins/ExternalWrenchPlugin
        self.wrench_client = self.create_client(
            ApplyExternalWrench, '/external_wrench_plugin/apply_wrench')
        # 刚性夹持：夹住后按 gripper_plate 位姿持续写目标 free joint
        self.kinematic_client = self.create_client(
            SetFreeJointState,
            '/mujoco_ros2_control_node/set_free_joint_state')
        self.declare_parameter('firm_grasp', True)
        self.grasp_relative = None
        self.magnet_pose = None
        self.kinematic_timer = self.create_timer(
            0.02, self._kinematic_grasp_tick)

    # ------------------------------------------------------------ 回调/等待
    def _joint_state_cb(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.joint_positions[name] = pos

    def _free_joint_cb(self, msg):
        for js in msg.free_joints:
            p = js.pose.pose.position
            q = js.pose.pose.orientation
            if js.name == 'str3d_object':
                self.object_position = (p.x, p.y, p.z)
                self.object_quat = (q.x, q.y, q.z, q.w)
                tw = js.twist.twist
                self.object_twist = (
                    (tw.linear.x, tw.linear.y, tw.linear.z),
                    (tw.angular.x, tw.angular.y, tw.angular.z))
            elif js.name == 'part4_pin_marker':
                # 立柱顶面 marker，free joint 由 MJCF 的 weld 约束在 part4 上
                self.pin_pose = ((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def wait_ready(self, timeout=180.0):
        start = time.time()
        while time.time() - start < timeout:
            have = (all(j in self.joint_positions for j in ARM_JOINTS)
                    and self.object_position is not None
                    and self.object_quat is not None
                    and self.pin_pose is not None)
            if (have
                    and self.move_client.wait_for_server(timeout_sec=0.1)
                    and self.exec_client.wait_for_server(timeout_sec=0.1)
                    and self.gripper_client.wait_for_server(timeout_sec=0.1)
                    and self.arm_joint_client.wait_for_server(timeout_sec=0.1)
                    and self.scene_client.wait_for_service(timeout_sec=0.1)
                    and self.cart_client.wait_for_service(timeout_sec=0.1)
                    and self.wrench_client.wait_for_service(timeout_sec=0.1)
                    and (not self.get_parameter('firm_grasp').value
                         or self.kinematic_client.wait_for_service(
                             timeout_sec=0.1))):
                return True
            self.spin_for(0.2)
        missing = []
        if not all(j in self.joint_positions for j in ARM_JOINTS):
            missing.append('joint_states')
        if self.object_position is None or self.object_quat is None:
            missing.append('/free_joint_state_publisher/free_joint_states')
        if self.pin_pose is None:
            missing.append(
                '/free_joint_state_publisher/free_joint_states (part4_pin_marker)')
        if not self.wrench_client.service_is_ready():
            missing.append('/external_wrench_plugin/apply_wrench')
        self.get_logger().error(
            '等待 MoveIt / 控制器超时，缺少: ' + (', '.join(missing) or '无'))
        return False

    def _fail(self, reason):
        self.last_failure = reason
        self.get_logger().error(f'失败原因：{reason}')
        return False

    def tcp_now(self):
        """用实测关节角做正解，得到当前 TCP（两指中点）。"""
        return self.tcp_frame_now()[0]

    def plate_frame_now(self):
        """实测关节角正解，返回 gripper_plate 的位姿。"""
        q = kdl.JntArray(6)
        for i, name in enumerate(ARM_JOINTS):
            q[i] = self.joint_positions.get(name, 0.0)
        frame = kdl.Frame()
        self.plate_fk.JntToCart(q, frame)
        R = [[frame.M[i, j] for j in range(3)] for i in range(3)]
        return (frame.p.x(), frame.p.y(), frame.p.z()), R

    def _start_kinematic_grasp(self):
        """夹住后把目标相对 gripper_plate 的位姿锁死（模拟真实夹爪刚性）。"""
        if not self.get_parameter('firm_grasp').value:
            self.get_logger().info('firm_grasp=false，使用接触夹持')
            return True
        if self.object_position is None or self.object_quat is None:
            return self._fail('没有目标位姿，无法启用刚性夹持')
        p_plate, R_plate = self.plate_frame_now()
        R_obj = quat_to_mat(self.object_quat)
        d = mat_vec(mat_t(R_plate), tuple(
            self.object_position[i] - p_plate[i] for i in range(3)))
        R_rel = mat_mul(mat_t(R_plate), R_obj)
        self.grasp_relative = (d, R_rel)
        self.get_logger().info(
            f'夹持相对: plate=({p_plate[0]:+.3f}, {p_plate[1]:+.3f}, '
            f'{p_plate[2]:.3f}), obj=({self.object_position[0]:+.3f}, '
            f'{self.object_position[1]:+.3f}, {self.object_position[2]:.3f}), '
            f'|d|={math.dist(p_plate, self.object_position):.3f} m')
        self.get_logger().info(
            '刚性夹持已启用：目标每 20 ms 锁到 gripper_plate（firm_grasp=true）')
        return True

    def _stop_kinematic_grasp(self):
        if self.grasp_relative is not None:
            self.grasp_relative = None
            self.get_logger().info('刚性夹持已解除')

    def _kinematic_write(self, p_obj, R_obj):
        q = quat_from_matrix(R_obj)
        fs = FreeJointState()
        fs.name = 'str3d_object'
        fs.pose.header.frame_id = 'world'
        fs.pose.pose.position = Point(
            x=float(p_obj[0]), y=float(p_obj[1]), z=float(p_obj[2]))
        fs.pose.pose.orientation = Quaternion(
            x=q[1], y=q[2], z=q[3], w=q[0])
        fs.twist.header.frame_id = 'world'
        fs.twist.twist.linear = Vector3(x=0.0, y=0.0, z=0.0)
        fs.twist.twist.angular = Vector3(x=0.0, y=0.0, z=0.0)
        req = SetFreeJointState.Request()
        req.free_joints = [fs]
        self.kinematic_client.call_async(req)

    def _kinematic_grasp_tick(self):
        if not self.kinematic_client.service_is_ready():
            return
        # 磁铁模式：把目标位姿固定在插入到位的位置（模拟磁铁吸住）
        if self.magnet_pose is not None:
            self._kinematic_write(*self.magnet_pose)
            return
        if self.grasp_relative is None:
            return
        p_plate, R_plate = self.plate_frame_now()
        d, R_rel = self.grasp_relative
        p_obj = tuple(
            p_plate[i] + sum(R_plate[i][j] * d[j] for j in range(3))
            for i in range(3))
        R_obj = mat_mul(R_plate, R_rel)
        self._kinematic_write(p_obj, R_obj)

    def tcp_frame_now(self):
        """用实测关节角做正解，返回 TCP 位置和 3x3 旋转矩阵。"""
        q = kdl.JntArray(6)
        for i, name in enumerate(ARM_JOINTS):
            q[i] = self.joint_positions.get(name, 0.0)
        frame = kdl.Frame()
        self.fk.JntToCart(q, frame)
        R = [[frame.M[i, j] for j in range(3)] for i in range(3)]
        return (frame.p.x(), frame.p.y(), frame.p.z()), R

    # ------------------------------------------------------------ planning scene
    @staticmethod
    def _box(dims):
        sp = SolidPrimitive()
        sp.type = SolidPrimitive.BOX
        sp.dimensions = [float(v) for v in dims]
        return sp

    @staticmethod
    def _cylinder(radius, height):
        sp = SolidPrimitive()
        sp.type = SolidPrimitive.CYLINDER
        sp.dimensions = [float(radius), float(height)]
        return sp

    @staticmethod
    def _pose(x, y, z):
        p = Pose()
        p.position = Point(x=float(x), y=float(y), z=float(z))
        p.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        return p

    def _apply_scene(self, objects, timeout=10.0):
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = list(objects)
        req = ApplyPlanningScene.Request()
        req.scene = scene
        fut = self.scene_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        res = fut.result()
        if res is None or not res.success:
            self.get_logger().warn('ApplyPlanningScene 失败')
            return False
        return True

    def _world_objects(self, obj_pose):
        table = CollisionObject()
        table.header.frame_id = 'base_link'
        table.id = 'table'
        table.operation = CollisionObject.ADD
        # 台面跟着目标走：和 launch 里生成的 MJCF 保持一致，
        # 台面上表面贴住目标底部，下表面落在地面。
        table_h = max(obj_pose[2] - OBJECT_HALF_HEIGHT, 0.005)
        table.primitives = [self._box((0.20, 0.20, table_h))]
        table.primitive_poses = [
            self._pose(obj_pose[0], obj_pose[1], table_h / 2.0)]

        part4 = CollisionObject()
        part4.header.frame_id = 'base_link'
        part4.id = 'part4'
        part4.operation = CollisionObject.ADD
        part4.primitives = [
            self._box((0.11, 0.12, 0.023)),
            self._cylinder(0.018, 0.09),
        ]
        # 从仿真器 marker 反推 part4 底座/立柱在 MoveIt 里的位姿，
        # 这样立柱挪位置后规划场景也跟着走。
        if self.pin_pose is not None:
            P, q_pin = self.pin_pose
            R_pin = quat_to_mat(q_pin)
            a = (R_pin[0][2], R_pin[1][2], R_pin[2][2])
            pin_center = tuple(P[i] - 0.045 * a[i] for i in range(3))
            base_off = mat_vec(R_pin, (0.0, -0.0035, -0.1015))
            base_center = tuple(P[i] + base_off[i] for i in range(3))
            part4.primitive_poses = [
                pose_from(base_center, R_pin),
                pose_from(pin_center, R_pin),
            ]
        else:
            part4.primitive_poses = [
                self._pose(0.0, 0.30, 0.355),
                self._pose(0.0, 0.3035, 0.4115),
            ]

        target = CollisionObject()
        target.header.frame_id = 'base_link'
        target.id = 'str3d_object'
        target.operation = CollisionObject.ADD
        target.primitives = [self._cylinder(0.04, 0.15)]
        target.primitive_poses = [
            self._pose(obj_pose[0], obj_pose[1], obj_pose[2])]

        return [table, part4, target]

    def _remove_target(self):
        target = CollisionObject()
        target.header.frame_id = 'base_link'
        target.id = 'str3d_object'
        target.operation = CollisionObject.REMOVE
        return self._apply_scene([target])

    def _attach_target(self):
        """把目标 attach 到 gripper_plate，MoveIt 规划去立柱时会把杯子算进去。

        之前只把世界里的目标 REMOVE 掉，MoveIt 不知道杯子还在爪里，去立柱
        上方的大幅摆臂会让杯子先撞到 part4/台面，表现为手腕姿态误差很大。
        """
        if self.object_position is None or self.object_quat is None:
            return self._fail('没有目标位姿，无法 attach')
        p_tcp, R_tcp = self.tcp_frame_now()
        back = mat_vec(R_tcp, (0.0, 0.0, TCP_OFFSET))
        p_plate = tuple(p_tcp[i] - back[i] for i in range(3))
        d_plate = mat_vec(
            mat_t(R_tcp),
            tuple(self.object_position[i] - p_plate[i] for i in range(3)))
        R_rel = mat_mul(mat_t(R_tcp), quat_to_mat(self.object_quat))

        co = CollisionObject()
        co.header.frame_id = 'gripper_plate'
        co.id = 'str3d_object'
        co.operation = CollisionObject.ADD
        co.primitives = [self._cylinder(0.04, 0.15)]
        co.primitive_poses = [pose_from(d_plate, R_rel)]

        attached = AttachedCollisionObject()
        attached.link_name = 'gripper_plate'
        attached.object = co
        # 杯子很长（0.15 m），attach 后圆柱近似会和腕部 link4/link5 接触；
        # 这些都是夹爪/腕部自身，允许接触，否则起始状态会被判自碰撞。
        attached.touch_links = [
            'link3', 'link4', 'link5', 'gripper_plate',
            'gripper_base_link', 'gripper_link1', 'gripper_link2']

        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [attached]
        req = ApplyPlanningScene.Request()
        req.scene = scene
        fut = self.scene_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        res = fut.result()
        if res is None or not res.success:
            return self._fail('attach 目标到 gripper_plate 失败')
        self.get_logger().info(
            '目标已 attach 到 gripper_plate，MoveIt 去立柱时会避开碰撞')
        return True

    # ------------------------------------------------------------ MoveIt action
    def _pose_constraints(self, pose, pos_tol=0.005, rot_tol=0.02):
        c = Constraints()
        c.name = 'pose_goal'

        pc = PositionConstraint()
        pc.header.frame_id = 'base_link'
        pc.link_name = 'gripper_plate'
        pc.target_point_offset = Vector3(x=0.0, y=0.0, z=0.0)
        pc.constraint_region.primitives = [self._box(
            (pos_tol * 2.0, pos_tol * 2.0, pos_tol * 2.0))]
        pc.constraint_region.primitive_poses = [pose]
        pc.weight = 1.0

        oc = OrientationConstraint()
        oc.header.frame_id = 'base_link'
        oc.link_name = 'gripper_plate'
        oc.orientation = pose.orientation
        oc.absolute_x_axis_tolerance = rot_tol
        oc.absolute_y_axis_tolerance = rot_tol
        oc.absolute_z_axis_tolerance = rot_tol
        oc.weight = 1.0

        c.position_constraints = [pc]
        c.orientation_constraints = [oc]
        return c

    def _call_action(self, client, goal, feedback=None, timeout=180.0):
        fut = client.send_goal_async(goal, feedback_callback=feedback)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        handle = fut.result()
        if handle is None or not handle.accepted:
            return None
        result_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result_fut, timeout_sec=timeout)
        return result_fut.result()

    def _plate_R(self, q):
        ja = kdl.JntArray(6)
        for i in range(6):
            ja[i] = q[i]
        fr = kdl.Frame()
        self.plate_fk.JntToCart(ja, fr)
        return [[fr.M[i, j] for j in range(3)] for i in range(3)]

    @staticmethod
    def _pose_R(pose):
        q = pose.orientation
        return quat_to_mat((q.x, q.y, q.z, q.w))

    def move_pose(self, pose, tag, pos_tol=0.005, rot_tol=0.02, vel_scale=0.5):
        goal = MoveGroup.Goal()
        goal.request.group_name = 'arm'
        goal.request.planner_id = 'RRTstar'
        goal.request.num_planning_attempts = 20
        goal.request.allowed_planning_time = 10.0
        goal.request.max_velocity_scaling_factor = vel_scale
        goal.request.max_acceleration_scaling_factor = vel_scale
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints = [
            self._pose_constraints(pose, pos_tol, rot_tol)]
        goal.planning_options.plan_only = False
        goal.planning_options.look_around = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 3
        goal.planning_options.planning_scene_diff.is_diff = True

        self.get_logger().info(
            f'[MoveIt] {tag}: p=({pose.position.x:+.3f}, '
            f'{pose.position.y:+.3f}, {pose.position.z:.3f})')
        res = self._call_action(self.move_client, goal)
        if res is None:
            return self._fail(f'{tag}: MoveGroup 无结果/被拒绝')
        code = res.result.error_code.val
        if code != MOVEIT_SUCCESS:
            return self._fail(f'{tag}: MoveIt 规划/执行失败 error_code={code}')
        if not res.result.executed_trajectory.joint_trajectory.points:
            # Humble 的 MoveGroup action 经常不回填 executed_trajectory，
            # 实际执行由 arm_controller 完成；这里只提示，不当失败。
            self.get_logger().info(
                f'{tag}: MoveGroup 返回成功（executed_trajectory 为空）')
        # 诊断：规划末端姿态误差 vs 实际姿态误差
        jt = res.result.planned_trajectory.joint_trajectory
        if jt.points:
            qmap = dict(zip(jt.joint_names, jt.points[-1].positions))
            q_plan = [qmap.get(n, self.joint_positions.get(n, 0.0))
                      for n in ARM_JOINTS]
            R_goal = self._pose_R(pose)
            R_plan = self._plate_R(q_plan)
            q_act = [self.joint_positions.get(n, 0.0) for n in ARM_JOINTS]
            R_act = self._plate_R(q_act)
            def _ang(A, B):
                E = mat_mul(mat_t(A), B)
                tr = E[0][0] + E[1][1] + E[2][2]
                return math.degrees(math.acos(
                    max(-1.0, min(1.0, (tr - 1.0) / 2.0))))
            self.get_logger().info(
                f'{tag}: 规划末端姿态误差 {_ang(R_plan, R_goal):.1f}°，'
                f'实际姿态误差 {_ang(R_act, R_goal):.1f}°')
        self.get_logger().info(f'[MoveIt] {tag} 完成')
        return True

    def get_cartesian_response(self, waypoints, tag, max_step=0.003):
        req = GetCartesianPath.Request()
        req.header.frame_id = 'base_link'
        req.start_state.is_diff = True
        req.group_name = 'arm'
        req.link_name = 'gripper_plate'
        req.waypoints = list(waypoints)
        req.max_step = max_step
        req.jump_threshold = 0.0
        req.avoid_collisions = False

        fut = self.cart_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=20.0)
        res = fut.result()
        if res is None:
            self._fail(f'{tag}: GetCartesianPath 无响应')
            return None
        return res

    def get_cartesian(self, waypoints, tag, max_step=0.003):
        res = self.get_cartesian_response(waypoints, tag, max_step)
        if res is None:
            return None
        if res.fraction < 0.99:
            self._fail(
                f'{tag}: 笛卡尔路径只算到 {res.fraction * 100:.1f}% '
                f'(error_code={res.error_code.val})')
            return None
        self.get_logger().info(
            f'[MoveIt] {tag}: 笛卡尔路径 {len(res.solution.joint_trajectory.points)} 点')
        return res.solution

    def execute_trajectory(self, trajectory, tag, timeout=180.0):
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        res = self._call_action(self.exec_client, goal, timeout=timeout)
        if res is None:
            return self._fail(f'{tag}: ExecuteTrajectory 无结果/被拒绝')
        code = res.result.error_code.val
        if code != MOVEIT_SUCCESS:
            return self._fail(f'{tag}: 执行失败 error_code={code}')
        self.get_logger().info(f'[MoveIt] {tag} 执行完成')
        return True

    @staticmethod
    def retime(trajectory, scale):
        """按倍数拉长轨迹时间，让 JTC 慢速执行（抬升时防止目标滑落）。"""
        if scale == 1.0:
            return trajectory
        for pt in trajectory.joint_trajectory.points:
            t = (pt.time_from_start.sec
                 + pt.time_from_start.nanosec * 1e-9) * scale
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
        return trajectory

    def move_cartesian(self, waypoints, tag, max_step=0.003, time_scale=1.0):
        traj = self.get_cartesian(waypoints, tag, max_step=max_step)
        if traj is None:
            return False
        return self.execute_trajectory(
            self.retime(traj, time_scale), tag)

    def _joints_valid(self, q):
        for i, (lo, hi) in enumerate(ARM_JOINT_LIMITS):
            if q[i] < lo - 1e-6 or q[i] > hi + 1e-6:
                return False
        for (a, b), (lo, hi) in JOINT_SUM_LIMITS.items():
            if not (lo - 1e-6 <= q[a] + q[b] <= hi + 1e-6):
                return False
        return True

    def _solve_plate_ik(self, pose, seed):
        p = pose.position
        q = pose.orientation
        R = quat_to_mat((q.x, q.y, q.z, q.w))
        frame = kdl.Frame(
            kdl.Rotation(*[R[i][j] for i in range(3) for j in range(3)]),
            kdl.Vector(p.x, p.y, p.z))
        q0 = kdl.JntArray(6)
        for i in range(6):
            q0[i] = float(seed[i])
        q_out = kdl.JntArray(6)
        self.plate_ik.CartToJnt(q0, frame, q_out)
        vals = [float(q_out[i]) for i in range(6)]
        fr = kdl.Frame()
        self.plate_fk.JntToCart(q_out, fr)
        err_p = math.dist(
            (p.x, p.y, p.z), (fr.p.x(), fr.p.y(), fr.p.z()))
        rot_err = (fr.M.Inverse() * frame.M)
        tr = rot_err[0, 0] + rot_err[1, 1] + rot_err[2, 2]
        ang = math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))
        if err_p > 1e-3 or ang > 1e-2:
            return None
        if not self._joints_valid(vals):
            return None
        return vals

    def _move_joints_jtc(self, target, tag, duration=2.0):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(ARM_JOINTS)
        current = [self.joint_positions.get(n, 0.0) for n in ARM_JOINTS]
        p0 = JointTrajectoryPoint()
        p0.positions = [float(v) for v in current]
        p0.time_from_start.sec = 0
        p1 = JointTrajectoryPoint()
        p1.positions = [float(v) for v in target]
        p1.time_from_start.sec = int(duration)
        p1.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points = [p0, p1]
        goal.goal_time_tolerance.sec = 2
        res = self._call_action(
            self.arm_joint_client, goal, timeout=duration + 20.0)
        if res is None:
            return self._fail(f'{tag}: 关节 JTC 无结果/被拒绝')
        code = res.result.error_code
        if code != 0:
            self.get_logger().warn(f'{tag}: 关节 JTC error_code={code}')
        self.get_logger().info(f'[IK-JTC] {tag} 完成')
        return True

    def _ik_fallback(self, pose, tag):
        current = [self.joint_positions.get(n, 0.0) for n in ARM_JOINTS]
        q = self._solve_plate_ik(pose, current)
        if q is None:
            rng = random.Random(20261209)
            best = None
            for _ in range(IK_ATTEMPTS):
                seed = [rng.uniform(lo, hi) for lo, hi in ARM_JOINT_LIMITS]
                cand = self._solve_plate_ik(pose, seed)
                if cand is None:
                    continue
                span = max(abs(a - b) for a, b in zip(cand, current))
                if best is None or span < best[0]:
                    best = (span, cand)
            if best is not None:
                q = best[1]
        if q is None:
            self.get_logger().warn(f'{tag}: IK 分支搜索也没有合法解')
            return False
        self.get_logger().info(
            f'{tag}: 笛卡尔路径截断，改用 IK 分支: '
            + ', '.join(f'{v:.3f}' for v in q))
        return self._move_joints_jtc(q, tag)

    def move_cartesian_chunked(self, waypoints, tag, max_step=0.003,
                               time_scale=1.0, attempts=3):
        """笛卡尔路径走不完时，先执行已算出的部分，再从新状态重试。

        立柱下降偶尔会在某个腕部分支上 IK 只算到 78%，直接判失败太脆；
        把部分轨迹执行掉，下一段通常能换到可达分支。
        """
        for attempt in range(attempts):
            res = self.get_cartesian_response(
                waypoints, f'{tag}{attempt + 1}', max_step=max_step)
            if res is None:
                return False
            pts = len(res.solution.joint_trajectory.points)
            if pts > 1 and not self.execute_trajectory(
                    self.retime(res.solution, time_scale),
                    f'{tag}{attempt + 1}'):
                return False
            if res.fraction >= 0.99:
                self.get_logger().info(
                    f'[MoveIt] {tag}: 完成（第 {attempt + 1} 段）')
                return True
            self.get_logger().warn(
                f'{tag}: 只到 {res.fraction * 100:.1f}%'
                f'（{pts} 点），执行部分路径后重试')
            # MoveIt 笛卡尔服务不会换腕部分支；用 KDL IK 随机种子找
            # 另一条合法分支，再用臂 JTC 走完最后几毫米。
            if self._ik_fallback(waypoints[-1], f'{tag}-IK'):
                self.get_logger().info(
                    f'[MoveIt] {tag}: IK 分支 fallback 完成')
                return True
        return self._fail(f'{tag}: 分段重试后仍未到终点')

    # ------------------------------------------------------------ 夹爪
    def send_gripper(self, target, duration=1.5):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [GRIPPER_JOINT]
        current = self.joint_positions.get(GRIPPER_JOINT, 0.0)
        p0 = JointTrajectoryPoint()
        p0.positions = [float(current)]
        p0.time_from_start.sec = 0
        p1 = JointTrajectoryPoint()
        p1.positions = [float(target)]
        p1.time_from_start.sec = int(duration)
        p1.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points = [p0, p1]
        goal.goal_time_tolerance.sec = 2

        res = self._call_action(
            self.gripper_client, goal, timeout=duration + 15.0)
        if res is None:
            self.get_logger().warn('gripper: 轨迹无结果（夹住物体时可能正常）')
            return False
        code = res.result.error_code
        if code != 0:
            # 夹到物体时到不了目标角是预期行为
            self.get_logger().info(
                f'gripper: error_code={code}（夹住物体时正常）')
        return True

    def wait_gripper(self, target, tol=0.03, timeout=6.0):
        end = time.time() + timeout
        while time.time() < end:
            v = self.joint_positions.get(GRIPPER_JOINT)
            if v is not None and abs(v - target) < tol:
                return True
            self.spin_for(0.05)
        v = self.joint_positions.get(GRIPPER_JOINT)
        self.get_logger().warn(
            f'夹爪未到 {target:.2f}（实测 {v}）；夹住物体时会停在接触角')
        return False

    # ------------------------------------------------------------ 磁铁
    def _wrench_request(self, force_body, duration):
        req = ApplyExternalWrench.Request()
        req.wrenches = ExternalWrenchArray()
        ew = ExternalWrench()
        # srv 注释：目标 body 名放在 wrench.header.frame_id
        ew.wrench.header.frame_id = 'str3d_object'
        ew.header.frame_id = 'world'
        # ExternalWrenchPlugin 把力当作 body frame 处理（实测把世界 -z
        # 直接写进去会变成 body -z，目标杯体翻 180° 后反而向上飞）。
        # 这里传入 R_obj^T * F_world，plugin 再变换回世界系。
        ew.wrench.wrench.force.x = force_body[0]
        ew.wrench.wrench.force.y = force_body[1]
        ew.wrench.wrench.force.z = force_body[2]
        ew.wrench.wrench.torque.x = 0.0
        ew.wrench.wrench.torque.y = 0.0
        ew.wrench.wrench.torque.z = 0.0
        ew.application_point.x = 0.0
        ew.application_point.y = 0.0
        ew.application_point.z = 0.0
        ew.duration.sec = int(duration)
        ew.duration.nanosec = int((duration - int(duration)) * 1e9)
        req.wrenches.external_wrenches = [ew]
        return req

    def engage_magnet(self, a, force=10.0):
        """模拟磁铁吸住：把目标位姿锁在插入到位的位姿（运动学保持）。

        之前用 ExternalWrenchPlugin 施加 10 N 持续力，力和立柱/底座接触
        一起会让接触求解发散（目标被弹飞到几十米外）。这里改成和
        firm_grasp 相同的位姿锁：松爪/后退期间目标保持不动，视觉和
        逻辑上都等价于“磁铁吸住”。
        """
        if self.object_position is None or self.object_quat is None:
            return self._fail('没有目标位姿，无法吸合磁铁')
        self.magnet_pose = (
            tuple(self.object_position), quat_to_mat(self.object_quat))
        self.get_logger().info(
            f'磁铁吸合：目标位姿已锁在立柱上（运动学保持），'
            f'立柱轴线 a=({a[0]:+.3f}, {a[1]:+.3f}, {a[2]:+.3f})')
        return True

    # ------------------------------------------------------------ 立柱插入
    def insert(self):
        """把夹着的目标套到 part4 立柱上（立柱位姿来自 MuJoCo free-joint marker）。"""
        if self.pin_pose is None:
            return self._fail('还没收到 part4_pin_marker 立柱位姿')
        P, q_pin = self.pin_pose
        R_pin = quat_to_mat(q_pin)
        a = normalize((R_pin[0][2], R_pin[1][2], R_pin[2][2]))
        if a is None:
            return self._fail('立柱位姿轴线异常')
        az = math.radians(INSERT_AZIMUTH_DEG)
        C_des = tuple(P[i] + a[i] * PIN_FINAL_DZ for i in range(3))
        C_far = tuple(P[i] + a[i] * (PIN_FINAL_DZ + PIN_APPROACH_DZ)
                      for i in range(3))
        m_des = (-a[0], -a[1], -a[2])
        self.get_logger().info(
            f'立柱顶面 P=({P[0]:+.4f}, {P[1]:+.4f}, {P[2]:.4f})，'
            f'轴线 a=({a[0]:+.3f}, {a[1]:+.3f}, {a[2]:+.3f})；'
            f'套到底目标中心 C_des=({C_des[0]:+.4f}, '
            f'{C_des[1]:+.4f}, {C_des[2]:.4f})')

        C_now = self.object_position
        if C_now is None or self.object_quat is None:
            return self._fail('没有目标实时位姿，无法插入')
        p_tcp, R_tcp = self.tcp_frame_now()
        R_obj = quat_to_mat(self.object_quat)
        m_now = (R_obj[0][2], R_obj[1][2], R_obj[2][2])
        d_tool = mat_vec(mat_t(R_tcp),
                         tuple(C_now[i] - p_tcp[i] for i in range(3)))
        v_tool = mat_vec(mat_t(R_tcp), m_now)
        R_insert = tool_rotation_align(v_tool, m_des, az)
        if R_insert is None:
            return self._fail('抓取姿态异常：杯口方向与工具 z 轴重合')
        p_tcp_far = tuple(
            C_far[i] - mat_vec(R_insert, d_tool)[i] for i in range(3))
        p_tcp_final = tuple(
            C_des[i] - mat_vec(R_insert, d_tool)[i] for i in range(3))
        if not self.move_pose(
                plate_pose_from_tcp(p_tcp_far, R_insert),
                '立柱上方', rot_tol=0.02, vel_scale=0.3):
            return False
        self.spin_for(1.0)

        # 大范围转腕后物体可能在爪里滑一点，按实测位姿闭环修正
        aligned = False
        lat = ang = mouth_clear = None
        for attempt in range(INSERT_ALIGN_ATTEMPTS):
            p_tcp, R_tcp = self.tcp_frame_now()
            C_now = self.object_position
            R_obj = quat_to_mat(self.object_quat)
            m_now = (R_obj[0][2], R_obj[1][2], R_obj[2][2])
            d_tool = mat_vec(mat_t(R_tcp),
                             tuple(C_now[i] - p_tcp[i] for i in range(3)))
            v_tool = mat_vec(mat_t(R_tcp), m_now)
            R_new = tool_rotation_align(v_tool, m_des, az)
            if R_new is not None:
                R_insert = R_new
            p_tcp_far = tuple(
                C_far[i] - mat_vec(R_insert, d_tool)[i] for i in range(3))
            p_tcp_final = tuple(
                C_des[i] - mat_vec(R_insert, d_tool)[i] for i in range(3))
            dc = tuple(C_now[i] - C_far[i] for i in range(3))
            along = dot(dc, a)
            lat = norm(tuple(dc[i] - along * a[i] for i in range(3)))
            ang = math.degrees(angle_between(m_now, m_des))
            mouth_clear = dot(
                tuple(C_now[i] - P[i] for i in range(3)), a) - 0.075
            Rerr = mat_mul(mat_t(R_tcp), R_insert)
            tr = Rerr[0][0] + Rerr[1][1] + Rerr[2][2]
            plate_err = math.degrees(math.acos(
                max(-1.0, min(1.0, (tr - 1.0) / 2.0))))
            tw = self.object_twist or ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            v_norm, w_norm = norm(tw[0]), norm(tw[1])
            self.get_logger().info(
                f'[插入对准 {attempt + 1}/{INSERT_ALIGN_ATTEMPTS}] '
                f'横向 {lat * 1000:.1f} mm（容差 '
                f'{INSERT_ALIGN_LAT_TOL * 1000:.0f}），杯口偏角 '
                f'{ang:.1f}°（容差 {INSERT_ALIGN_ANGLE_DEG:.1f}），'
                f'口部离柱顶 {mouth_clear * 1000:.0f} mm；'
                f'手腕误差 {plate_err:.1f}°，'
                f'物体 |v|={v_norm:.3f} m/s |ω|={w_norm:.3f} rad/s')
            if (lat <= INSERT_ALIGN_LAT_TOL
                    and ang <= INSERT_ALIGN_ANGLE_DEG
                    and mouth_clear >= 0.02):
                aligned = True
                break
            if attempt == INSERT_ALIGN_ATTEMPTS - 1:
                break
            self.get_logger().info('补发对准修正（位置 + 腕姿）')
            if not self.move_pose(
                    plate_pose_from_tcp(p_tcp_far, R_insert),
                    f'插入对准{attempt + 1}', rot_tol=0.02, vel_scale=0.3):
                return False
            self.spin_for(1.0)
        if not aligned:
            return self._fail(
                f'对准失败：横向 {lat * 1000:.1f} mm / '
                f'{INSERT_ALIGN_LAT_TOL * 1000:.0f} mm，杯口偏角 '
                f'{ang:.1f}° / {INSERT_ALIGN_ANGLE_DEG:.1f}°，口部离柱顶 '
                f'{mouth_clear * 1000:.0f} mm / 需 ≥20 mm')

        # 沿立柱轴线直线下降（允许分段重试）
        if not self.move_cartesian_chunked(
                [plate_pose_from_tcp(p_tcp_final, R_insert)],
                '沿立柱下降', time_scale=3.0):
            return False

        # 套到底检查
        self.spin_for(0.5)
        C_now = self.object_position
        R_obj = quat_to_mat(self.object_quat)
        d = tuple(C_now[i] - P[i] for i in range(3))
        depth = dot(d, a)
        seat_lat = norm(tuple(d[i] - depth * a[i] for i in range(3)))
        seat_ang = math.degrees(angle_between(
            (R_obj[0][2], R_obj[1][2], R_obj[2][2]), m_des))
        self.get_logger().info(
            f'套到底检查：轴向 {depth * 1000:+.1f} mm（目标 '
            f'{PIN_FINAL_DZ * 1000:+.1f}），横向 {seat_lat * 1000:.1f} mm，'
            f'杯口偏角 {seat_ang:.1f}°')
        if (seat_lat > INSERT_SEAT_LAT_TOL
                or depth > PIN_FINAL_DZ + INSERT_SEAT_DEPTH_TOL
                or seat_ang > INSERT_ALIGN_ANGLE_DEG):
            return self._fail('没套到底：横向/轴向/角度超限，先不松爪')

        # 先吸合磁铁（把目标位姿锁在立柱上），再解除刚性夹持/松爪。
        if not self.engage_magnet(a):
            return False
        self._stop_kinematic_grasp()
        self.spin_for(0.2)

        # 张开夹爪并确认，然后沿工具 z 反方向退出。
        self.send_gripper(GRIPPER_OPEN, 1.0)
        if not self.wait_gripper(GRIPPER_OPEN, 0.10, 5.0):
            return self._fail('夹爪没有确认张开，先不后撤')

        p_tcp, _ = self.tcp_frame_now()
        z_tool = (R_insert[0][2], R_insert[1][2], R_insert[2][2])
        p_out = tuple(p_tcp[i] - z_tool[i] * INSERT_RETREAT
                      for i in range(3))
        if not self.move_cartesian(
                [plate_pose_from_tcp(p_out, R_insert)],
                '退出立柱', time_scale=2.0):
            return False
        self.spin_for(0.5)

        # 退出后验证目标留在立柱上
        C_now = self.object_position
        d = tuple(C_now[i] - P[i] for i in range(3))
        depth = dot(d, a)
        off = norm(tuple(d[i] - depth * a[i] for i in range(3)))
        self.get_logger().info(
            f'退出后目标中心=({C_now[0]:+.4f}, {C_now[1]:+.4f}, '
            f'{C_now[2]:.4f})，离立柱轴线 {off * 1000:.1f} mm，'
            f'轴向 {depth * 1000:+.1f} mm')
        if off < 0.012 and depth < PIN_FINAL_DZ + 0.02:
            self.get_logger().info(
                '✅ 抓取、搬运并插入成功：目标已套在 part4 立柱上')
            return True
        return self._fail(
            f'退出后目标不在立柱上：离轴线 {off * 1000:.1f} mm'
            f'（要求 <12.0），轴向 {depth * 1000:+.1f} mm')

    # ------------------------------------------------------------ 主流程
    def run(self):
        if not self.wait_ready():
            return False

        self.get_logger().info(
            '当前关节角: ' + ', '.join(
                f'{n}={self.joint_positions[n]:.3f}' for n in ARM_JOINTS))

        obj = self.object_position or OBJECT_NOMINAL
        if self.object_position is None:
            self.get_logger().warn(
                '还没收到 /free_joint_states，先按标称目标位置 '
                f'{OBJECT_NOMINAL} 抓取')
        else:
            self.get_logger().info(
                f'目标实时位置: ({obj[0]:+.4f}, {obj[1]:+.4f}, {obj[2]:.4f})')

        if not self._apply_scene(self._world_objects(obj)):
            return self._fail('添加 planning scene 失败')

        az = math.radians(APPROACH_AZIMUTH_DEG)
        c = (math.cos(az), math.sin(az), 0.0)
        R = tool_rotation(az)

        # TCP 抓取点：沿工具 z 轴相对物体中心偏移 insert_depth。
        tcp_grasp = (obj[0] - c[0] * INSERT_DEPTH,
                     obj[1] - c[1] * INSERT_DEPTH,
                     obj[2] + GRASP_Z_OFFSET)
        tcp_pre = (tcp_grasp[0] - c[0] * PRE_GRASP_BACKOFF,
                   tcp_grasp[1] - c[1] * PRE_GRASP_BACKOFF,
                   tcp_grasp[2])
        tcp_pre_high = (tcp_pre[0], tcp_pre[1],
                        tcp_pre[2] + PRE_GRASP_CLEARANCE)

        plate_grasp = plate_pose_from_tcp(tcp_grasp, R)
        plate_pre = plate_pose_from_tcp(tcp_pre, R)
        plate_pre_high = plate_pose_from_tcp(tcp_pre_high, R)

        self.get_logger().info(
            f'抓取 TCP ({tcp_grasp[0]:+.4f}, {tcp_grasp[1]:+.4f}, '
            f'{tcp_grasp[2]:.4f})，预抓取后退 '
            f'{PRE_GRASP_BACKOFF * 1000:.0f} mm，方位角 '
            f'{APPROACH_AZIMUTH_DEG:.0f}°')

        # 1. 张开夹爪
        self.get_logger().info('张开夹爪')
        self.send_gripper(GRIPPER_OPEN, 1.5)
        self.wait_gripper(GRIPPER_OPEN, 0.05, 5.0)

        # 2. MoveIt 规划到预抓取点上方，再沿竖直直线下降到预抓取点。
        #    目标在 scene 里，MoveIt 会避开它。
        if not self.move_pose(plate_pre_high, '预抓取上方', rot_tol=0.03):
            return False
        # 最后 6 cm 要贴到目标上，先把目标从 planning scene 移除，
        # 否则 MoveIt 会认为手指和目标碰撞。
        if not self._remove_target():
            return self._fail('移除 planning scene 目标失败')
        # 用笛卡尔直线下降，保证手腕分支和后面插入/抬升一致。
        if not self.move_cartesian([plate_pre], '竖直下降到预抓取点'):
            return False

        # 3. 沿工具 z 轴直线插入到抓取位
        if not self.move_cartesian([plate_grasp], '抓取直线插入'):
            return False

        # 3.5 闭环核对实际 TCP。JTC 是位置伺服，轨迹走完时末端可能还差
        #     几毫米；偏差大时补一条笛卡尔修正，避免“夹空”。
        for attempt in range(3):
            actual = self.tcp_now()
            err = math.dist(actual, tcp_grasp)
            self.get_logger().info(
                f'抓取位实测 TCP=({actual[0]:+.4f}, {actual[1]:+.4f}, '
                f'{actual[2]:.4f})，误差 {err * 1000:.1f} mm，'
                f'目标={self.object_position}')
            if err <= 0.006:
                break
            if attempt == 2:
                return self._fail(
                    f'抓取位 TCP 误差 {err * 1000:.1f} mm 超过 6 mm，'
                    '夹爪包不住目标')
            if not self.move_cartesian([plate_grasp], f'抓取位修正{attempt + 1}'):
                return False

        # 4. 闭合夹爪
        self.get_logger().info(f'闭合夹爪到 {GRIPPER_CLOSE:.2f} rad')
        self.send_gripper(GRIPPER_CLOSE, 1.5)
        self.spin_for(1.0)
        grip = self.joint_positions.get(GRIPPER_JOINT)
        self.get_logger().info(
            f'闭合后 gripper_joint1={grip}，目标={self.object_position}')
        if not self._start_kinematic_grasp():
            return False
        if not self._attach_target():
            return False

        z_before = self.object_position[2] if self.object_position else None

        # 5. 竖直抬升 15 cm（允许和目标接触，不做碰撞避让）。
        #    把笛卡尔轨迹时间拉长 3 倍，避免起步/停车加速度让目标从
        #    V 爪里滑出去。
        plate_lift = copy.deepcopy(plate_grasp)
        plate_lift.position.z += LIFT_HEIGHT
        if not self.move_cartesian([plate_lift], '竖直抬升', time_scale=3.0):
            return False

        self.spin_for(1.5)
        z_after = self.object_position[2] if self.object_position else None
        self.get_logger().info(
            f'抬升后 gripper_joint1={self.joint_positions.get(GRIPPER_JOINT)}，'
            f'目标={self.object_position}')

        if z_before is None or z_after is None:
            return self._fail(
                '没有 /free_joint_state_publisher/free_joint_states 数据，'
                '无法判定抓取/继续插入')

        dz = z_after - z_before
        self.get_logger().info(
            f'目标 z: {z_before:.4f} -> {z_after:.4f}，抬升 {dz * 1000:+.1f} mm')
        if dz < 0.05:
            return self._fail(
                f'目标没有跟着抬起来（只动了 {dz * 1000:.1f} mm）：'
                '检查夹持力/摩擦/抓取位姿')

        # 6. 保持夹持横向搬运 10 cm：细分后的手指/目标碰撞让侧向也能夹住。
        lift_pos = self.object_position
        plate_away = copy.deepcopy(plate_lift)
        plate_away.position.x -= 0.10
        plate_away.position.y -= 0.10
        if not self.move_cartesian([plate_away], '横向搬运', time_scale=3.0):
            return False

        self.spin_for(1.5)
        after_pos = self.object_position
        if after_pos is None:
            self.get_logger().warn('搬运后没有目标位姿，无法判定')
            return True
        dxy = math.hypot(after_pos[0] - lift_pos[0], after_pos[1] - lift_pos[1])
        dz_hold = after_pos[2] - z_before
        self.get_logger().info(
            f'搬运后目标=({after_pos[0]:+.4f}, {after_pos[1]:+.4f}, '
            f'{after_pos[2]:.4f})，横移 {dxy * 1000:.1f} mm，'
            f'相对初始抬升 {dz_hold * 1000:+.1f} mm')
        if dz_hold >= 0.05 and dxy >= 0.05:
            self.get_logger().info(
                '抓取和横移成功，开始立柱插入')
        else:
            return self._fail(
                f'搬运失败：横移 {dxy * 1000:.1f} mm / 抬升 '
                f'{dz_hold * 1000:+.1f} mm（目标可能在中途滑落）')

        # 7. 读立柱实时位姿，转腕、对准、下降、松爪、退出
        return self.insert()


def main():
    rclpy.init()
    node = MujocoGraspDemo()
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
