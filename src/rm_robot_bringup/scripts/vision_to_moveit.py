#!/usr/bin/python3
"""视觉位姿 -> MoveIt 位姿目标。

目标静止，所以这里只在“位姿稳定”后发一次目标；支持两种使用方式：

  1. 只发布 /vision/target_pose（send_moveit:=false），交给别的规划节点；
  2. 直接向 MoveIt 的 /move_action 发 MoveGroup 目标（send_moveit:=true），
     plan_only:=true 只规划，false 规划并执行。

稳定性判据：
  · 视觉状态匹配 status_prefix（例如 FoundationPose 的 "locked"）；
  · 最近 stable_samples 个位姿的平移/旋转偏差都在阈值内；
  · 位姿时间戳足够新；
  · 位姿突变会清空窗口。

坐标系：
  视觉位姿通常在 camera_color_optical_frame，先用 tf2 转到 base_frame，
  再按 orientation_mode / target_mode 生成目标 link 的位姿。

注意：本节点用系统 Python（/usr/bin/python3），不依赖 conda 视觉环境；
视觉节点可以继续在 foundationpose_ros 里跑。
"""

import math
import time
from collections import deque

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from geometry_msgs.msg import Pose, PoseStamped, Quaternion, Vector3
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    BoundingVolume, Constraints, MoveItErrorCodes, OrientationConstraint,
    PositionConstraint,
)
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros import Buffer, TransformListener

# 复用机械臂的夹爪姿态定义（tool z 朝下 / 水平侧夹）
from arm_kinematics import tool_down_rotation, tool_rotation


# ---------------------------------------------------------------- 数学工具
def quat_to_mat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat_to_quat(R):
    """3x3 旋转矩阵 -> Quaternion（w 非负）。"""
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2][1] - R[1][2]) / s
        y = (R[0][2] - R[2][0]) / s
        z = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        w = (R[2][1] - R[1][2]) / s
        x = 0.25 * s
        y = (R[0][1] + R[1][0]) / s
        z = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        w = (R[0][2] - R[2][0]) / s
        x = (R[0][1] + R[1][0]) / s
        y = 0.25 * s
        z = (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        w = (R[1][0] - R[0][1]) / s
        x = (R[0][2] + R[2][0]) / s
        y = (R[1][2] + R[2][1]) / s
        z = 0.25 * s
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return Quaternion(x=float(x), y=float(y), z=float(z), w=float(w))


def rpy_to_mat(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def mat_vec(A, v):
    return [sum(A[i][j] * v[j] for j in range(3)) for i in range(3)]


def quat_dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w


def quat_angle(a, b):
    return 2.0 * math.acos(min(1.0, abs(quat_dot(a, b))))


def pose_delta(a, b):
    """返回 (平移距离, 旋转角 rad)。"""
    dp = math.sqrt((a.pose.position.x - b.pose.position.x) ** 2
                   + (a.pose.position.y - b.pose.position.y) ** 2
                   + (a.pose.position.z - b.pose.position.z) ** 2)
    return dp, quat_angle(a.pose.orientation, b.pose.orientation)


def parse_floats(value, default):
    """接受 list、'1,2,3' 或 '[1,2,3]'，返回 float 列表。"""
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    text = str(value).strip().strip("[]")
    if not text:
        return [float(v) for v in default]
    return [float(v) for v in text.replace(";", ",").split(",") if v.strip()]


# ---------------------------------------------------------------- 节点
class VisionToMoveIt(Node):
    def __init__(self):
        super().__init__("vision_to_moveit")
        p = self.declare_parameter

        self.pose_topic = str(p("pose_topic", "/foundationpose/object_pose").value)
        self.status_topic = str(p("status_topic", "/foundationpose/status").value)
        # 逗号分隔的允许前缀，例如 "locked" 或 "initializing,tracking"
        self.status_prefixes = [
            s.strip() for s in str(p("status_prefix", "locked").value).split(",")
            if s.strip()]
        self.base_frame = str(p("base_frame", "base_link").value)
        self.target_topic = str(p("target_topic", "/vision/target_pose").value)

        # 稳定性
        self.stable_samples = int(p("stable_samples", 10).value)
        self.stable_pos_tol = float(p("stable_pos_tol", 0.003).value)
        self.stable_rot_tol_deg = float(p("stable_rot_tol_deg", 1.5).value)
        self.max_pose_age = float(p("max_pose_age", 0.5).value)
        self.jump_pos = float(p("jump_pos", 0.05).value)
        self.jump_rot_deg = float(p("jump_rot_deg", 15.0).value)

        # 目标位姿定义：object = 直接用物体位姿；tcp = 该位姿是 TCP，规划 link 需沿 -z 退回 tcp_offset
        self.target_mode = str(p("target_mode", "object").value).lower()
        self.tcp_offset = float(p("tcp_offset", 0.105).value)
        # object / tool_down / tool_horizontal / fixed
        self.orientation_mode = str(p("orientation_mode", "object").value).lower()
        self.azimuth_deg = float(p("azimuth_deg", -60.0).value)
        self.tool_down_close_dir = [
            float(v) for v in p("tool_down_close_dir", [0.0, 1.0, 0.0]).value]
        self.fixed_rpy = [float(v) for v in p(
            "fixed_rpy", [math.pi, 0.0, 0.0]).value]

        # 物体位姿之后的额外偏移（默认零）。支持 list 或 "x,y,z" 字符串，
        # 方便从 launch 直接传参。
        self.offset_xyz = parse_floats(
            p("offset_xyz", "0,0,0").value, [0.0, 0.0, 0.0])
        self.offset_rpy = parse_floats(
            p("offset_rpy", "0,0,0").value, [0.0, 0.0, 0.0])
        self.offset_frame = str(p("offset_frame", "base").value).lower()

        # MoveIt
        self.send_moveit = bool(p("send_moveit", True).value)
        self.plan_only = bool(p("plan_only", True).value)
        self.group_name = str(p("group_name", "arm").value)
        self.target_link = str(p("target_link", "gripper_plate").value)
        self.position_tolerance = float(p("position_tolerance", 0.005).value)
        self.orientation_tolerance_deg = float(
            p("orientation_tolerance_deg", 3.0).value)
        self.max_velocity_scaling = float(p("max_velocity_scaling", 0.3).value)
        self.max_acceleration_scaling = float(
            p("max_acceleration_scaling", 0.3).value)
        self.allowed_planning_time = float(p("allowed_planning_time", 5.0).value)
        self.num_planning_attempts = int(p("num_planning_attempts", 10).value)
        self.ws_min = [float(v) for v in p(
            "workspace_min", [-1.0, -1.0, -0.2]).value]
        self.ws_max = [float(v) for v in p(
            "workspace_max", [1.0, 1.0, 1.5]).value]
        self.retarget_pos = float(p("retarget_pos", 0.02).value)
        self.retarget_rot_deg = float(p("retarget_rot_deg", 10.0).value)
        self.retry_cooldown = float(p("retry_cooldown", 2.0).value)
        self.goal_timeout = float(p("goal_timeout", 30.0).value)

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.samples = deque(maxlen=max(2, self.stable_samples))
        self.status = ""
        self.status_ok = not self.status_prefixes
        self.last_target = None
        self.sent_pose = None
        self.last_attempt = 0.0
        self.last_warn = 0.0
        # 用墙钟记录“最近一帧视觉数据”的时刻，避免相机时间戳和仿真 /clock
        # 混用时误判过期（目标静止，不需要按 header 严格对齐）。
        self.last_pose_wall = 0.0

        self.create_subscription(PoseStamped, self.pose_topic, self._pose_cb, 10)
        if self.status_topic:
            self.create_subscription(String, self.status_topic, self._status_cb, 10)

        qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.target_pub = self.create_publisher(PoseStamped, self.target_topic, qos)
        self.create_service(Trigger, "~/reset", self._reset_cb)
        self.move_client = ActionClient(self, MoveGroup, "/move_action")

        self.get_logger().info(
            f"视觉->MoveIt：pose={self.pose_topic} status={self.status_topic or '-'} "
            f"base={self.base_frame} target_link={self.target_link} "
            f"send_moveit={self.send_moveit} plan_only={self.plan_only}")

    # ------------------------------------------------------------ 回调
    def _status_cb(self, msg):
        self.status = msg.data
        self.status_ok = (
            not self.status_prefixes
            or any(msg.data.startswith(s) for s in self.status_prefixes))
        if not self.status_ok:
            self.samples.clear()

    def _pose_cb(self, msg):
        if not self.status_ok:
            return
        if not msg.header.frame_id:
            return
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, msg.header.frame_id, Time(),
                timeout=Duration(seconds=0.1))
        except Exception as exc:  # noqa: BLE001
            self._warn_throttle(
                f"等待 TF {self.base_frame} <- {msg.header.frame_id}: {exc}")
            return

        ps = do_transform_pose_stamped(msg, tf)
        ps.header.frame_id = self.base_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        self.last_pose_wall = time.monotonic()

        if self.samples:
            dp, da = pose_delta(self.samples[-1], ps)
            if dp > self.jump_pos or da > math.radians(self.jump_rot_deg):
                self.samples.clear()
        self.samples.append(ps)

    def _warn_throttle(self, text):
        now = time.monotonic()
        if now - self.last_warn > 2.0:
            self.last_warn = now
            self.get_logger().warn(text)

    # ------------------------------------------------------------ 稳定性
    def _stable_pose(self):
        if len(self.samples) < self.stable_samples:
            return None
        poses = list(self.samples)

        n = float(len(poses))
        mx = sum(p.pose.position.x for p in poses) / n
        my = sum(p.pose.position.y for p in poses) / n
        mz = sum(p.pose.position.z for p in poses) / n

        q0 = poses[0].pose.orientation
        qs = []
        for p in poses:
            q = p.pose.orientation
            if quat_dot(q, q0) < 0.0:
                q = Quaternion(x=-q.x, y=-q.y, z=-q.z, w=-q.w)
            qs.append(q)
        qx = sum(q.x for q in qs) / n
        qy = sum(q.y for q in qs) / n
        qz = sum(q.z for q in qs) / n
        qw = sum(q.w for q in qs) / n
        qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
        qm = Quaternion(x=qx / qn, y=qy / qn, z=qz / qn, w=qw / qn)

        max_dp = 0.0
        max_da = 0.0
        for p in poses:
            dp = math.sqrt((p.pose.position.x - mx) ** 2
                           + (p.pose.position.y - my) ** 2
                           + (p.pose.position.z - mz) ** 2)
            max_dp = max(max_dp, dp)
            max_da = max(max_da, quat_angle(p.pose.orientation, qm))

        if max_dp > self.stable_pos_tol \
                or max_da > math.radians(self.stable_rot_tol_deg):
            return None

        out = PoseStamped()
        out.header.frame_id = self.base_frame
        out.header.stamp = self.get_clock().now().to_msg()
        out.pose.position.x = mx
        out.pose.position.y = my
        out.pose.position.z = mz
        out.pose.orientation = qm
        return out

    # ------------------------------------------------------------ 目标位姿
    def _make_target(self, obj):
        R_obj = quat_to_mat(obj.pose.orientation)
        mode = self.orientation_mode

        if mode == "object":
            R = R_obj
        elif mode == "tool_down":
            R = tool_down_rotation(tuple(self.tool_down_close_dir))
        elif mode == "tool_horizontal":
            R = tool_rotation(math.radians(self.azimuth_deg))
        elif mode == "fixed":
            R = rpy_to_mat(*self.fixed_rpy)
        else:
            self.get_logger().warn(
                f"未知 orientation_mode={mode!r}，退回 object")
            R = R_obj

        # 额外工具系旋转
        if any(abs(v) > 1e-9 for v in self.offset_rpy):
            R = mat_mul(R, rpy_to_mat(*self.offset_rpy))

        off = list(self.offset_xyz)
        if self.offset_frame == "object":
            off = mat_vec(R_obj, off)
        pos = [obj.pose.position.x + off[0],
               obj.pose.position.y + off[1],
               obj.pose.position.z + off[2]]

        # 如果给的是 TCP 目标，把规划 link 沿工具 -z 退回 tcp_offset
        if self.target_mode == "tcp":
            z_tool = [R[i][2] for i in range(3)]
            pos = [pos[i] - z_tool[i] * self.tcp_offset for i in range(3)]

        out = PoseStamped()
        out.header.frame_id = self.base_frame
        out.header.stamp = self.get_clock().now().to_msg()
        out.pose.position.x, out.pose.position.y, out.pose.position.z = pos
        out.pose.orientation = mat_to_quat(R)
        return out

    def _changed(self, a, b):
        dp, da = pose_delta(a, b)
        return dp > self.retarget_pos or da > math.radians(self.retarget_rot_deg)

    # ------------------------------------------------------------ 主循环
    def maybe_send(self):
        if self.last_pose_wall <= 0.0 \
                or time.monotonic() - self.last_pose_wall > self.max_pose_age:
            self.samples.clear()
            return
        target = self._stable_pose()
        if target is None:
            return
        target = self._make_target(target)

        if self.last_target is None or self._changed(self.last_target, target):
            self.target_pub.publish(target)
            self.last_target = target
            p, q = target.pose.position, target.pose.orientation
            self.get_logger().info(
                f"稳定目标位姿：({p.x:+.4f}, {p.y:+.4f}, {p.z:+.4f}) "
                f"q=({q.x:+.3f}, {q.y:+.3f}, {q.z:+.3f}, {q.w:+.3f})")

        if not self.send_moveit:
            if self.sent_pose is None:
                self.sent_pose = target
            return
        if self.sent_pose is not None and not self._changed(self.sent_pose, target):
            return
        if time.monotonic() - self.last_attempt < self.retry_cooldown:
            return
        self.last_attempt = time.monotonic()

        if self._send_moveit(target):
            self.sent_pose = target

    # ------------------------------------------------------------ MoveIt
    def _build_goal(self, target):
        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = self.group_name
        req.num_planning_attempts = self.num_planning_attempts
        req.allowed_planning_time = self.allowed_planning_time
        req.max_velocity_scaling_factor = self.max_velocity_scaling
        req.max_acceleration_scaling_factor = self.max_acceleration_scaling
        req.workspace_parameters.header.frame_id = self.base_frame
        req.workspace_parameters.min_corner = Vector3(
            x=self.ws_min[0], y=self.ws_min[1], z=self.ws_min[2])
        req.workspace_parameters.max_corner = Vector3(
            x=self.ws_max[0], y=self.ws_max[1], z=self.ws_max[2])

        c = Constraints()

        pc = PositionConstraint()
        pc.header.frame_id = self.base_frame
        pc.header.stamp = target.header.stamp
        pc.link_name = self.target_link
        pc.target_point_offset = Vector3(x=0.0, y=0.0, z=0.0)
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [float(self.position_tolerance)]
        region_pose = Pose()
        region_pose.position = target.pose.position
        region_pose.orientation.w = 1.0
        region = BoundingVolume()
        region.primitives = [sphere]
        region.primitive_poses = [region_pose]
        pc.constraint_region = region
        pc.weight = 1.0

        oc = OrientationConstraint()
        oc.header.frame_id = self.base_frame
        oc.header.stamp = target.header.stamp
        oc.link_name = self.target_link
        oc.orientation = target.pose.orientation
        tol = math.radians(self.orientation_tolerance_deg)
        oc.absolute_x_axis_tolerance = tol
        oc.absolute_y_axis_tolerance = tol
        oc.absolute_z_axis_tolerance = tol
        oc.weight = 1.0

        c.position_constraints = [pc]
        c.orientation_constraints = [oc]
        req.goal_constraints = [c]
        goal.planning_options.plan_only = self.plan_only
        goal.planning_options.look_around = False
        goal.planning_options.replan = False
        return goal

    def _send_moveit(self, target):
        if not self.move_client.server_is_ready():
            if not self.move_client.wait_for_server(timeout_sec=0.0):
                self._warn_throttle("MoveIt /move_action 还没就绪")
                return False

        goal = self._build_goal(target)
        fut = self.move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        handle = fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("MoveIt 拒绝了目标")
            return False

        res_fut = handle.get_result_async()
        timeout = self.goal_timeout if not self.plan_only else \
            max(10.0, self.allowed_planning_time + 10.0)
        rclpy.spin_until_future_complete(self, res_fut, timeout_sec=timeout)
        res = res_fut.result()
        if res is None:
            self.get_logger().error("MoveIt 目标超时")
            return False

        code = res.result.error_code.val
        ok = code == MoveItErrorCodes.SUCCESS
        npts = len(res.result.planned_trajectory.joint_trajectory.points)
        self.get_logger().info(
            f"MoveIt {'规划成功' if ok else '失败'}：code={code}，"
            f"planning_time={res.result.planning_time:.2f}s，"
            f"轨迹点={npts}，executed={not self.plan_only}")
        return ok

    def _reset_cb(self, request, response):
        self.samples.clear()
        self.last_target = None
        self.sent_pose = None
        response.success = True
        response.message = "reset"
        return response


def main():
    rclpy.init()
    node = VisionToMoveIt()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            node.maybe_send()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
