#!/usr/bin/python3
"""定时发布 part4 插销工装相对机械臂的位姿，供插入路径规划使用。

为什么需要这个节点：
  插入流程要用立柱的位置和高度来规划"摆到哪上方、下降到多高"。
  以前这些写死在参数里（insert_x / insert_y / insert_z），工装一旦
  被挪动或者转个角度，规划出来的路径就整个偏了。这里把 Gazebo 里
  工装的真实位姿定时转成"相对机械臂基座（base_link）"的坐标发布出来，
  插入节点直接订阅，不用再猜。

数据来源：
  Gazebo 里所有实体的世界位姿 -> ros_gz_bridge 桥接成
  /world/rm_robot_world/pose/info (tf2_msgs/TFMessage)。
  每个 TransformStamped 的 child_frame_id 是实体名（模型是
  "part4_object"、"rm_robot"，链接是 "base_link"、"link1" 这种裸名）。
  模型名是唯一的，所以这里只按模型名取，避免和链接名撞车。

发布（均为 geometry_msgs/PoseStamped，frame_id = base_link）：
  /fixture_pose     工装模型原点（包围盒中心）相对机械臂的位姿
  /fixture_pin_top  立柱顶面中心点的位姿；姿态的 z 轴 = 立柱轴线方向
                    （朝上）。插入时沿它的 -z 方向往下套。

相对位姿的算法：
  两个模型在世界系下的位姿 (p_f, q_f)、(p_r, q_r)，
  相对机械臂基座就是 p_rel = R_r^T (p_f - p_r)，q_rel = q_r^{-1} ⊗ q_f。
  这样机械臂被搬动、旋转过，结果依然正确。
"""

import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from tf2_msgs.msg import TFMessage


# ---------------------------------------------------------------- 四元数工具
def quat_conj(q):
    x, y, z, w = q
    return (-x, -y, -z, w)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_rotate(q, v):
    """用单位四元数 q 旋转向量 v（q v q* 的展开式）。"""
    x, y, z, w = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def quat_normalize(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


class FixturePose(Node):
    def __init__(self):
        super().__init__('fixture_pose')

        self.declare_parameter('fixture_model', 'part4_object')
        self.declare_parameter('robot_model', 'rm_robot')
        self.declare_parameter('pose_topic', '/world/rm_robot_world/pose/info')
        self.declare_parameter('rate', 10.0)          # 发布频率（Hz）
        # 立柱顶面中心在工装模型局部坐标里的位置。来源见
        # models/part4_object/model.sdf 的注释：模型原点 = 包围盒中心，
        # 立柱轴线在 local (x=0, y=+0.0035)，柱顶在 local z=+0.0565。
        self.declare_parameter('pin_offset_x', 0.0)
        self.declare_parameter('pin_offset_y', 0.0035)
        self.declare_parameter('pin_offset_z', 0.0565)

        self.fixture_model = self.get_parameter('fixture_model').value
        self.robot_model = self.get_parameter('robot_model').value
        self.pin_offset = (
            self.get_parameter('pin_offset_x').value,
            self.get_parameter('pin_offset_y').value,
            self.get_parameter('pin_offset_z').value,
        )
        rate = max(1.0, float(self.get_parameter('rate').value))

        # 世界系下的最新位姿：(p, q)，p 是三元组，q 是 (x, y, z, w)
        self.fixture_world = None
        self.robot_world = None
        self._last_log = None

        self.create_subscription(
            TFMessage, self.get_parameter('pose_topic').value,
            self._pose_cb, 10)
        self.pose_pub = self.create_publisher(PoseStamped, 'fixture_pose', 10)
        self.pin_pub = self.create_publisher(PoseStamped, 'fixture_pin_top', 10)
        self.create_timer(1.0 / rate, self._publish)

    # ------------------------------------------------------------- 回调
    def _pose_cb(self, msg):
        """一条 Pose_V 里带所有实体的位姿，每帧都整包刷新一次。"""
        for tr in msg.transforms:
            name = tr.child_frame_id.lstrip('/')
            if name != self.fixture_model and name != self.robot_model:
                continue
            t = tr.transform.translation
            r = tr.transform.rotation
            pose = ((t.x, t.y, t.z), quat_normalize((r.x, r.y, r.z, r.w)))
            if name == self.fixture_model:
                self.fixture_world = pose
            else:
                self.robot_world = pose

    # ------------------------------------------------------------- 发布
    def _relative(self):
        """工装相对机械臂基座的位姿 (p_rel, q_rel)。"""
        (pf, qf) = self.fixture_world
        (pr, qr) = self.robot_world
        d = (pf[0] - pr[0], pf[1] - pr[1], pf[2] - pr[2])
        p_rel = quat_rotate(quat_conj(qr), d)
        q_rel = quat_mul(quat_conj(qr), qf)
        return p_rel, q_rel

    def _publish(self):
        if self.fixture_world is None or self.robot_world is None:
            return
        p_rel, q_rel = self._relative()
        stamp = self.get_clock().now().to_msg()

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = 'base_link'
        pose_msg.pose.position.x, pose_msg.pose.position.y, \
            pose_msg.pose.position.z = p_rel
        pose_msg.pose.orientation.x, pose_msg.pose.orientation.y, \
            pose_msg.pose.orientation.z, pose_msg.pose.orientation.w = q_rel
        self.pose_pub.publish(pose_msg)

        # 立柱顶面中心：模型局部点经 q_rel 旋转后平移到基座系
        d_pin = quat_rotate(q_rel, self.pin_offset)
        pin_pos = (p_rel[0] + d_pin[0],
                   p_rel[1] + d_pin[1],
                   p_rel[2] + d_pin[2])
        pin_msg = PoseStamped()
        pin_msg.header.stamp = stamp
        pin_msg.header.frame_id = 'base_link'
        pin_msg.pose.position.x, pin_msg.pose.position.y, \
            pin_msg.pose.position.z = pin_pos
        pin_msg.pose.orientation.x, pin_msg.pose.orientation.y, \
            pin_msg.pose.orientation.z, pin_msg.pose.orientation.w = q_rel
        self.pin_pub.publish(pin_msg)

        # 位姿变化超过 2 mm 或 1° 才打日志，避免 10 Hz 刷屏
        axis = quat_rotate(q_rel, (0.0, 0.0, 1.0))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, axis[2]))))
        if self._last_log is None or \
                math.dist(pin_pos, self._last_log[0]) > 0.002 or \
                abs(tilt - self._last_log[1]) > 1.0:
            self.get_logger().info(
                f'工装相对 base_link：原点 ({p_rel[0]:+.3f}, {p_rel[1]:+.3f}, '
                f'{p_rel[2]:.3f})，立柱顶面中心 ({pin_pos[0]:+.3f}, '
                f'{pin_pos[1]:+.3f}, {pin_pos[2]:.4f})，轴线倾角 {tilt:.1f}°')
            self._last_log = (pin_pos, tilt)


def main():
    rclpy.init()
    node = FixturePose()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
