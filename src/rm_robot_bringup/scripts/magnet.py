#!/usr/bin/python3
"""磁铁吸力：插销顶面 ↔ 目标内腔顶部，模拟 10 N 吸引力。

为什么需要：
  工装倾斜到水平线以下时，目标套在插销上会被重力拉下来（目标约 400 g，
  约 4 N）。在销顶和目标内腔顶部各装一块磁铁后，只要目标套到位，吸力
  （默认 10 N）就能把目标按住，销朝下也掉不下来。

实现：
  Gazebo Fortress 自带 ApplyLinkWrench 系统（已加在 world 的 plugin 里），
  它在 /world/<world>/wrench/persistent 上接收“持续外力”
  （ignition.msgs.EntityWrench），每个物理步都生效，直到收到
  /world/<world>/wrench/clear（ignition.msgs.Entity）清除。
  本节点用 Gazebo 真值位姿（/world/<world>/pose/info）判断目标是否吸合：

      深度 = (C - P)·a        C 目标中心，P 销顶，a 销轴线朝上
      横向 = |(C-P) - 深度·a|
      偏角 = 口部方向 m 与 -a 的夹角

  横向 < 2 cm、深度 < 1 cm（且 > -6 cm）、偏角 < 25° 时吸合，发一条沿
  -a 的 10 N 持续力；离开吸合区就发清除消息。

为什么用子进程调用 ign topic：
  ros_gz_bridge 没有 ignition.msgs.EntityWrench 的映射，Python 也没有
  ignition.transport 绑定。但持续力只要在“吸合/断开”状态切换时发一次，
  不需要每帧更新，开销可以忽略。

参数：
  force            吸力大小 N（默认 10.0）
  engage_lateral   吸合横向容差 m（默认 0.02）
  engage_depth_max 吸合深度上限 m（默认 0.01；负值表示套得更深）
  engage_depth_min 低于这个深度视为脱离（默认 -0.06）
  engage_angle_deg 口部方向与 -a 的夹角容差（默认 25°）
"""

import math
import subprocess

import rclpy
from rclpy.node import Node
from tf2_msgs.msg import TFMessage


def quat_to_mat(q):
    """四元数 (x, y, z, w) -> 3x3 旋转矩阵（行优先嵌套列表）。"""
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-9:
        return None
    return (v[0] / n, v[1] / n, v[2] / n)


class Magnet(Node):
    def __init__(self):
        super().__init__('magnet')

        self.declare_parameter('world', 'rm_robot_world')
        self.declare_parameter('pose_topic', '/world/rm_robot_world/pose/info')
        self.declare_parameter('cup_model', 'str3d_object')
        self.declare_parameter('fixture_model', 'part4_object')
        # 销顶面中心在工装局部坐标下的位置（与 fixture_pose.py 一致）
        self.declare_parameter('pin_offset_x', 0.0)
        self.declare_parameter('pin_offset_y', 0.0035)
        self.declare_parameter('pin_offset_z', 0.0565)
        self.declare_parameter('force', 10.0)
        self.declare_parameter('engage_lateral', 0.02)
        self.declare_parameter('engage_depth_max', 0.01)
        self.declare_parameter('engage_depth_min', -0.06)
        self.declare_parameter('engage_angle_deg', 25.0)
        self.declare_parameter('rate', 10.0)

        self.world = self.get_parameter('world').value
        self.cup_model = self.get_parameter('cup_model').value
        self.fixture_model = self.get_parameter('fixture_model').value
        self.pin_offset = (self.get_parameter('pin_offset_x').value,
                           self.get_parameter('pin_offset_y').value,
                           self.get_parameter('pin_offset_z').value)
        self.force_value = abs(float(self.get_parameter('force').value))
        self.lat_tol = float(self.get_parameter('engage_lateral').value)
        self.depth_max = float(self.get_parameter('engage_depth_max').value)
        self.depth_min = float(self.get_parameter('engage_depth_min').value)
        self.ang_tol = float(self.get_parameter('engage_angle_deg').value)
        rate = max(1.0, float(self.get_parameter('rate').value))

        self.cup = None          # ((x, y, z), (qx, qy, qz, qw)) 世界系
        self.fixture = None
        self.engaged = False
        self._last_P = None
        self._last_a = None
        self._last_force = None

        self.create_subscription(
            TFMessage, self.get_parameter('pose_topic').value, self._pose_cb, 10)
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            f'磁铁节点就绪：吸力 {self.force_value:.1f} N，'
            f'吸合区 横向≤{self.lat_tol * 1000:.0f} mm、'
            f'深度≤{self.depth_max * 1000:.0f} mm、'
            f'偏角≤{self.ang_tol:.0f}°')

    # ------------------------------------------------------------- 回调
    def _pose_cb(self, msg):
        for tr in msg.transforms:
            name = tr.child_frame_id.lstrip('/')
            if name != self.cup_model and name != self.fixture_model:
                continue
            t = tr.transform.translation
            r = tr.transform.rotation
            pose = ((t.x, t.y, t.z), (r.x, r.y, r.z, r.w))
            if name == self.cup_model:
                self.cup = pose
            else:
                self.fixture = pose

    # ------------------------------------------------------------- 逻辑
    def _refresh_params(self):
        """每周期重读一次，运行时 ros2 param set /magnet force 8.0 立即生效。"""
        self.force_value = abs(float(self.get_parameter('force').value))
        self.lat_tol = float(self.get_parameter('engage_lateral').value)
        self.depth_max = float(self.get_parameter('engage_depth_max').value)
        self.depth_min = float(self.get_parameter('engage_depth_min').value)
        self.ang_tol = float(self.get_parameter('engage_angle_deg').value)

    def _tick(self):
        if self.cup is None or self.fixture is None:
            return
        self._refresh_params()
        (p_f, q_f) = self.fixture
        R_f = quat_to_mat(q_f)
        P = tuple(p_f[i] + sum(R_f[i][j] * self.pin_offset[j]
                               for j in range(3)) for i in range(3))
        a = unit((R_f[0][2], R_f[1][2], R_f[2][2]))
        if a is None:
            return

        (C, q_c) = self.cup
        R_c = quat_to_mat(q_c)
        m = unit((R_c[0][2], R_c[1][2], R_c[2][2]))
        if m is None:
            return

        d = tuple(C[i] - P[i] for i in range(3))
        depth = sum(d[i] * a[i] for i in range(3))
        lat = math.sqrt(max(0.0, sum(c * c for c in d) - depth * depth))
        cosang = sum(m[i] * (-a[i]) for i in range(3))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))

        engaged = (lat <= self.lat_tol and depth <= self.depth_max
                   and depth >= self.depth_min and ang <= self.ang_tol)
        if engaged:
            force = tuple(-self.force_value * a[i] for i in range(3))
            force_changed = (self._last_force is None
                             or abs(self.force_value - self._last_force) > 0.01)
            if not self.engaged or self._force_stale(P, a) or force_changed:
                ok = self._set_force(force)
                if ok:
                    self.get_logger().info(
                        f'磁铁吸合：{self.force_value:.1f} N，力 '
                        f'({force[0]:+.1f}, {force[1]:+.1f}, {force[2]:+.1f}) N，'
                        f'深度 {depth * 1000:+.1f} mm，横向 {lat * 1000:.1f} mm，'
                        f'偏角 {ang:.1f}°')
                    self._last_P, self._last_a = P, a
                    self._last_force = self.force_value
            self.engaged = True
        else:
            if self.engaged:
                self._clear()
                self.get_logger().info(
                    f'磁铁断开：已清除持续吸力（深度 {depth * 1000:+.1f} mm，'
                    f'横向 {lat * 1000:.1f} mm，偏角 {ang:.1f}°）')
            self.engaged = False

    def _force_stale(self, P, a):
        """工装被挪动/转动后，持续力的方向要跟着更新。"""
        if self._last_P is None or self._last_a is None:
            return True
        if math.dist(P, self._last_P) > 0.005:
            return True
        cosang = sum(a[i] * self._last_a[i] for i in range(3))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosang)))) > 2.0

    # ------------------------------------------------------------- 发送
    def _set_force(self, force):
        text = ("entity: {name: '%s', type: MODEL}, "
                "wrench: {force: {x: %.4f, y: %.4f, z: %.4f}}"
                % (self.cup_model, force[0], force[1], force[2]))
        return self._publish(f'/world/{self.world}/wrench/persistent',
                             'ignition.msgs.EntityWrench', text)

    def _clear(self):
        self._publish(f'/world/{self.world}/wrench/clear',
                      'ignition.msgs.Entity',
                      "name: '%s', type: MODEL" % self.cup_model)
        self._last_P = None
        self._last_a = None
        self._last_force = None

    def _publish(self, topic, msg_type, text):
        cmd = ['ign', 'topic', '-t', topic, '-m', msg_type, '-p', text]
        try:
            res = subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                timeout=5.0, text=True)
        except Exception as exc:
            self.get_logger().error(f'调用 ign topic 失败：{exc}')
            return False
        if res.returncode != 0:
            self.get_logger().warn(
                f'ign topic 返回 {res.returncode}：{res.stderr.strip()[:200]}')
            return False
        return True


def main():
    rclpy.init()
    node = Magnet()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 节点退出时清掉持续力，避免下次启动时杯子被残留力拉着
        if node.engaged:
            node._clear()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass    # rclpy 的 Ctrl+C 处理可能已经关过 context


if __name__ == '__main__':
    main()
