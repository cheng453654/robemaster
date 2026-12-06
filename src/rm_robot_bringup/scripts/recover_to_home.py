#!/usr/bin/python3
"""把机械臂从越限/任意状态低速拉回标准初始位姿，不经过 MoveIt 规划。

对应固件 ec_traj.c 的处理思路：
  - 起点已经在软限位之外时，允许从越界位置平滑回到合法区；
  - 目标点必须是合法位姿；
  - 这里直接给 arm_controller 发 FollowJointTrajectory，绕过 MoveIt 的
    start-state bounds 检查。

服务（std_srvs/Trigger）：
  /recover_to_home

默认只在实际状态超出标准单轴限位或 joint2+joint3 联合限位时动作；
设置 only_if_outside:=false 则无论当前在哪都回初始位姿。

服务回调只负责登记任务，真正的轨迹在主循环里同步执行，避免在
executor 回调里再 spin 同一个节点导致 executor 冲突。
"""

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from control_msgs.action import FollowJointTrajectory
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

from arm_kinematics import ARM_JOINTS, joints_within_limits


class RecoverToHome(Node):
    def __init__(self):
        super().__init__('recover_to_home')
        p = self.declare_parameter
        self.duration = float(p('duration', 10.0).value)
        self.only_if_outside = bool(p('only_if_outside', True).value)
        self.timeout = float(p('timeout', 30.0).value)

        # 标准初始位姿（和 moveit_launcher/initial_positions.yaml 一致）：
        # 上臂竖直、肘部前折约 90°、腕部下折约 90°，joint2+joint3=-1.70。
        self.home = [
            float(p('home_joint1', 0.0).value),
            float(p('home_joint2', 0.0).value),
            float(p('home_joint3', -1.70).value),
            float(p('home_joint4', 0.0).value),
            float(p('home_joint5', 1.5707963).value),
            float(p('home_joint6', 0.0).value),
        ]
        self.names = [j[0] for j in ARM_JOINTS]

        self.positions = {}
        self._pending = False
        self.create_subscription(JointState, '/joint_states', self._joint_cb, 10)
        self.arm_client = ActionClient(
            self, FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory')
        self.status_pub = self.create_publisher(String, '/task_status', 10)
        self.create_service(Trigger, '/recover_to_home', self._recover_cb)

        self.get_logger().info(
            f'recover_to_home ready; home={[round(v, 4) for v in self.home]}, '
            f'only_if_outside={self.only_if_outside}')

    def _joint_cb(self, msg):
        for n, v in zip(msg.name, msg.position):
            self.positions[n] = float(v)

    def _current(self):
        if not all(n in self.positions for n in self.names):
            return None
        return [self.positions[n] for n in self.names]

    def _status(self, text):
        self.status_pub.publish(String(data=text))
        self.get_logger().info(text)

    def _recover_cb(self, request, response):
        current = self._current()
        if current is None:
            response.success = False
            response.message = '还没有完整的 /joint_states'
            return response
        if self._pending:
            response.success = False
            response.message = '已有恢复任务在执行'
            return response
        if self.only_if_outside and joints_within_limits(current):
            response.success = True
            response.message = '当前已在限位内，不需要恢复'
            return response
        if not joints_within_limits(self.home):
            response.success = False
            response.message = 'home 位姿本身超出限位，请检查参数'
            return response

        self._pending = True
        response.success = True
        response.message = '已收到，开始低速恢复'
        return response

    def _send_trajectory(self, current):
        if not self.arm_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error('arm_controller action server 不可用')
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.names)
        goal.goal_time_tolerance.sec = 2

        n = 20
        for k in range(1, n + 1):
            u = k / n
            s = 3.0 * u * u - 2.0 * u * u * u
            pt = JointTrajectoryPoint()
            pt.positions = [
                current[i] + s * (self.home[i] - current[i])
                for i in range(len(self.names))
            ]
            t = self.duration * u
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            goal.trajectory.points.append(pt)

        send_fut = self.arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_fut, timeout_sec=5.0)
        handle = send_fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().error('恢复轨迹被 arm_controller 拒绝')
            return False

        result_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result_fut, timeout_sec=self.duration + self.timeout)
        res = result_fut.result()
        if res is None:
            self.get_logger().error('恢复轨迹执行超时')
            return False
        self.get_logger().info(f'恢复轨迹结束，error_code={res.result.error_code}')
        return res.result.error_code == 0

    def recover(self):
        current = self._current()
        if current is None:
            self._status('恢复失败：没有 /joint_states')
            return
        if self.only_if_outside and joints_within_limits(current):
            self._status('当前已在限位内，不需要恢复')
            return
        self._status(
            '恢复开始：' +
            ', '.join(f'{n}={v:+.3f}' for n, v in zip(self.names, current)))
        ok = self._send_trajectory(current)
        self._status('恢复完成' if ok else '恢复失败')


def main():
    rclpy.init()
    node = RecoverToHome()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if node._pending:
                node._pending = False
                node.recover()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
