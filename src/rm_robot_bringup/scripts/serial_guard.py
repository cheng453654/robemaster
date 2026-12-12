#!/usr/bin/python3
"""串口健康门控：串口正常才启动 RViz；串口异常先等待恢复。

- 启动时等待 /serial_ok=true，超过 startup_timeout 仍不正常才失败退出；
- 启动成功后继续监听 /serial_ok；异常时不立刻退出，而是等待
  recovery_timeout 秒看是否恢复，恢复则继续运行；
- 只有异常持续超过 recovery_timeout 才杀掉 RViz 并退出；
- 节点退出由 launch 的 OnProcessExit -> Shutdown 关闭整套进程。

参数：
  use_rviz         是否由本节点拉起 RViz
  rviz_config      RViz 配置绝对路径
  require_serial_ok true 时严格检查；虚拟串口测试可设 false
  startup_timeout  启动等待秒数
  recovery_timeout 运行中异常后等待恢复的秒数
"""

import os
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node

from std_msgs.msg import Bool, String


class SerialGuard(Node):
    def __init__(self):
        super().__init__('serial_guard')
        p = self.declare_parameter
        self.use_rviz = bool(p('use_rviz', True).value)
        self.rviz_config = str(p('rviz_config', '').value)
        self.rviz_params_file = str(p('rviz_params_file', '').value)
        self.require_ok = bool(p('require_serial_ok', True).value)
        self.startup_timeout = float(p('startup_timeout', 30.0).value)
        self.recovery_timeout = float(p('recovery_timeout', 30.0).value)

        self.ok = None
        self.last_ok_time = 0.0
        self.abnormal_since = None
        self.started = False
        self.rviz_proc = None
        self.create_subscription(Bool, '/serial_ok', self._ok_cb, 10)
        self.create_subscription(String, '/serial_error', self._err_cb, 10)
        self.err_text = ''
        self.get_logger().info(
            f'serial_guard start: use_rviz={self.use_rviz}, '
            f'require_ok={self.require_ok}, startup={self.startup_timeout}s, '
            f'recovery={self.recovery_timeout}s')

    def _ok_cb(self, msg):
        self.ok = bool(msg.data)
        if self.ok:
            self.last_ok_time = time.monotonic()

    def _err_cb(self, msg):
        self.err_text = msg.data

    def _start_rviz(self):
        if not self.use_rviz or self.started or not self.rviz_config:
            self.started = True
            return
        env = os.environ.copy()
        env['GTK_PATH'] = ''
        cmd = ['ros2', 'run', 'rviz2', 'rviz2', '-d', self.rviz_config]
        if self.rviz_params_file:
            cmd += ['--ros-args', '--params-file', self.rviz_params_file]
        try:
            self.rviz_proc = subprocess.Popen(cmd, env=env)
            self.get_logger().info(f'串口正常，已启动 RViz: {self.rviz_config}')
        except Exception as exc:
            self.get_logger().error(f'启动 RViz 失败: {exc}')
        self.started = True

    def _stop_rviz(self):
        if self.rviz_proc is not None and self.rviz_proc.poll() is None:
            try:
                self.rviz_proc.terminate()
                self.rviz_proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.rviz_proc.kill()
                except Exception:
                    pass
        self.rviz_proc = None

    def run(self):
        start = time.monotonic()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

            if not self.require_ok:
                self._start_rviz()
                continue

            if not self.started:
                if self.ok is True:
                    self._start_rviz()
                elif time.monotonic() - start > self.startup_timeout:
                    self.get_logger().error(
                        f'串口启动异常（{self.err_text or "无 /serial_ok"}），退出')
                    return False
                continue

            # 已启动后：异常时不立即退出，给串口 recovery_timeout 秒恢复。
            # 只有异常持续超过该时间才停止 RViz 并退出整个 launch。
            now = time.monotonic()
            abnormal = (self.ok is not True or
                        now - self.last_ok_time > self.recovery_timeout)
            if abnormal:
                if self.abnormal_since is None:
                    self.abnormal_since = now
                    self.get_logger().warn(
                        f'串口异常（{self.err_text or "无 /serial_ok"}），'
                        f'等待 {self.recovery_timeout:.0f}s 看是否恢复，'
                        f'期间保持 RViz 和规划栈运行')
                elif now - self.abnormal_since >= self.recovery_timeout:
                    self.get_logger().error(
                        f'串口异常已持续 {self.recovery_timeout:.0f}s'
                        f'（{self.err_text}），停止 RViz 并退出')
                    return False
            elif self.abnormal_since is not None:
                self.get_logger().info('串口已恢复，继续运行')
                self.abnormal_since = None
        return True


def main():
    rclpy.init()
    node = SerialGuard()
    ok = True
    try:
        ok = node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_rviz()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
