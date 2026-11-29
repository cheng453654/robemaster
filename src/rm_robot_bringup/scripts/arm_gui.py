#!/usr/bin/python3
"""rm_robot 图形控制面板：两条命令，抓取目标 / 将目标插入。

用法：
  ros2 launch rm_robot_bringup manual_control.launch.py

界面只负责"发命令"，真正的动作由 arm_task.py 服务端执行：
  按钮 -> /grasp_target 或 /insert_target 服务（std_srvs/Trigger）
  进度 <- /task_status 话题（std_msgs/String），任务结束按钮才会重新可用
  速度 -> 写 /arm_task 的 speed_scale 参数（set_parameters 服务），
          1.0 是调好的原始速度，0.5 减半，2.0 加倍；任务执行中也能改，
          从下一条轨迹开始生效。

线程模型：
  rclpy 在后台线程里由 MultiThreadedExecutor 转，Qt 事件循环在主线程。
  后台线程要显示的东西不能直接碰 Qt 控件，统一塞进 queue.Queue，
  由 100 ms 的 Qt 定时器取出来刷新界面。
"""

import queue
import signal
import sys
import threading

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from rcl_interfaces.msg import Parameter as ParameterMsg
from rcl_interfaces.msg import ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from std_msgs.msg import String
from std_srvs.srv import Trigger

from PyQt5.QtCore import Qt, QSignalBlocker, QTimer
from PyQt5.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMainWindow, QPlainTextEdit,
    QPushButton, QSlider, QVBoxLayout, QWidget,
)

BUTTONS = [('grasp', '抓取目标'), ('insert', '将目标插入')]

# 速度滑条：取值 10~200，除以 100 就是 speed_scale（0.10~2.00）
SPEED_MIN, SPEED_MAX = 10, 200


class TaskClientNode(Node):
    def __init__(self):
        super().__init__('arm_gui')
        # (类别, 文本)：类别是 log / status / idle，由 Qt 定时器分拣
        self.messages = queue.Queue()
        self.grasp_client = self.create_client(Trigger, '/grasp_target')
        self.insert_client = self.create_client(Trigger, '/insert_target')
        self.create_subscription(String, '/task_status', self._status_cb, 10)
        # 速度倍率：直接读写任务服务端的 speed_scale 参数
        self.set_param_client = self.create_client(
            SetParameters, '/arm_task/set_parameters')
        self.get_param_client = self.create_client(
            GetParameters, '/arm_task/get_parameters')
        # 启动时等服务端就绪后读一次当前速度，让滑条显示实际值
        self._speed_synced = False
        self._sync_timer = self.create_timer(1.0, self._sync_speed)

    def _status_cb(self, msg):
        # executor 线程里调用，只往队列里放
        self.messages.put(('status', msg.data))

    def send_command(self, kind):
        client = self.grasp_client if kind == 'grasp' else self.insert_client
        if not client.service_is_ready():
            self.messages.put(
                ('idle', '任务服务还没起来：先启动 manual_control.launch.py'))
            return False
        future = client.call_async(Trigger.Request())
        future.add_done_callback(lambda fut: self._on_response(fut, kind))
        return True

    def _on_response(self, future, kind):
        try:
            response = future.result()
        except Exception as exc:
            self.messages.put(('idle', f'调用服务失败：{exc}'))
            return
        self.messages.put(('log', f'{kind} 服务返回：{response.message}'))
        if not response.success:
            self.messages.put(('idle', response.message))

    # ------------------------------------------------------------ 速度设置
    def _sync_speed(self):
        if self._speed_synced:
            return
        if self.get_param_client.service_is_ready():
            self._speed_synced = True
            self._sync_timer.cancel()
            self.query_speed()

    def set_speed(self, value):
        if not self.set_param_client.service_is_ready():
            self.messages.put(
                ('idle', '任务服务还没起来，速度没设置成功'))
            return False
        request = SetParameters.Request()
        request.parameters = [ParameterMsg(
            name='speed_scale',
            value=ParameterValue(
                type=ParameterType.PARAMETER_DOUBLE, double_value=float(value)))]
        future = self.set_param_client.call_async(request)
        future.add_done_callback(self._on_speed_set)
        return True

    def _on_speed_set(self, future):
        try:
            results = future.result().results
        except Exception as exc:
            self.messages.put(('idle', f'设置速度失败：{exc}'))
            return
        if results and results[0].successful:
            self.messages.put(('log', '速度设置成功（下一条轨迹生效）'))
        else:
            reason = results[0].reason if results else '未知原因'
            self.messages.put(('idle', f'设置速度被拒绝：{reason}'))

    def query_speed(self):
        """启动时读一次当前速度，让滑条和实际参数对齐。"""
        if not self.get_param_client.service_is_ready():
            return
        request = GetParameters.Request()
        request.names = ['speed_scale']
        future = self.get_param_client.call_async(request)
        future.add_done_callback(self._on_speed_get)

    def _on_speed_get(self, future):
        try:
            values = future.result().values
        except Exception:
            return
        if values and values[0].type == ParameterType.PARAMETER_DOUBLE:
            self.messages.put(('speed_value', values[0].double_value))


class ArmGui(QMainWindow):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self._busy = False

        self.setWindowTitle('RM 机械臂 · 抓取 / 插入')
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.status_label = QLabel('就绪')
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet('font-size: 18px; padding: 10px;')
        layout.addWidget(self.status_label)

        # 速度倍率：滑条 10~200 对应 0.10x~2.00x，拖动停止 250 ms 后下发
        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel('速度倍率'))
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(SPEED_MIN, SPEED_MAX)
        self.speed_slider.setValue(100)
        self.speed_slider.setSingleStep(5)
        self.speed_slider.setPageStep(25)
        self.speed_slider.setToolTip(
            '1.00x 是调好的原始速度；低速更稳，高速受关节速度上限约束')
        self.speed_slider.valueChanged.connect(self._speed_changed)
        speed_row.addWidget(self.speed_slider, 1)
        self.speed_label = QLabel('1.00×')
        self.speed_label.setMinimumWidth(56)
        self.speed_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        speed_row.addWidget(self.speed_label)
        layout.addLayout(speed_row)

        self._speed_timer = QTimer(self)
        self._speed_timer.setSingleShot(True)
        self._speed_timer.setInterval(250)
        self._speed_timer.timeout.connect(self._send_speed)

        self.buttons = {}
        for kind, text in BUTTONS:
            button = QPushButton(text)
            button.setMinimumHeight(64)
            button.setStyleSheet('font-size: 22px;')
            button.clicked.connect(lambda _=False, k=kind: self._command(k))
            layout.addWidget(button)
            self.buttons[kind] = button

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(300)
        layout.addWidget(self.log_view, 1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(100)

    # ------------------------------------------------------------------ 命令
    def _command(self, kind):
        if self._busy:
            return
        if not self.node.send_command(kind):
            return
        self._set_busy(True)
        self.status_label.setText('命令已发出，机械臂执行中…')
        self._log('下发命令：' + dict(BUTTONS)[kind])

    def _set_busy(self, busy):
        self._busy = busy
        for button in self.buttons.values():
            button.setEnabled(not busy)

    # ------------------------------------------------------------------ 速度
    def _speed_changed(self, value):
        self.speed_label.setText(f'{value / 100:.2f}×')
        self._speed_timer.start()      # 拖动过程中不断重置，停下才发

    def _send_speed(self):
        value = self.speed_slider.value() / 100.0
        if self.node.set_speed(value):
            self._log(f'速度倍率 → {value:.2f}×')

    def _show_speed(self, value):
        """把服务端读到的值显示到滑条上（不触发下发）。"""
        with QSignalBlocker(self.speed_slider):
            self.speed_slider.setValue(int(round(value * 100)))
        self.speed_label.setText(f'{value:.2f}×')

    def _log(self, text):
        self.log_view.appendPlainText(text)

    # ------------------------------------------------------------------ 刷新
    def _poll(self):
        while True:
            try:
                kind, text = self.node.messages.get_nowait()
            except queue.Empty:
                break
            if kind == 'status':
                self.status_label.setText(text)
                self._log(text)
                if '完成' in text or '失败' in text:
                    self._set_busy(False)
            elif kind == 'speed_value':
                self._show_speed(text)
            elif kind == 'idle':
                self.status_label.setText(text)
                self._log(text)
                self._set_busy(False)
            else:
                self._log(text)


def main():
    rclpy.init()
    node = TaskClientNode()

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    app = QApplication(sys.argv)
    window = ArmGui(node)
    window.resize(520, 520)
    window.show()

    # rclpy 初始化时接管了 SIGINT/SIGTERM，只关 context 不退出进程；这里覆盖
    # 掉，Ctrl+C 或 ros2 launch 发的 SIGTERM 才能真正关掉窗口（否则窗口会残留，
    # 只能 kill -9）。
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.quit())

    try:
        return app.exec_()
    finally:
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    sys.exit(main())
