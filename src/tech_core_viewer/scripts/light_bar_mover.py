#!/usr/bin/env python3
"""键盘控制红色灯条位置：IJKL 移动 XY，UP/DOWN 移动 Z"""
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
import sys, tty, termios


class LightBarMover(Node):
    def __init__(self):
        super().__init__('light_bar_mover')
        self.pub = self.create_publisher(Marker, '/light_bar_marker', 1)
        self.x = self.y = self.z = 0.0
        self.timer = self.create_timer(0.05, self.publish)

    def publish(self):
        m = Marker()
        m.header.frame_id = 'tech_core_p4'
        m.header.stamp = self.get_clock().now().to_msg()
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x = self.x
        m.pose.position.y = self.y
        m.pose.position.z = self.z
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.02
        m.color.r = 1.0
        m.color.a = 0.8
        m.lifetime.sec = 0
        self.pub.publish(m)

    def run(self):
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setraw(fd)
        step = 0.01
        print(f'\r当前位置: x={self.x:.3f} y={self.y:.3f} z={self.z:.3f}  [I↑ J← K↓ L→  U上移 D下移  Q退出]', end='')
        try:
            while True:
                ch = sys.stdin.read(1)
                if ch == 'i': self.z += step   # 上
                elif ch == 'k': self.z -= step  # 下
                elif ch == 'j': self.x -= step  # 左
                elif ch == 'l': self.x += step  # 右
                elif ch == 'u': self.y += step  # 前
                elif ch == 'd': self.y -= step  # 后
                elif ch == 'q': break
                print(f'\r当前位置: x={self.x:.3f} y={self.y:.3f} z={self.z:.3f}  [I↑ J← K↓ L→  U前 D后  Q退出]', end='')
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            print()


def main():
    rclpy.init()
    node = LightBarMover()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
