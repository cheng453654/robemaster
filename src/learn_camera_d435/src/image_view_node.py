#!/usr/bin/env python3
"""OpenCV 图像查看节点 + 注册交互。

订阅一个 sensor_msgs/Image 话题并显示（默认 FoundationPose 调试图），
同时在窗口里完成"开始注册 / 重新注册"的交互，不需要另外开终端。

按键：
    SPACE 或 s   开始注册（调用 /foundationpose/start）
    r            重新注册（调用 /foundationpose/reacquire）
    q 或 ESC     关闭窗口并退出本节点（不影响其他节点）

窗口底部会显示 FoundationPose 当前状态（waiting / searching / locked ...）。

也可以切到原始彩色图：

    ros2 run learn_camera_d435 image_view_node.py \
      --ros-args -p image_topic:=/camera/color/image_raw
"""

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger


class ImageViewNode(Node):
    def __init__(self):
        super().__init__("image_viewer")

        self.image_topic = str(self.declare_parameter(
            "image_topic", "/foundationpose/debug_image").value)
        self.window_name = str(self.declare_parameter(
            "window_name", "FoundationPose ROS").value)
        rate = float(self.declare_parameter("display_rate", 30.0).value)
        self.status_topic = str(self.declare_parameter(
            "status_topic", "/foundationpose/status").value)
        self.start_service = str(self.declare_parameter(
            "start_service", "/foundationpose/start").value)
        self.reacquire_service = str(self.declare_parameter(
            "reacquire_service", "/foundationpose/reacquire").value)

        self.bridge = CvBridge()
        self.latest = None
        self.status = ""
        self.window_created = False

        self.sub = self.create_subscription(
            Image, self.image_topic, self._image_cb, qos_profile_sensor_data)
        self.status_sub = self.create_subscription(
            String, self.status_topic, self._status_cb, 10)
        self.start_client = self.create_client(Trigger, self.start_service)
        self.reacq_client = self.create_client(Trigger, self.reacquire_service)

        self.timer = self.create_timer(1.0 / max(rate, 1.0), self._show)
        self.get_logger().info(
            f"显示 {self.image_topic}（SPACE=开始注册, R=重新注册, "
            f"Q/ESC 退出）")

    # ---------------- 回调 ----------------

    def _image_cb(self, msg):
        self.latest = msg

    def _status_cb(self, msg):
        self.status = msg.data

    def _call(self, client, name):
        if not client.service_is_ready():
            self.get_logger().warn(f"{name} 还没就绪（FoundationPose 启动中？）")
            return
        client.call_async(Trigger.Request())
        self.get_logger().info(f"已调用 {name}")

    # ---------------- 显示 ----------------

    def _overlay(self, img):
        h, w = img.shape[:2]
        bar = 26
        img[:bar] = (32, 32, 32)
        cv2.putText(img, f"state: {self.status or '-'}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                    cv2.LINE_AA)
        hint = "SPACE=start  R=reacquire  Q=quit"
        (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(img, hint, (max(w - tw - 8, 8), 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                    cv2.LINE_AA)
        return img

    def _show(self):
        try:
            if not self.window_created:
                if self.latest is None:
                    return
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, 960, 720)
                self.window_created = True

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                self.get_logger().info("关闭显示窗口")
                rclpy.shutdown()
                return
            if key in (ord(" "), ord("s")):
                self._call(self.start_client, self.start_service)
            elif key == ord("r"):
                self._call(self.reacq_client, self.reacquire_service)

            if self.latest is None:
                return
            msg = self.latest
            self.latest = None
            try:
                img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f"图像转换失败: {exc}")
                return
            cv2.imshow(self.window_name, self._overlay(img.copy()))
        except cv2.error as exc:
            self.get_logger().error(
                f"无法创建/更新窗口（没有显示器？可设 use_viewer:=false）: {exc}")
            rclpy.shutdown()

    def destroy_node(self):
        if self.window_created:
            cv2.destroyWindow(self.window_name)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ImageViewNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
