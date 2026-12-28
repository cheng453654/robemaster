"""默认相机配置的无硬件测试。

2026-11-29 起默认相机切换为 Intel RealSense D435i（USB2，640x480@30）。
本测试只读源码树里的 camera.yaml / 构造驱动对象，不连相机、不加载任何 SDK。
"""

import unittest
from pathlib import Path

import yaml

from camera_pkg.hikrobot_camera import HikrobotCamera

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "camera.yaml"


class DefaultCameraConfigTest(unittest.TestCase):
    def setUp(self):
        with CONFIG_PATH.open("r", encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)

    def test_default_is_d435i_640x480_30(self):
        self.assertEqual(self.config["driver"], "realsense")
        self.assertEqual(
            (int(self.config["width"]), int(self.config["height"])), (640, 480)
        )
        self.assertEqual(float(self.config["fps"]), 30.0)
        # D435i 无硬件 ROI，配置必须是 0
        self.assertEqual(
            (int(self.config["offset_x"]), int(self.config["offset_y"])), (0, 0)
        )

    def test_default_antiglare_profile(self):
        """红/蓝灯条防炫光"暗档"：用户已确认，锁定精确值防止被误调亮。"""
        self.assertFalse(bool(self.config["auto_exposure"]))
        # D435i 彩色 Exposure 单位是 100µs；50 = 5ms，仍满足 30fps 帧周期
        self.assertEqual(float(self.config["exposure_us"]), 50.0)
        self.assertEqual(float(self.config["gain"]), 64.0)
        self.assertEqual(float(self.config["brightness"]), -8.0)
        self.assertEqual(float(self.config["contrast"]), 30.0)
        self.assertEqual(float(self.config["gamma"]), 150.0)
        self.assertEqual(float(self.config["saturation"]), 60.0)
        self.assertEqual(float(self.config["sharpness"]), 25.0)
        self.assertEqual(float(self.config["backlight_compensation"]), 0.0)
        self.assertEqual(float(self.config["power_line_frequency"]), 1.0)
        self.assertEqual(float(self.config["frames_queue_size"]), 1.0)
        self.assertEqual(float(self.config["auto_exposure_priority"]), 0.0)
        self.assertEqual(str(self.config["wb_mode"]), "off")
        self.assertEqual(float(self.config["white_balance"]), 4600.0)

    def test_hikrobot_path_still_constructible(self):
        """driver: hikrobot 仍是可选项：构造海康驱动不得报错（不 open、无 SDK 也能构造）。"""
        cfg = self.config
        cam = HikrobotCamera(
            sn=str(cfg["sn"]),
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            offset_x=int(cfg["offset_x"]),
            offset_y=int(cfg["offset_y"]),
            binning=int(cfg["binning"]),
            exposure_us=float(cfg["exposure_us"]),
            gain=float(cfg["gain"]),
            bayer_mode=int(cfg["bayer_mode"]),
            frame_rate=float(cfg["fps"]),
            trigger_enable=bool(cfg["trigger_enable"]),
            trigger_source=str(cfg["trigger_source"]),
            wb_mode=str(cfg["wb_mode"]),
            wb_r=float(cfg["wb_r"]),
            wb_g=float(cfg["wb_g"]),
            wb_b=float(cfg["wb_b"]),
        )
        self.assertIsInstance(cam.width, int)
        self.assertIsInstance(cam.height, int)
        cam.close()


if __name__ == "__main__":
    unittest.main()
