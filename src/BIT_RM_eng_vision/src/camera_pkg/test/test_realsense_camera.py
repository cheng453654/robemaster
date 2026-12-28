"""RealSense D435i 驱动的无硬件单测。

与 test_hikrobot_camera.py 同一套思路：realsense_camera 顶层不 import pyrealsense2，
因此没装 SDK、没插相机也能跑：
  1. 顶层 import 不得把 pyrealsense2 带进 sys.modules（子进程验证）；
  2. 用 camera_node 的全部配置 kwargs 能构造，width/height 为 int、offset 恒为 0；
  3. SDK 缺失时 start_streaming() 返回 False（不抛异常）；
  4. 未连接时 get_capabilities() 给出 9 个键的兜底 dict、close() 幂等；
  5. profile 选型纯函数：精确匹配、分辨率回退、帧率回退、格式回退都显式告警。
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from camera_pkg.realsense_camera import RealSenseCamera, _pick_color_profile


class TopLevelImportTest(unittest.TestCase):
    def test_import_does_not_load_pyrealsense2(self):
        # 顶层 import 若加载 SDK，没装 pyrealsense2 的机器整个 camera_pkg 就 import 失败
        pkg_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(pkg_root) + os.pathsep + env.get("PYTHONPATH", "")
        code = (
            "import sys; import camera_pkg.realsense_camera; "
            "print('pyrealsense2' in sys.modules)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(pkg_root),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "False")


class RealSenseCameraTest(unittest.TestCase):
    # 与 camera_node.py 里实例化驱动时的关键字完全一致
    CONFIG = dict(
        sn="",
        width=960,
        height=720,
        offset_x=0,
        offset_y=152,
        binning=1,
        exposure_us=3000.0,
        gain=16.0,
        bayer_mode=0,
        frame_rate=200.0,
        trigger_enable=False,
        trigger_source="software",
        wb_mode="continuous",
        wb_r=1.0,
        wb_g=1.0,
        wb_b=1.0,
    )

    def test_construct_with_node_kwargs(self):
        cam = RealSenseCamera(**self.CONFIG)
        # 构造后、open 前 node 就要读 width/height 建共享段 → 必须已是 int
        self.assertIsInstance(cam.width, int)
        self.assertIsInstance(cam.height, int)
        self.assertEqual((cam.width, cam.height), (960, 720))
        # D435i 无硬件 ROI：配置里的 (0, 152) 必须被归零，但属性保留
        self.assertEqual((cam.offset_x, cam.offset_y), (0, 0))
        self.assertIsInstance(cam.device_sn, str)
        # 连接前 usb 信息未知；连接后由 SDK 回填（camera_node ready 日志会打印）
        self.assertEqual(cam.usb_type, "?")
        self.assertFalse(cam.is_connected())
        cam.close()

    def test_start_streaming_returns_false_when_sdk_missing(self):
        cam = RealSenseCamera(**self.CONFIG)
        with mock.patch("camera_pkg.realsense_camera._load_rs", return_value=None):
            ok = cam.start_streaming()
        self.assertFalse(ok)
        self.assertFalse(cam.is_connected())
        cam.close()

    def test_isp_kwargs_accepted_and_stored(self):
        """防炫光 ISP 参数（亮度/对比/gamma/锐化/白平衡等）必须能构造并留痕。"""
        cam = RealSenseCamera(
            **self.CONFIG,
            auto_exposure=False,
            brightness=-8.0,
            contrast=40.0,
            gamma=280.0,
            saturation=60.0,
            sharpness=25.0,
            backlight_compensation=0.0,
            power_line_frequency=1.0,
            white_balance=4600.0,
            frames_queue_size=1.0,
            auto_exposure_priority=0.0,
        )
        self.assertEqual(cam.isp_settings["contrast"], 40.0)
        self.assertEqual(cam.isp_settings["gamma"], 280.0)
        self.assertEqual(cam.isp_settings["brightness"], -8.0)
        self.assertEqual(cam.isp_settings["white_balance"], 4600.0)
        self.assertEqual(cam.isp_settings["power_line_frequency"], 1.0)
        cam.close()

    def test_start_streaming_returns_false_without_device(self):
        # SDK 可用但没插相机：枚举到 0 台 → 返回 False，绝不抛异常
        class _EmptyContext:
            @staticmethod
            def query_devices():
                return []

        class _FakeRealSense:
            @staticmethod
            def context():
                return _EmptyContext()

        cam = RealSenseCamera(**self.CONFIG)
        with mock.patch("camera_pkg.realsense_camera._load_rs", return_value=_FakeRealSense()):
            self.assertFalse(cam.start_streaming())
        cam.close()

    def test_get_capabilities_fallback_without_connection(self):
        cam = RealSenseCamera(**self.CONFIG)
        caps = cam.get_capabilities()
        expected_keys = {
            "exposure_min_us", "exposure_max_us", "exposure_us",
            "gain_min_db", "gain_max_db", "gain_db",
            "frame_rate_min", "frame_rate_max", "frame_rate",
        }
        self.assertEqual(set(caps.keys()), expected_keys)
        self.assertEqual(caps["exposure_us"], 3000.0)
        self.assertEqual(caps["gain_db"], 16.0)
        self.assertEqual(caps["frame_rate"], 200.0)
        cam.close()

    def test_close_idempotent_without_open(self):
        cam = RealSenseCamera(**self.CONFIG)
        cam.close()
        cam.close()
        frame, ts = cam.get_latest()
        self.assertIsNone(frame)
        self.assertIsNone(ts)


class PickColorProfileTest(unittest.TestCase):
    # 本机 D435i（USB 2.1）实测可用的 bgr8 profile 子集
    D435I = [
        (1920, 1080, 30, "bgr8"),
        (1280, 720, 15, "bgr8"),
        (1280, 720, 10, "bgr8"),
        (1280, 720, 6, "bgr8"),
        (640, 480, 30, "bgr8"),
        (640, 480, 15, "bgr8"),
        (640, 480, 6, "bgr8"),
        (424, 240, 60, "bgr8"),
        (424, 240, 30, "bgr8"),
        (424, 240, 15, "bgr8"),
        (424, 240, 6, "bgr8"),
    ]

    def test_exact_match_has_no_warning(self):
        choice, notes = _pick_color_profile(self.D435I, 640, 480, 30.0)
        self.assertEqual(choice, (640, 480, 30, "bgr8"))
        self.assertEqual(notes, [])

    def test_resolution_and_fps_fallback_are_loud(self):
        # camera.yaml 默认 960x720@200 在 D435i 上都不存在 → 必须 WARN 后回退
        choice, notes = _pick_color_profile(self.D435I, 960, 720, 200.0)
        self.assertEqual(choice, (1280, 720, 15, "bgr8"))
        messages = " ".join(message for _, message in notes)
        self.assertIn("不支持请求分辨率", messages)
        self.assertIn("不支持请求帧率", messages)
        self.assertTrue(all(level >= 30 for level, _ in notes))  # >= logging.WARNING

    def test_fps_rounds_down_to_supported_rate(self):
        choice, notes = _pick_color_profile(self.D435I, 640, 480, 25.0)
        self.assertEqual(choice, (640, 480, 15, "bgr8"))
        self.assertIn("回退到 15", " ".join(message for _, message in notes))

    def test_format_fallback_to_rgb8(self):
        candidates = [(1280, 720, 15, "rgb8")]
        choice, notes = _pick_color_profile(candidates, 1280, 720, 15.0)
        self.assertEqual(choice, (1280, 720, 15, "rgb8"))
        self.assertIn("rgb8", " ".join(message for _, message in notes))

    def test_no_candidates_returns_none(self):
        choice, notes = _pick_color_profile([], 960, 720, 200.0)
        self.assertIsNone(choice)
        self.assertTrue(notes)


if __name__ == "__main__":
    unittest.main()
