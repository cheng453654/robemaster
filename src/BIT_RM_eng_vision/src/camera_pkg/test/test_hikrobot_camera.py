"""
海康驱动的无硬件单测。

设计：hikrobot_mvs / hikrobot_camera 顶层都不加载 .so（SDK 懒加载），
因此本测试在没装 MVS SDK、没插相机的机器上也能跑，只依赖 ctypes + numpy：
  1. 结构体 sizeof 与头文件核对 —— 抓 ctypes 转抄错误；
  2. 用 camera_node 的 14 个配置 kwargs 能构造、width/height 为 int；
  3. SDK 缺失时 start_streaming() 返回 False（不抛异常）—— 保证 node 的
     重试路径不会崩；
  4. 未连接时 get_capabilities() 也能给出 9 个键的兜底 dict、close() 幂等。
"""

import unittest
from unittest import mock

from camera_pkg import hikrobot_mvs as mv
from camera_pkg.hikrobot_camera import HikrobotCamera


class StructLayoutTest(unittest.TestCase):
    def test_ctypes_struct_sizes_match_header(self):
        # 布局或字段顺序抄错会导致 sizeof 与头文件不符，这里直接抛 AssertionError
        mv.verify_struct_sizes()


class HikrobotCameraTest(unittest.TestCase):
    # 与 camera_node.py 里实例化 DahengCamera 时的关键字完全一致
    CONFIG = dict(
        sn="",
        width=960,
        height=720,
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
        cam = HikrobotCamera(**self.CONFIG)
        # 构造后、open 前 node 就要读 width/height 建共享段 → 必须已是 int
        self.assertIsInstance(cam.width, int)
        self.assertIsInstance(cam.height, int)
        self.assertEqual((cam.width, cam.height), (960, 720))
        cam.close()

    def test_start_streaming_returns_false_when_sdk_missing(self):
        # 模拟"找不到 libMvCameraControl.so"：应优雅返回 False，绝不抛异常
        cam = HikrobotCamera(**self.CONFIG)
        with mock.patch.object(mv, "_find_lib", return_value=None):
            ok = cam.start_streaming()
        self.assertFalse(ok)
        cam.close()

    def test_get_capabilities_fallback_without_connection(self):
        cam = HikrobotCamera(**self.CONFIG)
        caps = cam.get_capabilities()  # 未连接 → 全部回退本地配置，键必须齐全
        expected_keys = {
            "exposure_min_us", "exposure_max_us", "exposure_us",
            "gain_min_db", "gain_max_db", "gain_db",
            "frame_rate_min", "frame_rate_max", "frame_rate",
        }
        self.assertTrue(expected_keys.issubset(caps.keys()))
        self.assertEqual(caps["exposure_us"], 3000.0)
        cam.close()

    def test_close_idempotent_without_open(self):
        cam = HikrobotCamera(**self.CONFIG)
        cam.close()
        cam.close()  # 二次调用不抛异常
        frame, ts = cam.get_latest()
        self.assertIsNone(frame)
        self.assertIsNone(ts)


if __name__ == "__main__":
    unittest.main()
