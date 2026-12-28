import unittest

import cv2
import numpy as np

# daheng_camera 在模块顶层 import gxipy（大恒相机 SDK），而 gxipy 在 import 时就要
# 加载原生库 libgxiapi.so。没有安装大恒 SDK 的机器上该 import 会失败；但本测试只用
# BAYER_MODES 这张"颜色模式名 -> cv2 转换常量"的纯映射表，与相机硬件无关，
# 故 SDK 缺失时跳过测试而不是让整个 test 文件报红。
try:
    from camera_pkg.daheng_camera import BAYER_MODES

    _BAYER_MODES_AVAILABLE = True
except Exception:  # noqa: BLE001  SDK 缺失等环境问题 -> 跳过
    _BAYER_MODES_AVAILABLE = False


@unittest.skipUnless(_BAYER_MODES_AVAILABLE, "缺少大恒 SDK (libgxiapi.so)，跳过 Bayer 转换测试")
class BayerConversionTest(unittest.TestCase):
    def test_rggb_converts_to_bgr(self):
        raw = np.empty((8, 8), dtype=np.uint8)
        raw[0::2, 0::2] = 200  # R
        raw[0::2, 1::2] = 100  # G
        raw[1::2, 0::2] = 100  # G
        raw[1::2, 1::2] = 10   # B

        converted = cv2.cvtColor(raw, BAYER_MODES[0][1])
        self.assertEqual(converted[3, 3].tolist(), [10, 100, 200])


if __name__ == "__main__":
    unittest.main()
