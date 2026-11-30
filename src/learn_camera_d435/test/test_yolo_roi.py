"""YoloRoi / ROI 融合的无硬件单测。"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import energy_init_node as ei  # noqa: E402
import yolo_roi  # noqa: E402

K640 = (1.0, (0, 80))       # 640x480 -> scale 1, pad_y 80
K1280 = (0.5, (0, 140))     # 1280x720 -> scale 0.5, pad_y 140


def _out(rows, cols=6):
    arr = np.zeros((1, 300, cols), dtype=np.float32)
    for i, r in enumerate(rows):
        arr[0, i, :len(r)] = r
    return arr


class ParseOutputTest(unittest.TestCase):
    def test_end2end_6col(self):
        out = _out([
            [10, 10, 100, 100, 0.99, 0],      # pillar, 忽略
            [20, 20, 120, 120, 0.60, 1],      # exchange 低分
            [30, 130, 230, 330, 0.90, 1],     # exchange 最高分
        ])
        res = yolo_roi.parse_output(out, *K640, 640, 480, 0.5, 1)
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["score"], 0.90)
        self.assertEqual(res["class_id"], 1)
        x1, y1, x2, y2 = res["bbox"]
        self.assertAlmostEqual(x1, 30.0)
        self.assertAlmostEqual(y1, 50.0)      # 130 - 80
        self.assertAlmostEqual(x2, 230.0)
        self.assertAlmostEqual(y2, 250.0)     # 330 - 80

    def test_pose_42col_first_six_only(self):
        out = _out([
            [40, 140, 240, 340, 0.95, 1] + [0.0] * 36,
        ], cols=42)
        res = yolo_roi.parse_output(out, *K1280, 1280, 720, 0.5, 1)
        self.assertTrue(res["ok"])
        # scale=0.5, pad=(0,140) -> 640 坐标 x 除以 0.5
        np.testing.assert_allclose(
            res["bbox"], (80.0, 0.0, 480.0, 400.0), atol=1e-6)

    def test_class0_ignored(self):
        out = _out([[10, 10, 100, 100, 0.99, 0]])
        res = yolo_roi.parse_output(out, *K640, 640, 480, 0.5, 1)
        self.assertFalse(res["ok"])

    def test_huge_box_rejected_uses_next(self):
        out = _out([
            [0, 80, 640, 560, 0.99, 1],      # 整帧假框
            [300, 300, 400, 400, 0.70, 1],   # 合理小框
        ])
        res = yolo_roi.parse_output(out, *K640, 640, 480, 0.5, 1, 0.6)
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["score"], 0.70)
        np.testing.assert_allclose(res["bbox"], (300, 220, 400, 320))

    def test_below_conf(self):
        out = _out([[10, 10, 100, 100, 0.49, 1]])
        res = yolo_roi.parse_output(out, *K640, 640, 480, 0.5, 1)
        self.assertFalse(res["ok"])


class PreprocessTest(unittest.TestCase):
    def test_letterbox_640x480(self):
        img = np.zeros((480, 640, 3), np.uint8)
        blob, scale, pad = yolo_roi.preprocess_letterbox(img)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        self.assertAlmostEqual(scale, 1.0)
        self.assertEqual(pad, (0, 80))

    def test_bbox_roundtrip(self):
        bbox = yolo_roi.scale_bbox_back([0, 80, 640, 560], 1.0, (0, 80),
                                        640, 480)
        np.testing.assert_allclose(bbox, (0.0, 0.0, 639.0, 479.0))


class ModelFailureTest(unittest.TestCase):
    def test_lfs_pointer_returns_error_without_raise(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "best.xml").write_text("<net/>", encoding="utf-8")
            (d / "best.bin").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
                "oid sha256:deadbeef\nsize 18982704\n", encoding="utf-8")
            y = yolo_roi.YoloRoi(str(d / "best.xml"), fallback_model_path="")
            res = y.infer(np.zeros((480, 640, 3), np.uint8))
            self.assertFalse(res["ok"])
            self.assertIn("LFS", res["error"])

    def test_missing_model_returns_error(self):
        y = yolo_roi.YoloRoi("/nonexistent/best.xml",
                             fallback_model_path="/nonexistent/f.bin")
        res = y.infer(np.zeros((480, 640, 3), np.uint8))
        self.assertFalse(res["ok"])
        self.assertIsNotNone(res["error"])


class RoiFusionTest(unittest.TestCase):
    def test_union_and_expand(self):
        u = ei.union_bbox((10, 20, 100, 120), (80, 60, 200, 240))
        self.assertEqual(u, (10, 20, 200, 240))
        roi = ei.expand_roi(u, 1.1, 640, 480)
        self.assertEqual(roi, (0, 9, 210, 251))

    def test_manual_default_off(self):
        import yaml
        with (ROOT / "config" / "params.yaml").open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["energy_init"]["ros__parameters"]
        self.assertFalse(bool(cfg["use_manual_rect"]))
        self.assertEqual(str(cfg["manual_rect"]), "")
        self.assertEqual(int(cfg["yolo_class_id"]), 1)


if __name__ == "__main__":
    unittest.main()
