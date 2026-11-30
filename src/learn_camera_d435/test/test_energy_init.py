"""energy_init_node 的无硬件单测（纯函数部分）。

运行：
  source /opt/ros/humble/setup.bash
  source /home/cheng/miniconda3/etc/profile.d/conda.sh
  conda activate foundationpose_ros
  cd /home/cheng/learn_ws/src/learn_camera_d435
  PYTHONPATH=src /home/cheng/miniconda3/envs/foundationpose_ros/bin/python \
      -m unittest discover -s test -p 'test_energy_init.py' -v
"""

import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import energy_init_node as ei  # noqa: E402

TEXTURE = ROOT / "models" / "part4_mark.png"
K = np.array([[600.0, 0.0, 320.0],
              [0.0, 600.0, 240.0],
              [0.0, 0.0, 1.0]])
D = np.zeros(5)


class CandidatePoseTest(unittest.TestCase):
    def test_four_candidates_are_90deg_apart(self):
        R = ei.Rotation.from_euler("xyz", [20, 30, 40], degrees=True).as_matrix()
        t = np.array([0.01, -0.02, 0.55])
        poses = ei.candidate_poses(R, t, pivot=np.zeros(3))
        for k in range(4):
            self.assertAlmostEqual(np.linalg.det(poses[k][0]), 1.0, places=6)
            np.testing.assert_allclose(poses[k][1], t)
            # 相邻候选相差 90°（rot_deg 返回 [0,180]，用相邻比较避免 270→90）
            prev = poses[(k - 1) % 4][0]
            self.assertAlmostEqual(ei.rot_deg(poses[k][0], prev), 90.0,
                                   places=4)
        # 旋转轴是 mesh 的局部 Z：R_k @ R^T 不改变 mesh Z 在相机系的方向
        axis = R[:, 2]
        for k in range(4):
            np.testing.assert_allclose(poses[k][0] @ R.T @ axis, axis,
                                       atol=1e-6)

    def test_pivot_offsets_translation(self):
        R = ei.Rotation.from_euler("z", 17, degrees=True).as_matrix()
        t = np.array([0.1, 0.2, 0.5])
        c = np.array([0.03, -0.02, 0.017])
        for k in range(4):
            Rk, tk = ei.candidate_pose(R, t, k, pivot=c)
            Rz = ei.rz(90.0 * k)
            np.testing.assert_allclose(
                tk, t + R @ ((Rz - np.eye(3)) @ c), atol=1e-9)


class MarkSampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mark = ei.build_mark_samples(str(TEXTURE), 150.0, 0.017)

    def test_mark_samples_exist(self):
        self.assertIsNotNone(self.mark)
        self.assertGreater(len(self.mark.samples), 100)
        self.assertEqual(self.mark.samples.shape[1], 3)
        np.testing.assert_allclose(self.mark.samples[:, 2], 0.017)

    def test_three_squares_and_three_L(self):
        self.assertIsNotNone(self.mark.square_centers)
        self.assertEqual(len(self.mark.square_centers), 3)
        self.assertIsNotNone(self.mark.l_centers)
        self.assertEqual(len(self.mark.l_centers), 3)


class ScoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mark = ei.build_mark_samples(str(TEXTURE), 150.0, 0.017)

    def _mask_for(self, R, t, k):
        Rk, tk = ei.candidate_pose(R, t, k)
        uv = ei.project_points(self.mark.samples, Rk, tk, K, D)
        m = ei._projected_mask(uv, (480, 640), radius=3)
        if self.mark.square_centers is not None:
            suv = ei.project_points(self.mark.square_centers, Rk, tk, K, D)
            for x, y in suv:
                if 0 <= x < 640 and 0 <= y < 480:
                    cv2.circle(m, (int(round(x)), int(round(y))), 4, 255, -1)
        return m

    def test_synthetic_mask_selects_its_candidate(self):
        R = ei.Rotation.from_euler("xyz", [10, -15, 5], degrees=True).as_matrix()
        t = np.array([0.0, 0.0, 0.55])
        for k in range(4):
            mask = self._mask_for(R, t, k)
            scores, detail = ei.score_candidates(
                self.mark, mask, K, D, R, t,
                {"hit": 1.0, "iou": 1.0, "square": 1.0, "chamfer": 0.5})
            self.assertEqual(int(np.argmax(scores)), k,
                             f"k={k} scores={scores} detail={detail}")

    def test_refine_yaw_recovers_7deg_bias(self):
        R = ei.Rotation.from_euler("xyz", [5, 5, 0], degrees=True).as_matrix()
        t = np.array([0.0, 0.0, 0.55])
        mask = self._mask_for(R @ ei.rz(7.0), t, 0)
        delta, curve = ei.refine_yaw(
            self.mark, mask, K, D, R, t, 0, 30.0, 2.0,
            {"hit": 1.0, "chamfer": 0.5})
        self.assertLessEqual(abs(delta - 7.0), 2.0,
                             f"delta={delta} curve={curve}")


class LightDetectTest(unittest.TestCase):
    def test_red_light_detected(self):
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(img, (280, 200), (360, 260), (0, 0, 255), -1)
        cv2.rectangle(img, (300, 215), (340, 245), (255, 255, 255), -1)
        mask, info = ei.detect_lights(img, "red", 40, 160, 2)
        self.assertGreater(info["pixel_count"], 100)
        self.assertGreaterEqual(len(info["components"]), 1)

    def test_empty_image_is_no_target(self):
        img = np.zeros((480, 640, 3), np.uint8)
        mask, info = ei.detect_lights(img, "red", 40, 160, 2)
        self.assertEqual(info["pixel_count"], 0)
        self.assertEqual(info["components"], [])

    def test_manual_rect_manual_off_by_default(self):
        import yaml
        with (ROOT / "config" / "params.yaml").open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["energy_init"]["ros__parameters"]
        self.assertFalse(bool(cfg["use_manual_rect"]))
        self.assertEqual(str(cfg["manual_rect"]), "")
        self.assertEqual(str(cfg["light_color"]), "red")


if __name__ == "__main__":
    unittest.main()
