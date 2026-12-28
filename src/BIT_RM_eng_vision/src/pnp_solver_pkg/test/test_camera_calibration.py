import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from pnp_solver_pkg.pnp_solver import (
    calibration_image_size,
    camera_matrix,
    dist_coeffs,
    load_camera_calibration,
)


class CameraCalibrationTest(unittest.TestCase):
    def test_current_calibration_is_d435i_640x480(self):
        # 默认相机已切到 D435i 640x480@30；内参必须与 SDK 读出的出厂值一致
        self.assertEqual(calibration_image_size, (640, 480))
        self.assertEqual(camera_matrix.shape, (3, 3))
        self.assertAlmostEqual(camera_matrix[0, 0], 602.8960571289062, delta=1e-3)
        self.assertAlmostEqual(camera_matrix[1, 1], 602.8346557617188, delta=1e-3)
        self.assertAlmostEqual(camera_matrix[0, 2], 324.39373779296875, delta=1e-3)
        self.assertAlmostEqual(camera_matrix[1, 2], 244.41075134277344, delta=1e-3)
        self.assertEqual(dist_coeffs.shape, (5,))
        np.testing.assert_allclose(dist_coeffs, np.zeros(5))

    def test_hikrobot_calibration_backup_preserved(self):
        # 海康 960x720 的旧标定必须保留，便于切回
        backup = Path(__file__).resolve().parents[1] / "config" / \
            "camera_info_hikrobot_960x720.yaml"
        self.assertTrue(backup.is_file())
        matrix, distortion, image_size = load_camera_calibration(backup)
        self.assertEqual(image_size, (960, 720))
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(distortion.shape, (5,))

    def test_rejects_invalid_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.yaml"
            path.write_text(yaml.safe_dump({
                "camera_matrix": {"data": [1.0, 2.0]},
                "distortion_coefficients": {"data": [0.0] * 5},
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_camera_calibration(path)

    def test_values_are_finite(self):
        self.assertTrue(np.all(np.isfinite(camera_matrix)))
        self.assertTrue(np.all(np.isfinite(dist_coeffs)))


if __name__ == "__main__":
    unittest.main()
