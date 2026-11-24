"""실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s spike/vision -t spike/vision -p "test_bottle_label.py"

투명 페트병은 뎁스가 거의 안 나와 자동 라벨이 조각난다(11-24). 사진에서 뚜껑 끝·바닥 끝 두 점을 찍으면
병 치수로 위에서 본 테두리를 만든다.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "point"), os.path.join(HERE, "..", "calib")]
import bottle_label as bl  # noqa: E402
import grasp_plan as gp  # noqa: E402
import test_find_objects as tf  # noqa: E402

K, T_CAM, TABLE_Z = tf.K, tf.T_CAM, tf.TABLE_Z
D = bl.BottleDims()


def px(p):
    pc = T_CAM[:3, :3].T @ (np.asarray(p, float) - T_CAM[:3, 3])
    return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])


class OutlineTests(unittest.TestCase):
    def setUp(self):
        z = TABLE_Z + D.body_d / 2
        c = tf.ground(640, 560)[:2]
        self.cap = np.array([c[0] - 100.0, c[1] + 20.0, z])
        self.bot = self.cap + [D.length, 0.0, 0.0]
        self.poly = bl.outline_px(px(self.cap), px(self.bot), K, T_CAM, TABLE_Z, D)
        self.base = gp.footprint_xy(self._mask(), K, T_CAM, z)

    def _mask(self):
        import cv2
        m = np.zeros((1024, 1280), np.uint8)
        cv2.fillPoly(m, [np.round(self.poly).astype(np.int32)], 1)
        return m.astype(bool)

    def test_length_and_body_width_in_mm(self):
        x, y = self.base[:, 0], self.base[:, 1]
        self.assertAlmostEqual(np.ptp(x), D.length, delta=3.0)
        body = np.abs(x - (self.bot[0] - 40.0)) < 2.0           # 바닥에서 40mm: 몸통
        self.assertAlmostEqual(np.ptp(y[body]), D.body_d, delta=2.0)

    def test_cap_end_is_narrow(self):
        x, y = self.base[:, 0], self.base[:, 1]
        cap = np.abs(x - (self.cap[0] + D.cap_h / 2)) < 2.0
        self.assertAlmostEqual(np.ptp(y[cap]), D.cap_d, delta=2.0)

    def test_clicked_length_stretches_body_only(self):
        """클릭이 10mm 길면 몸통만 늘고 뚜껑·목·어깨 치수는 그대로."""
        prof = bl.profile(D, D.length + 10.0)
        prof0 = bl.profile(D, D.length)
        np.testing.assert_allclose(prof[:4], prof0[:4])
        self.assertAlmostEqual(prof[-1][0], D.length + 10.0)

    def test_label_line_is_class_zero_normalised(self):
        line = bl.label_line(self.poly, 1280, 1024)
        v = line.split()
        self.assertEqual(v[0], "0")                               # plastic_bottle
        xy = np.array(v[1:], float)
        self.assertTrue(np.all((xy >= 0) & (xy <= 1)))


if __name__ == "__main__":
    unittest.main()
