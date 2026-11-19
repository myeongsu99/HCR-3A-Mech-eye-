"""실행: .\.venv\Scripts\python.exe -m unittest spike/point/test_pointing.py"""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "calib"))
import handeye_math as hm  # noqa: E402
import pointing as pt  # noqa: E402

K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
X = hm.pose_to_T([24.1, -93.0, -102.7], [-0.43, -5.70, -0.37])     # 11-17 실측 결과
FLANGE = hm.pose_to_T([285.0, -150.0, 315.0], [180.0, 0.0, -110.65])


class DepthTests(unittest.TestCase):
    def test_median_ignores_invalid(self):
        d = np.full((20, 20), 400.0, np.float32)
        d[10, 10] = np.nan
        d[9, 9] = 0.0
        d[11, 11] = 900.0
        self.assertAlmostEqual(pt.depth_at(d, 10, 10), 400.0)

    def test_mostly_invalid_gives_none(self):
        d = np.full((20, 20), np.nan, np.float32)
        d[10, 10] = 400.0
        self.assertIsNone(pt.depth_at(d, 10, 10))

    def test_edge_pixel(self):
        d = np.full((20, 20), 400.0, np.float32)
        self.assertAlmostEqual(pt.depth_at(d, 0, 19), 400.0)


class GeometryTests(unittest.TestCase):
    def test_pixel_to_cam(self):
        np.testing.assert_allclose(pt.pixel_to_cam(637.53, 535.47, 400.0, K), [0, 0, 400.0], atol=1e-9)
        p = pt.pixel_to_cam(637.53 + 180.973, 535.47, 400.0, K)
        np.testing.assert_allclose(p, [40.0, 0, 400.0], atol=1e-6)

    def test_cam_to_base_roundtrip(self):
        q6 = 4.0
        target = np.array([300.0, -200.0, -20.0])
        T_cam = hm.wrist_T(FLANGE, q6, 1) @ X
        p_cam = (np.linalg.inv(T_cam) @ np.append(target, 1))[:3]
        np.testing.assert_allclose(pt.cam_to_base(p_cam, FLANGE, q6, X, 1), target, atol=1e-9)

    def test_camera_looks_down_from_real_pose(self):
        """실측 X로 보면 카메라 광축은 아래(−Z)를 향하고, 카메라는 플랜지 면보다 위에 있다."""
        T_cam = hm.wrist_T(FLANGE, 4.0, 1) @ X
        self.assertLess(T_cam[2, 2], -0.95)
        self.assertGreater(T_cam[2, 3], FLANGE[2, 3] + 80)

    def test_pointing_pose_looks_down_through_target(self):
        target = np.array([300.0, -200.0, -20.0])
        pos, ori = pt.pointing_pose(target, 150.0, -110.65)
        T = hm.pose_to_T(pos, ori)
        np.testing.assert_allclose(T[:3, 2], [0, 0, -1], atol=1e-9)      # 플랜지 Z가 아래
        np.testing.assert_allclose(T[:3, 3] + 150.0 * T[:3, 2], target, atol=1e-9)


class TipOffsetTests(unittest.TestCase):
    """그리퍼 끝이 플랜지 축에서 (dx, dy)만큼 벗어나 있으면 그만큼 플랜지를 반대로 옮긴다."""

    def test_fingertip_lands_above_target(self):
        target = np.array([375.2, -131.9, -11.1])
        offset = (-4.7, 1.8)
        pos, ori = pt.pointing_pose(target, 120.0, -110.65, offset)
        tip = (hm.pose_to_T(pos, ori) @ [offset[0], offset[1], 80.0, 1])[:3]
        np.testing.assert_allclose(tip, target + [0, 0, 40.0], atol=1e-9)

    def test_default_offset_matches_observation(self):
        """11-17: 홈 rz −110.65°에서 여러 코너 모두 플랜지를 화면 오른쪽(베이스 −Y)으로 5mm 더 보내야 맞았다."""
        target = np.array([375.2, -131.9, -11.1])
        pos, _ = pt.pointing_pose(target, 120.0, -110.65, pt.TIP_OFFSET)
        np.testing.assert_allclose(np.subtract(pos[:2], target[:2]), [0.0, -5.0], atol=0.1)

    def test_offset_turns_with_flange(self):
        target = np.array([375.2, -131.9, -11.1])
        a, _ = pt.pointing_pose(target, 120.0, -110.65, pt.TIP_OFFSET)
        b, _ = pt.pointing_pose(target, 120.0, -110.65 + 180.0, pt.TIP_OFFSET)
        np.testing.assert_allclose(np.subtract(b[:2], target[:2]), [0.0, 5.0], atol=0.1)
        self.assertAlmostEqual(a[2], b[2])


class HoverTests(unittest.TestCase):
    """높이는 그리퍼 끝 기준: 플랜지 높이 = 그리퍼 길이 + 끝과 목표 사이 간격."""

    def test_flange_hover(self):
        self.assertEqual(pt.flange_hover(80.0, 40.0), 120.0)     # 11-17 그리퍼 80mm, 기존 120mm와 같음

    def test_too_small_clearance_refused(self):
        with self.assertRaises(ValueError):
            pt.flange_hover(80.0, 10.0)
        with self.assertRaises(ValueError):
            pt.flange_hover(-5.0, 40.0)


class CheckTests(unittest.TestCase):
    LIMITS = dict(z_floor=80.0, min_reach=200.0, max_reach=440.0, home=[285.0, -150.0, 315.0], max_travel=400.0)

    def test_ok(self):
        self.assertEqual(pt.check_pointing([300.0, -200.0, 130.0], **self.LIMITS), [])

    def test_problems(self):
        self.assertTrue(pt.check_pointing([100.0, -50.0, 130.0], **self.LIMITS))    # 베이스 가까이
        self.assertTrue(pt.check_pointing([450.0, -200.0, 130.0], **self.LIMITS))   # 멀리
        self.assertTrue(pt.check_pointing([300.0, -200.0, 50.0], **self.LIMITS))    # 너무 낮음
        far = dict(self.LIMITS, max_travel=100.0)
        self.assertTrue(pt.check_pointing([300.0, -300.0, 130.0], **far))          # 홈에서 멀리


class LoadTests(unittest.TestCase):
    def test_load_hand_eye(self):
        data = {"mount": "wrist+", "q6_sign": 1, "hand_to_camera": {"matrix": X.tolist()}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            X2, sign = pt.load_hand_eye(path)
        np.testing.assert_allclose(X2, X)
        self.assertEqual(sign, 1)

    def test_flange_mount_has_no_sign(self):
        data = {"mount": "flange", "q6_sign": None, "hand_to_camera": {"matrix": X.tolist()}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            _, sign = pt.load_hand_eye(path)
        self.assertIsNone(sign)
        T = pt.cam_to_base(np.zeros(3), FLANGE, 30.0, X, None)
        np.testing.assert_allclose(T, (FLANGE @ X)[:3, 3], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
