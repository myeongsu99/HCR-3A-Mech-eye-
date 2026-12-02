"""인식·좌표 변환: 작업대 면, 뎁스, 픽셀 → 카메라, 가리키기 자세, 카메라 장착."""
import json
import os
import tempfile
import unittest

import numpy as np

from trashsort.core import geometry as hm
from trashsort.core import vision
from tests.scenes import BOXES, CENTER, K, T_CAM, TABLE_Z, render

X = hm.pose_to_T([24.1, -93.0, -102.7], [-0.43, -5.70, -0.37])     # 실측 결과
FLANGE = hm.pose_to_T([285.0, -150.0, 315.0], [180.0, 0.0, -110.65])


def table_of(depth):
    P = vision.depth_to_base(depth, K, T_CAM)
    return vision.fit_table(P[np.isfinite(P[..., 2])][::7])


def z_at(table, x, y):
    n, d = table
    return float(-(d + n[0] * x + n[1] * y) / n[2])


C = CENTER


class PlaneTests(unittest.TestCase):
    def test_empty_table(self):
        t = table_of(render([]))
        self.assertGreater(t[0][2], 0.999)                                 # 위를 향함
        self.assertAlmostEqual(z_at(t, C[0], C[1]), TABLE_Z, places=1)

    def test_big_box_top_is_not_the_table(self):
        """화면의 40%를 덮은 큰 상자 윗면이 아니라 가장 낮은 넓은 면이 작업대."""
        big = (430.0, -150.0, 260, 400, 60)
        can = (268.0, -150.0, 40, 60, 30)
        self.assertAlmostEqual(z_at(table_of(render([big, can])), 300.0, -150.0), TABLE_Z, places=1)

    def test_corrugated_table_uses_rib_tops(self):
        """골 깊이 약 10mm인 금속판: 물건이 놓이는 솟은 면이 작업대, 골 바닥이 아니다."""
        ribs = [(x, C[1], 25, 600, 10) for x in np.arange(150.0, 620.0, 35.0)]
        obj = (C[0] + 2.5, C[1], 40, 40, 30, TABLE_Z + 10)
        self.assertAlmostEqual(z_at(table_of(render(ribs + [obj])), C[0], C[1]), TABLE_Z + 10, places=1)

    def test_thin_wide_object_is_not_the_table(self):
        """얇고 넓은 물건(높이 8mm)이 작업대 층으로 잡히면 안 된다."""
        self.assertAlmostEqual(z_at(table_of(render([(C[0], C[1], 70, 140, 8)])), C[0], C[1]), TABLE_Z, places=1)

    def test_fit_plane_ignores_boxes(self):
        t = table_of(render(BOXES))
        self.assertGreater(t[0][2], 0.999)
        self.assertAlmostEqual(z_at(t, C[0], C[1]), TABLE_Z, places=1)


class DepthTests(unittest.TestCase):
    def test_median_ignores_invalid(self):
        d = np.full((20, 20), 400.0, np.float32)
        d[10, 10] = np.nan
        d[9, 9] = 0.0
        d[11, 11] = 900.0
        self.assertAlmostEqual(vision.depth_at(d, 10, 10), 400.0)

    def test_mostly_invalid_gives_none(self):
        d = np.full((20, 20), np.nan, np.float32)
        d[10, 10] = 400.0
        self.assertIsNone(vision.depth_at(d, 10, 10))

    def test_edge_pixel(self):
        d = np.full((20, 20), 400.0, np.float32)
        self.assertAlmostEqual(vision.depth_at(d, 0, 19), 400.0)


class GeometryTests(unittest.TestCase):
    def test_pixel_to_cam(self):
        np.testing.assert_allclose(vision.pixel_to_cam(637.53, 535.47, 400.0, K), [0, 0, 400.0], atol=1e-9)
        p = vision.pixel_to_cam(637.53 + 180.973, 535.47, 400.0, K)
        np.testing.assert_allclose(p, [40.0, 0, 400.0], atol=1e-6)

    def test_camera_looks_down_from_real_pose(self):
        """실측 X로 보면 카메라 광축은 아래(−Z)를 향하고, 카메라는 플랜지 면보다 위에 있다."""
        T_cam = hm.wrist_T(FLANGE, 4.0, 1) @ X
        self.assertLess(T_cam[2, 2], -0.95)
        self.assertGreater(T_cam[2, 3], FLANGE[2, 3] + 80)

    def test_pointing_pose_looks_down_through_target(self):
        target = np.array([300.0, -200.0, -20.0])
        pos, ori = vision.pointing_pose(target, 150.0, -110.65)
        T = hm.pose_to_T(pos, ori)
        np.testing.assert_allclose(T[:3, 2], [0, 0, -1], atol=1e-9)      # 플랜지 Z가 아래
        np.testing.assert_allclose(T[:3, 3] + 150.0 * T[:3, 2], target, atol=1e-9)


class TipOffsetTests(unittest.TestCase):
    """그리퍼 끝이 플랜지 축에서 (dx, dy)만큼 벗어나 있으면 그만큼 플랜지를 반대로 옮긴다."""

    def test_fingertip_lands_above_target(self):
        target = np.array([375.2, -131.9, -11.1])
        offset = (-4.7, 1.8)
        pos, ori = vision.pointing_pose(target, 120.0, -110.65, offset)
        tip = (hm.pose_to_T(pos, ori) @ [offset[0], offset[1], 80.0, 1])[:3]
        np.testing.assert_allclose(tip, target + [0, 0, 40.0], atol=1e-9)

    def test_default_offset_matches_observation(self):
        """데모 현장 실측: 홈 rz −110.65°에서 여러 코너 모두 플랜지를 화면 오른쪽(베이스 −Y)으로 5mm 더 보내야 맞았다."""
        target = np.array([375.2, -131.9, -11.1])
        pos, _ = vision.pointing_pose(target, 120.0, -110.65, vision.TIP_OFFSET)
        np.testing.assert_allclose(np.subtract(pos[:2], target[:2]), [0.0, -5.0], atol=0.1)

    def test_offset_turns_with_flange(self):
        target = np.array([375.2, -131.9, -11.1])
        a, _ = vision.pointing_pose(target, 120.0, -110.65, vision.TIP_OFFSET)
        b, _ = vision.pointing_pose(target, 120.0, -110.65 + 180.0, vision.TIP_OFFSET)
        np.testing.assert_allclose(np.subtract(b[:2], target[:2]), [0.0, 5.0], atol=0.1)
        self.assertAlmostEqual(a[2], b[2])


class CheckTests(unittest.TestCase):
    LIMITS = dict(z_floor=80.0, min_reach=200.0, max_reach=440.0, home=[285.0, -150.0, 315.0], max_travel=400.0)

    def test_ok(self):
        self.assertEqual(vision.check_pointing([300.0, -200.0, 130.0], **self.LIMITS), [])

    def test_problems(self):
        self.assertTrue(vision.check_pointing([100.0, -50.0, 130.0], **self.LIMITS))    # 베이스 가까이
        self.assertTrue(vision.check_pointing([450.0, -200.0, 130.0], **self.LIMITS))   # 멀리
        self.assertTrue(vision.check_pointing([300.0, -200.0, 50.0], **self.LIMITS))    # 너무 낮음
        far = dict(self.LIMITS, max_travel=100.0)
        self.assertTrue(vision.check_pointing([300.0, -300.0, 130.0], **far))          # 홈에서 멀리


class LoadTests(unittest.TestCase):
    def test_load_hand_eye(self):
        data = {"mount": "wrist+", "q6_sign": 1, "hand_to_camera": {"matrix": X.tolist()}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            X2, sign = vision.load_mount(path)
        np.testing.assert_allclose(X2, X)
        self.assertEqual(sign, 1)

    def test_flange_mount_has_no_sign(self):
        data = {"mount": "flange", "q6_sign": None, "hand_to_camera": {"matrix": X.tolist()}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            _, sign = vision.load_mount(path)
        self.assertIsNone(sign)
        T = vision.camera_T(*hm.T_to_pose(FLANGE), 30.0, (X, None))       # 플랜지 장착: 6축 각도와 무관
        np.testing.assert_allclose(T, FLANGE @ X, atol=1e-9)

    def test_camera_T_uses_given_mount(self):
        Xm = hm.pose_to_T([24.0, -93.0, -102.7], [0.0, -5.7, 0.0])
        pos, ori = hm.T_to_pose(FLANGE)
        np.testing.assert_allclose(vision.camera_T(pos, ori, 30.0, (Xm, 1)), hm.wrist_T(FLANGE, 30.0, 1) @ Xm,
                                   atol=1e-9)


if __name__ == "__main__":
    unittest.main()