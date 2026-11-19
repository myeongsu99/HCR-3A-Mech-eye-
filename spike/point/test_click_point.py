"""실행: .\.venv\Scripts\python.exe -m unittest spike/point/test_click_point.py"""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import click_point as cp  # noqa: E402
import handeye_math as hm  # noqa: E402
import pointing as pt  # noqa: E402

K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
X = hm.pose_to_T([24.1, -93.0, -102.7], [-0.43, -5.70, -0.37])
HOME = ([285.0, -150.0, 315.0], [180.0, 0.0, -110.65])
SHOT = SimpleNamespace(position=HOME[0], orientation=HOME[1], joint=[0, 0, 0, 0, 90, 4.0])


def table_depth(table_z=-20.0):
    """작업대(z = table_z 평면)를 홈 자세 카메라에서 본 뎁스 맵."""
    T_cam = hm.wrist_T(hm.pose_to_T(*HOME), SHOT.joint[5], 1) @ X
    v, u = np.mgrid[0:1024, 0:1280]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    d = rays @ T_cam[:3, :3].T
    s = (table_z - T_cam[2, 3]) / d[..., 2]
    return s.astype(np.float32)          # 광축 방향 z = s (ray의 z 성분이 1)


class MakePlanTests(unittest.TestCase):
    def setUp(self):
        self.depth = table_depth()
        self.home_T = hm.pose_to_T(*HOME)

    def test_center_click_points_at_table_below_camera(self):
        plan = cp.make_plan((640, 512), self.depth, SHOT, K, X, 1, 150.0, HOME[0], self.home_T)
        self.assertTrue(plan["ok"], plan.get("problems"))
        self.assertAlmostEqual(plan["base"][2], -20.0, places=3)
        self.assertAlmostEqual(plan["target_pos"][2], 130.0, places=3)
        np.testing.assert_allclose(plan["target_pos"][:2], plan["base"][:2])
        self.assertEqual(plan["target_ori"], [180.0, 0.0, -110.65])

    def test_tip_offset_shifts_flange(self):
        plan = cp.make_plan((640, 512), self.depth, SHOT, K, X, 1, 120.0, HOME[0], self.home_T,
                            offset=pt.TIP_OFFSET)
        self.assertTrue(plan["ok"])
        np.testing.assert_allclose(np.subtract(plan["target_pos"][:2], plan["base"][:2]), [0.0, -5.0], atol=0.1)
        self.assertEqual(plan["tip_offset"], list(pt.TIP_OFFSET))

    def test_no_depth_blocks(self):
        self.depth[:] = np.nan
        plan = cp.make_plan((640, 512), self.depth, SHOT, K, X, 1, 150.0, HOME[0], self.home_T)
        self.assertFalse(plan["ok"])
        self.assertIsNone(plan["base"])

    def test_too_low_blocks(self):
        plan = cp.make_plan((640, 512), self.depth, SHOT, K, X, 1, 100.0, HOME[0], self.home_T)
        self.assertTrue(plan["ok"])                       # 130 - 50 = 80 → 하한과 같음, 허용
        deep = table_depth(-80.0)
        plan = cp.make_plan((640, 512), deep, SHOT, K, X, 1, 100.0, HOME[0], self.home_T)
        self.assertFalse(plan["ok"])
        self.assertTrue(any("높이" in p for p in plan["problems"]))


class KeyTests(unittest.TestCase):
    """한글 입력 상태에서도 키가 먹어야 한다(11-17: h가 안 먹음)."""

    def test_home_keys(self):
        for code in (ord("h"), ord("H"), ord(" "), 0x3157):        # ㅗ = 한글 자판의 h
            self.assertEqual(cp.action_for_key(code), "home", hex(code))

    def test_other_keys(self):
        self.assertEqual(cp.action_for_key(13), "move")
        self.assertEqual(cp.action_for_key(27), "quit")
        for code in (ord("r"), ord("R"), 0x3131):                   # ㄱ = 한글 자판의 r
            self.assertEqual(cp.action_for_key(code), "recapture")
        self.assertIsNone(cp.action_for_key(-1))
        self.assertIsNone(cp.action_for_key(ord("x")))


class HomeTests(unittest.TestCase):
    def test_save_and_load(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "home.json")
            self.assertIsNone(cp.load_home(path))
            cp.save_home(path, *HOME)
            self.assertEqual(cp.load_home(path), (HOME[0], HOME[1]))


if __name__ == "__main__":
    unittest.main()
