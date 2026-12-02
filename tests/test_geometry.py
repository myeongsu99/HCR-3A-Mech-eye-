"""자세·회전 계산(R = Rz·Ry·Rx), 보간, 6축 하우징 장착 좌표."""
import math
import os
import unittest

import numpy as np

from trashsort.core import geometry as hm

REAL_POSE = ([426.41, -174.46, 231.30], [-179.41, 9.55, -102.29])   # 실측 플랜지 자세


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class EulerTests(unittest.TestCase):
    def test_roundtrip(self):
        for ori in ([0, 0, 0], [10, -20, 30], [-179.41, 9.55, -102.29], [170, 45, -170]):
            R = hm.euler_to_R(*ori)
            back = hm.R_to_euler(R)
            self.assertLess(rot_err_deg(R, hm.euler_to_R(*back)), 1e-9)

    def test_order_is_rz_ry_rx(self):
        R = hm.euler_to_R(90, 0, 0)          # x축 90°: y -> z
        np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, 1], atol=1e-12)
        R = hm.euler_to_R(90, 0, 90)         # 먼저 x 90°, 다음 고정축 z 90°
        np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)

    def test_pose_roundtrip(self):
        T = hm.pose_to_T(*REAL_POSE)
        pos, ori = hm.T_to_pose(T)
        np.testing.assert_allclose(pos, REAL_POSE[0], atol=1e-9)
        self.assertLess(rot_err_deg(T[:3, :3], hm.euler_to_R(*ori)), 1e-9)


class InterpolateTests(unittest.TestCase):
    def setUp(self):
        self.start = hm.pose_to_T(*REAL_POSE)

    def test_interpolate_respects_limits(self):
        goals = [hm.pose_to_T([231.9, -122.1, 395.1], [180.0, 0.0, -110.65]),
                 hm.pose_to_T([500.0, -40.0, 265.0], [160.0, 20.0, -80.0])]
        for depth in (0.0, 500.0):
            for b in goals:
                steps = hm.interpolate(self.start, b, depth, max_mm=80, max_deg=20)
                np.testing.assert_allclose(steps[-1], b, atol=1e-9)
                prev = self.start
                for T in steps:
                    self.assertLessEqual(np.linalg.norm(T[:3, 3] - prev[:3, 3]), 80 + 1e-6)
                    pa, pb = hm.T_to_pose(prev)[1], hm.T_to_pose(T)[1]
                    self.assertLessEqual(max(hm.angle_diff(x, y) for x, y in zip(pa, pb)), 20 + 1e-6)
                    prev = T

    def test_interpolate_same_pose_is_empty(self):
        self.assertEqual(hm.interpolate(self.start, self.start, 500.0, 80, 20), [])


class WristMountTests(unittest.TestCase):
    def test_wrist_frame_ignores_joint6_spin(self):
        T = hm.pose_to_T(*REAL_POSE)
        for sign in (1, -1):
            spun = T @ hm.rotz_T(10.0)                       # 플랜지만 10° 돌리면 6축이 10°·sign 바뀐다
            np.testing.assert_allclose(hm.wrist_T(spun, 30.0 + 10.0 * sign, sign), hm.wrist_T(T, 30.0, sign),
                                       atol=1e-9)

    def test_mount_names(self):
        self.assertEqual(hm.MOUNTS, {"flange": None, "wrist+": 1, "wrist-": -1})


@unittest.skipUnless(os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spike", "gui")),
                     "시제품(spike/) 없음")
class PrototypeParityTests(unittest.TestCase):
    """시제품(spike/)과 같은 값을 내는지. 시제품이 남아 있는 동안만."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        import os
        import sys
        here = os.path.dirname(os.path.abspath(__file__))
        spike = os.path.join(here, "..", "spike")
        sys.path[:0] = [os.path.join(spike, "gui"), os.path.join(spike, "calib")]
        cls.old_kin = importlib.import_module("kin")
        cls.old_hm = importlib.import_module("handeye_math")

    def test_kin_matches_prototype(self):
        from trashsort.core import kin
        from trashsort.drivers.hcr3a import HCR3A_MODEL
        rng = np.random.default_rng(0)
        for _ in range(20):
            q = rng.uniform(-170, 170, 6)
            np.testing.assert_allclose(kin.fk(HCR3A_MODEL, q), self.old_kin.fk(q), atol=1e-9)
        self.assertEqual(HCR3A_MODEL.home_joint, self.old_kin.HOME_JOINT)

    def test_interpolate_matches_prototype(self):
        a = hm.pose_to_T(*REAL_POSE)
        b = hm.pose_to_T([231.9, -122.1, 395.1], [180.0, 0.0, -110.65])
        new, old = hm.interpolate(a, b, 0.0, 80, 20), self.old_hm.interpolate(a, b, 0.0, 80, 20)
        self.assertEqual(len(new), len(old))
        for x, y in zip(new, old):
            np.testing.assert_allclose(x, y, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
