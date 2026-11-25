"""실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s spike/gui -t spike/gui -p "test_kin.py"

HCR-3A 순·역기구학(CAD 치수, Body HCR3A R00 3D.stp). 11-25 실물 관절·플랜지 쌍과 컨트롤러 거부 자세로 검증.
"""
import math
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "calib")]
import handeye_math as hm  # noqa: E402
import kin  # noqa: E402

REAL = [  # 11-25 실물(방향 약 180, 0, −110.6)
    ([6.7873, -62.0631, -63.1912, -144.7374, 89.9983, 27.4338], [231.9, -122.1, 395.1]),
    ([11.30, -120.22, -11.16, -138.62, 90.00, 31.95], [455.47, -60.49, 372.51]),
    ([11.1, -138.6, -10.5, -120.9, 90.0, 31.7], [558.4, -42.2, 265.0]),
    ([15.9, -106.7, -25.1, -138.2, 90.0, 36.5], [418.5, -35.4, 390.0]),
    ([-36.8, -117.6, -9.5, -142.8, 90.0, -16.1], [240.0, -365.0, 390.0]),
    ([-40.6, -85.6, -48.6, -135.8, 90.0, -20.0], [152.1, -326.4, 390.0]),
]
TILTED = ([-0.08908715578589109, -51.262696521116965, -93.54227500386759, -126.99297914410583, 89.93886815439356,
           4.079191000154651],
          [246.69127082716702, -149.1459282268719, 302.0774983030641],
          [178.21094448773235, -0.18882385100964147, -94.16437066760271])
ORI = [180.0, 0.0, -110.65]


def rot_deg(A, B):
    R = A[:3, :3].T @ B[:3, :3]
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


class FkTests(unittest.TestCase):
    def test_fk_matches_real_within_1mm(self):
        for q, pos in REAL:
            self.assertLess(np.linalg.norm(kin.fk(q)[:3, 3] - pos), 1.0, q)

    def test_fk_orientation_matches_tilted_sample(self):
        q, pos, ori = TILTED
        T = kin.fk(q)
        self.assertLess(np.linalg.norm(T[:3, 3] - pos), 1.0)
        self.assertLess(rot_deg(T, hm.pose_to_T(pos, ori)), 0.5)

    def test_link_frames_last_is_fk_and_first_is_identity(self):
        q = REAL[0][0]
        F = kin.link_frames(q)
        self.assertEqual(len(F), 7)
        np.testing.assert_allclose(F[0], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(F[-1], kin.fk(q), atol=1e-9)


class IkTests(unittest.TestCase):
    def test_ik_round_trip(self):
        for q, _ in REAL:
            sol = kin.ik(kin.fk(q), np.array(q) + 3.0)
            self.assertIsNotNone(sol, q)
            np.testing.assert_allclose(sol, q, atol=0.05)

    def test_refused_poses_have_no_solution(self):
        """11-25 컨트롤러가 'singular points'로 거부한 자세."""
        for pos, q0 in (([152.2, -326.5, 447.3], [-40.6, -85.6, -48.6, -135.8, 90, -20]),
                        ([423, -77, 447], [15.9, -106.7, -25.1, -138.2, 90, 36.5]),
                        ([568.4, -42.9, 265], [11.1, -138.6, -10.5, -120.9, 90, 31.7])):
            self.assertIsNone(kin.ik(hm.pose_to_T(pos, ORI), q0), pos)


class CheckTests(unittest.TestCase):
    def real_path(self):
        return hm.interpolate(hm.pose_to_T(REAL[0][1], ORI), hm.pose_to_T([418.5, -35.4, 390.0], ORI), 0.0, 80.0, 20.0)

    def test_check_poses_flags_unreachable_and_passes_real_path(self):
        problems, sols = kin.check_poses(self.real_path(), kin.HOME_JOINT)
        self.assertEqual(problems, [])
        self.assertEqual(len(sols), len(self.real_path()))
        problems, _ = kin.check_poses(self.real_path() + [hm.pose_to_T([152.2, -326.5, 447.3], ORI)], kin.HOME_JOINT)
        self.assertTrue(problems)
        self.assertTrue(any("닿지 않음" in p for p in problems), problems)

    def test_check_poses_flags_straight_elbow(self):
        q = [11.1, -138.6, -3.0, -120.9, 90.0, 31.7]
        problems, _ = kin.check_poses([kin.fk(q)], q)
        self.assertTrue(any("펴짐" in p for p in problems), problems)

    def test_check_poses_flags_big_joint_jump(self):
        q = list(kin.HOME_JOINT)
        q[0] += 40.0
        problems, _ = kin.check_poses([kin.fk(q)], kin.HOME_JOINT)
        self.assertTrue(any("관절" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
