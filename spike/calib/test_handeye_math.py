"""실행: .\.venv\Scripts\python.exe -m unittest spike/calib/test_handeye_math.py"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handeye_math as hm  # noqa: E402

REAL_POSE = ([426.41, -174.46, 231.30], [-179.41, 9.55, -102.29])  # 2026-11-12 실측 플랜지 자세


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


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.start = hm.pose_to_T(*REAL_POSE)
        self.depth = 500.0

    def test_pivot_stays_fixed(self):
        """회전 중심점이 베이스에서 그대로이고, 플랜지 좌표로도 Z축 위에 있다 = 화면에서 같은 자리."""
        pivot = (self.start @ [0, 0, self.depth, 1])[:3]
        for view in hm.default_views():
            T = hm.view_pose(self.start, self.depth, view)
            local = (np.linalg.inv(T) @ np.append(pivot, 1))[:3]
            np.testing.assert_allclose(local, [0, 0, self.depth - view.dz], atol=1e-9)

    def test_views_are_diverse(self):
        views = hm.default_views()
        self.assertGreaterEqual(len(views), 15)
        tilts = [rot_err_deg(self.start[:3, :3], hm.view_pose(self.start, self.depth, v)[:3, :3]) for v in views]
        self.assertGreaterEqual(max(tilts), 20)
        self.assertLessEqual(max(tilts), 40)

    def test_interpolate_respects_limits(self):
        poses = [self.start] + [hm.view_pose(self.start, self.depth, v) for v in hm.default_views()] + [self.start]
        for a, b in zip(poses, poses[1:]):
            steps = hm.interpolate(a, b, self.depth, max_mm=80, max_deg=20)
            np.testing.assert_allclose(steps[-1], b, atol=1e-9)
            prev = a
            for T in steps:
                self.assertLessEqual(np.linalg.norm(T[:3, 3] - prev[:3, 3]), 80 + 1e-6)
                pa, pb = hm.T_to_pose(prev)[1], hm.T_to_pose(T)[1]
                self.assertLessEqual(max(hm.angle_diff(x, y) for x, y in zip(pa, pb)), 20 + 1e-6)
                prev = T

    def test_interpolate_same_pose_is_empty(self):
        self.assertEqual(hm.interpolate(self.start, self.start, self.depth, 80, 20), [])

    def test_check_targets_reports_low_and_far(self):
        low = self.start.copy()
        low[2, 3] -= 200
        far = self.start.copy()
        far[0, 3] = 700
        problems = hm.check_targets([self.start, low, far], z_floor=self.start[2, 3] - 100, max_reach=630)
        self.assertEqual([i for i, _ in problems], [1, 2])


class SolveTests(unittest.TestCase):
    def make_samples(self, noise=0.0, seed=0):
        rng = np.random.default_rng(seed)
        X = hm.pose_to_T([12.0, -55.0, 70.0], [2.0, -1.5, 91.0])     # 플랜지 -> 카메라 (가짜 정답)
        base_board = hm.pose_to_T([450.0, -150.0, -200.0], [0.0, 0.0, 30.0])
        start = hm.pose_to_T(*REAL_POSE)
        samples = []
        for view in hm.default_views():
            T_bf = hm.view_pose(start, 520.0, view)
            T_cb = np.linalg.inv(T_bf @ X) @ base_board
            if noise:
                T_cb = T_cb @ hm.pose_to_T(rng.normal(0, noise, 3), rng.normal(0, noise / 10, 3))
            samples.append((T_bf, T_cb))
        return X, base_board, samples

    def test_recovers_exact(self):
        X, base_board, samples = self.make_samples()
        result = hm.solve(samples)
        best = result["best"]
        np.testing.assert_allclose(result["methods"][best]["X"][:3, 3], X[:3, 3], atol=1e-3)
        self.assertLess(rot_err_deg(result["methods"][best]["X"][:3, :3], X[:3, :3]), 1e-3)
        self.assertLess(result["methods"][best]["spread_mm"], 1e-3)

    def test_noise_gives_small_spread(self):
        X, _, samples = self.make_samples(noise=0.3)
        result = hm.solve(samples)
        m = result["methods"][result["best"]]
        self.assertLess(np.linalg.norm(m["X"][:3, 3] - X[:3, 3]), 3.0)
        self.assertLess(m["spread_mm"], 2.0)


if __name__ == "__main__":
    unittest.main()
