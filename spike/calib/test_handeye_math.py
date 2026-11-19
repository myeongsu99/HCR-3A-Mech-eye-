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

    def test_views_do_not_spin(self):
        """플랜지 Z축 회전은 6축만 돌린다. 카메라는 6축 하우징에 있어 그대로이므로 쓸모없는 이동이다."""
        self.assertTrue(all(v.spin == 0 for v in hm.default_views()))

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

    def test_check_targets_reports_too_close_to_base(self):
        """11-17 실물: 반경 151mm 목표를 컨트롤러가 '특이점'으로 거부했다(199mm는 됨)."""
        near = self.start.copy()
        near[:2, 3] = [123.4, -88.1]
        problems = hm.check_targets([self.start, near], z_floor=0, max_reach=630, min_reach=180)
        self.assertEqual([i for i, _ in problems], [1])

    def test_plan_reduces_tilt_to_stay_in_band(self):
        """11-17 실물: 반경 477·502·528mm 목표가 거부됐다. 시작 355mm, 계획 반경 246–537mm였던 경우."""
        start = hm.pose_to_T([355.5, -154.6, 315.9], [-175.8, 0.6, -95.2])
        plan = hm.plan_views(start, 333.0, hm.default_views(), z_floor=166, max_reach=440, min_reach=200)
        self.assertEqual(len(plan), len(hm.default_views()))
        used = [p for p in plan if p.T is not None]
        self.assertEqual(len(used), len(plan))
        for p in used:
            self.assertTrue(200 <= math.hypot(*p.T[:2, 3]) <= 440)
            self.assertLessEqual(p.view.tilt, p.wanted.tilt)
            np.testing.assert_allclose(p.T, hm.view_pose(start, 333.0, p.view), atol=1e-9)
        self.assertTrue(any(p.view.tilt < p.wanted.tilt for p in used))

    def test_plan_keeps_views_that_fit(self):
        start = hm.pose_to_T([300.0, -100.0, 300.0], [180.0, 0.0, -90.0])
        plan = hm.plan_views(start, 200.0, hm.default_views(), z_floor=100, max_reach=440, min_reach=200)
        self.assertTrue(all(p.view == p.wanted for p in plan))

    def test_route_goes_via_when_direct_path_leaves_band(self):
        a = hm.pose_to_T([400.0, 0.0, 300.0], [180.0, 0.0, 0.0])
        b = hm.pose_to_T([440.0, 0.0, 300.0], [180.0, 0.0, 0.0])
        via = hm.pose_to_T([400.0, -100.0, 300.0], [180.0, 0.0, 0.0])

        def ok(T):
            return not (abs(T[1, 3]) < 1 and 405 < T[0, 3] < 435)
        steps = hm.route(a, b, via, 300.0, ok, max_mm=10, max_deg=20)
        self.assertTrue(any(abs(s[1, 3]) > 50 for s in steps))
        np.testing.assert_allclose(steps[-1], b, atol=1e-9)
        direct = hm.route(a, b, via, 300.0, lambda T: True, 10, 20)
        self.assertTrue(all(abs(s[1, 3]) < 1e-9 for s in direct))
        self.assertIsNone(hm.route(a, b, via, 300.0, lambda T: T[0, 3] < 420, 10, 20))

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


class WristMountTests(unittest.TestCase):
    """카메라가 6축 하우징(플랜지 위)에 달려 6축을 돌려도 같이 돌지 않는 경우."""

    def make_records(self, sign, seed=1):
        rng = np.random.default_rng(seed)
        X = hm.pose_to_T([95.0, -30.0, -90.0], [1.0, -2.0, 88.0])   # 하우징 좌표 -> 카메라 (가짜 정답)
        base_board = hm.pose_to_T([450.0, -150.0, -200.0], [0.0, 0.0, 30.0])
        start = hm.pose_to_T(*REAL_POSE)
        records = []
        for view in hm.default_views():
            T_bf = hm.view_pose(start, 330.0, view)
            q6 = float(rng.uniform(-60, 60))                  # IK가 정하는 6축 각도
            T_cb = np.linalg.inv(hm.wrist_T(T_bf, q6, sign) @ X) @ base_board
            records.append((T_bf, q6, T_cb))
        return X, records

    def test_wrist_frame_ignores_joint6_spin(self):
        T = hm.pose_to_T(*REAL_POSE)
        for sign in (1, -1):
            spun = T @ hm.rotz_T(10.0)                       # 플랜지만 10° 돌리면 6축이 10°·sign 바뀐다
            np.testing.assert_allclose(hm.wrist_T(spun, 30.0 + 10.0 * sign, sign), hm.wrist_T(T, 30.0, sign),
                                       atol=1e-9)

    def test_picks_sign_and_recovers_X(self):
        for sign, name in ((1, "wrist+"), (-1, "wrist-")):
            X, records = self.make_records(sign)
            out = hm.solve_mount(records)
            self.assertEqual(out["mount"], name)
            m = out["results"][name]["methods"][out["results"][name]["best"]]
            np.testing.assert_allclose(m["X"][:3, 3], X[:3, 3], atol=1e-3)
            self.assertLess(rot_err_deg(m["X"][:3, :3], X[:3, :3]), 1e-3)

    def test_flange_model_fails_for_wrist_camera(self):
        _, records = self.make_records(1)
        out = hm.solve_mount(records)
        flange = out["results"]["flange"]
        self.assertGreater(flange["methods"][flange["best"]]["spread_mm"], 10.0)

    def test_only_given_mount_is_solved(self):
        _, records = self.make_records(-1)
        out = hm.solve_mount(records, mounts=["wrist-"])
        self.assertEqual(list(out["results"]), ["wrist-"])


if __name__ == "__main__":
    unittest.main()
