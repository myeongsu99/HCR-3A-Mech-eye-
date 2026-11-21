"""실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s spike/vision -t spike/vision -p "test_*.py"

집어서 통에 넣기 한 사이클의 순서·자세(로봇 없이). 그리퍼는 가정값(HCR-3A_정리.md 8절).
"""
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "point"), os.path.join(HERE, "..", "calib")]
import grasp_plan as gp  # noqa: E402
import gripper as gr  # noqa: E402
import handeye_math as hm  # noqa: E402
import pick_place as pp  # noqa: E402

HOME = ([231.9, -122.1, 395.1], [180.0, 0.0, -110.65])
HOME_T = hm.pose_to_T(*HOME)
CAN = gp.Grasp(0, "can", np.array([300.0, -60.0, 13.8]), 30.0, 63.0, state="clear")
CUP = gp.Grasp(1, "paper_cup", np.array([380.0, -90.0, 18.3]), 90.0, 68.0, state="clear")


def cfg(**kw):
    return pp.PickConfig(**dict(dict(tip_offset=(0.0, 0.0)), **kw))


def flange_z(T):
    return float(T[2, 3])


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.steps, self.problems = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)

    def test_order(self):
        kinds = [s.kind for s in self.steps]
        self.assertEqual(kinds, ["move", "open", "move", "close", "move", "move", "move", "open", "move", "move",
                                 "check", "move"])
        self.assertEqual(self.problems, [])

    def test_grasp_pose(self):
        down = self.steps[2].poses[-1]                         # 잡는 높이까지 내려간 자세
        self.assertAlmostEqual(flange_z(down), 13.8 + pp.PickConfig().tool_len, places=6)
        pos, ori = hm.T_to_pose(down)
        np.testing.assert_allclose(pos[:2], CAN.center[:2], atol=1e-6)
        self.assertAlmostEqual(ori[2], gp.yaw_to_rz(30.0, -110.65), places=4)

    def test_descend_and_lift_are_vertical(self):
        for k in (2, 4):
            xy = [T[:2, 3] for T in self.steps[k].poses]
            np.testing.assert_allclose(xy, [xy[0]] * len(xy), atol=1e-6)

    def test_open_width_and_force(self):
        self.assertAlmostEqual(self.steps[1].arg, CAN.open_w + pp.PickConfig().open_extra)
        self.assertEqual(self.steps[3].arg, "strong")
        steps, _ = pp.pick_sequence(CUP, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)
        self.assertEqual(steps[3].arg, "gentle")                # 종이컵은 약하게

    def test_goes_to_class_bin(self):
        drop = self.steps[6].poses[-1]
        np.testing.assert_allclose(drop[:2, 3], pp.DEFAULT_BINS["can"].point[:2], atol=1e-6)
        steps, _ = pp.pick_sequence(CUP, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)
        np.testing.assert_allclose(steps[6].poses[-1][:2, 3], pp.DEFAULT_BINS["paper_cup"].point[:2], atol=1e-6)

    def test_transit_clears_bins_and_objects(self):
        c = pp.PickConfig()
        lift_top = flange_z(self.steps[4].poses[-1]) - c.tool_len   # 손가락 끝 높이
        self.assertGreaterEqual(lift_top, c.bin_top + c.transit_clear - 1e-6)
        steps, _ = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=200.0)
        self.assertGreaterEqual(flange_z(steps[4].poses[-1]) - c.tool_len, 200.0 + c.transit_clear - 1e-6)

    def test_ends_at_home(self):
        np.testing.assert_allclose(self.steps[-1].poses[-1], HOME_T, atol=1e-6)


class AirTests(unittest.TestCase):
    def test_air_raises_every_pose_but_home(self):
        base, _ = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)
        air, problems = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(air=100.0), object_top=40.0)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(flange_z(air[2].poses[-1]), flange_z(base[2].poses[-1]) + 100.0, places=6)
        self.assertAlmostEqual(flange_z(air[6].poses[-1]), flange_z(base[6].poses[-1]) + 100.0, places=6)
        np.testing.assert_allclose(air[-1].poses[-1], HOME_T, atol=1e-6)

    def test_default_bins_reachable_for_both_samples(self):
        for g in (CAN, CUP):
            for air in (0.0, 100.0):
                _, problems = pp.pick_sequence(g, HOME_T, pp.DEFAULT_BINS, cfg(air=air), object_top=60.0)
                self.assertEqual(problems, [], (g.cls, air))


class AroundBaseTests(unittest.TestCase):
    def test_transit_goes_around_base(self):
        """통이 반대쪽(+y)에 있으면 직선은 베이스 옆(반경 200 안)을 지난다 → 베이스 둘레로 돌아간다."""
        bins = dict(pp.DEFAULT_BINS, plastic_bottle=pp.Bin(np.array([150.0, 230.0, 170.0]), -110.65))
        g = gp.Grasp(0, "plastic_bottle", np.array([200.0, -80.0, 19.5]), 0.0, 75.0, state="clear")
        steps, problems = pp.pick_sequence(g, HOME_T, bins, cfg(), object_top=60.0)
        self.assertEqual(problems, [])
        self.assertEqual(len(steps), 12)
        for k in (5, 8, 9, 11):                                 # 통 위로, 통 위로(놓은 뒤), 확인 자세로, 홈으로
            r = [float(np.hypot(*T[:2, 3])) for T in steps[k].poses]
            self.assertGreaterEqual(min(r), 200.0, steps[k].label)
        np.testing.assert_allclose(steps[5].poses[-1][:2, 3], [150.0, 230.0], atol=1e-6)


def camera_at(T):
    """확인 자세(플랜지) → 추정 카메라 자세. 실제 실행에서는 로봇이 알려주는 6축 각도를 쓴다."""
    X, sign = pp.load_mount()
    return hm.wrist_T(T, pp.estimate_q6(T, HOME_T, pp.HOME_Q6, sign), sign) @ X


def in_image(p, T_cam):
    import grasp_view as gv
    u, v = gv.project(p, gv.K_TEXTURE, T_cam)
    return 0 <= u < 1280 and 0 <= v < 1024


class CheckPoseTests(unittest.TestCase):
    """놓은 뒤 카메라를 담는 통 위로 옮겨 한 장 찍는 '확인 자세'."""

    def test_check_after_drop_then_home(self):
        steps, problems = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)
        self.assertEqual(problems, [])
        self.assertEqual([s.kind for s in steps][7:],
                         ["open", "move", "move", "check", "move"])     # 놓기, 통 위로, 확인 자세로, 확인, 홈으로
        self.assertEqual(steps[10].arg, "can")
        np.testing.assert_allclose(steps[9].poses[-1], pp.check_pose(pp.DEFAULT_BINS["can"], HOME_T, cfg()), atol=1e-6)
        np.testing.assert_allclose(steps[-1].poses[-1], HOME_T, atol=1e-6)

    def test_can_turn_off(self):
        steps, _ = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(check_drop=False), object_top=40.0)
        self.assertNotIn("check", [s.kind for s in steps])
        self.assertEqual(len(steps), 10)

    def test_q6_estimate_is_exact_at_home(self):
        self.assertAlmostEqual(pp.estimate_q6(HOME_T, HOME_T, pp.HOME_Q6, 1), pp.HOME_Q6, places=9)

    def test_q6_estimate_matches_recorded_robot(self):
        """손눈 보정 때 로봇이 알려 준 실제 6축 각도(수직에 가까운 자세)와 2° 안."""
        for pos, ori, q6 in (([246.7, -149.1, 302.1], [178.2, -0.2, -94.2], 4.1),
                             ([285.0, -150.0, 315.0], [-180.0, 0.0, -110.6], 20.4),
                             ([331.2, -152.3, 312.0], [-171.9, 0.6, -95.2], 4.6)):
            self.assertAlmostEqual(pp.estimate_q6(hm.pose_to_T(pos, ori), HOME_T, pp.HOME_Q6, 1), q6, delta=2.0)

    def test_camera_centered_over_bin_at_check_height(self):
        """카메라 광축이 통 바닥 가운데를 지나고, 카메라는 통 바닥에서 check_height 위(반경이 되는 통)."""
        c = cfg()
        for cls in ("can", "paper_cup"):
            b = pp.DEFAULT_BINS[cls]
            C = camera_at(pp.check_pose(b, HOME_T, c))
            t = (c.bin_floor - C[2, 3]) / C[2, 2]
            hit = C[:3, 3] + t * C[:3, 2]
            np.testing.assert_allclose(hit[:2], b.point[:2], atol=1.0, err_msg=cls)
            self.assertAlmostEqual(C[2, 3] - c.bin_floor, c.check_height, delta=1.0)

    def test_whole_bin_in_view_and_reachable_for_every_bin(self):
        """베이스에 가까운 통(페트병)은 플랜지를 반경 안쪽으로 못 넣어 가운데에서 벗어나도 통 전체가 화면 안."""
        c = cfg()
        for cls, b in pp.DEFAULT_BINS.items():
            T = pp.check_pose(b, HOME_T, c)
            self.assertGreaterEqual(float(np.hypot(*T[:2, 3])), 200.0 + pp.AROUND_MARGIN - 1e-6, cls)
            C = camera_at(T)
            h = c.bin_half
            for dx in (-h, h):
                for dy in (-h, h):
                    for z in (c.bin_floor, c.bin_top):
                        self.assertTrue(in_image([b.point[0] + dx, b.point[1] + dy, z], C), (cls, dx, dy, z))

    def test_every_bin_reachable_with_check(self):
        for g in (CAN, CUP, gp.Grasp(0, "plastic_bottle", np.array([300.0, -60.0, 19.5]), 0.0, 75.0, state="clear")):
            for air in (0.0, 100.0):
                _, problems = pp.pick_sequence(g, HOME_T, pp.DEFAULT_BINS, cfg(air=air), object_top=60.0)
                self.assertEqual(problems, [], (g.cls, air))


class DropVerdictTests(unittest.TestCase):
    B = pp.Bin(np.array([170.0, -360.0, 135.0]), -110.65)

    def test_counts_only_inside_bin(self):
        items = [("can", [170.0, -360.0, 20.0]), ("can", [240.0, -300.0, 20.0]),        # 구석(안)
                 ("can", [260.0, -360.0, 20.0]),                                           # 통 밖
                 ("paper_cup", [150.0, -380.0, 20.0])]
        self.assertEqual(pp.bin_contents(items, self.B, 80.0), {"can": 2, "paper_cup": 1})

    def test_verdict(self):
        self.assertEqual(pp.drop_verdict("can", {"can": 1}, None), "in")
        self.assertEqual(pp.drop_verdict("can", {"can": 3}, 2), "in")
        self.assertEqual(pp.drop_verdict("can", {"can": 2}, 2), "unchanged")     # 다른 물건 밑에 가렸거나 안 들어감
        self.assertEqual(pp.drop_verdict("can", {"paper_cup": 1}, None), "missing")
        self.assertEqual(pp.drop_verdict("can", {}, 2), "missing")


class SafetyTests(unittest.TestCase):
    def test_real_mode_needs_real_gripper(self):
        with self.assertRaises(ValueError):
            pp.check_mode(real=True, gripper=gr.FakeGripper(delay=0.0))
        pp.check_mode(real=False, gripper=gr.FakeGripper(delay=0.0))   # 공중 연습은 됨

    def test_fake_gripper_records(self):
        g = gr.FakeGripper(delay=0.0)
        g.open(73.0)
        g.close("gentle")
        self.assertEqual(g.log, [("open", 73.0), ("close", "gentle")])


class BinTests(unittest.TestCase):
    def test_teach_round_trip_and_file(self):
        """펜던트로 통 위에 둔 플랜지 자세 → 손가락 끝 놓는 점, 저장 후 다시 읽기."""
        c = cfg(tip_offset=(-4.68, 1.76))
        point = np.array([130.0, -300.0, 177.0])
        import pointing as pt
        pos, ori = pt.pointing_pose(point, c.tool_len, -110.65, c.tip_offset)
        b = pp.bin_from_flange(pos, ori, c)
        np.testing.assert_allclose(b.point, point, atol=1e-6)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bins.json")
            pp.save_bins(path, {"can": b})
            back = pp.load_bins(path)
            np.testing.assert_allclose(back["can"].point, point)
            self.assertIn("paper_cup", back)                     # 저장 안 한 통은 기본값


if __name__ == "__main__":
    unittest.main()
