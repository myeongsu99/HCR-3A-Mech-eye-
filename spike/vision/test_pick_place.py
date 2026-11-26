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
    @staticmethod
    def vertical():
        return pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)[0]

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


FAR = pp.Bin(np.array([548.4, -41.4, 135.0]), -110.65)          # 11-25: 집는 통 앞 반경 550(페트병)
BOTTLE = gp.Grasp(0, "plastic_bottle", np.array([326.0, -83.0, 19.5]), 0.0, 75.0, state="clear")


class FarBinTests(unittest.TestCase):
    """11-25 실측: 도구 수직이면 플랜지 z 365에서 반경 약 460, z 265에서 560까지(570 거부).
    → 반경 440 밖은 놓는 높이에서만: 안쪽(반경 420)에서 내려간 뒤 수평으로 나가고, 같은 길로 돌아와 올라간다."""
    def seq(self, air=0.0, b=FAR):
        return pp.pick_sequence(BOTTLE, HOME_T, dict(pp.DEFAULT_BINS, plastic_bottle=b), cfg(air=air), object_top=60.0)

    def test_reachable_in_real_and_air(self):
        for air in (0.0, 100.0):
            steps, problems = self.seq(air)
            self.assertEqual(problems, [], air)
            self.assertEqual(len(steps), 12)

    def test_far_check_pose_is_low_and_inside(self):
        """11-25 실물: 확인 자세(플랜지 z 447, 반경 430)는 거부, 반경 420·z 390은 감.
        → 확인 높이를 낮추고(500) 먼 통은 반경 NEAR_R 안에서 찍는다. 카메라가 플랜지보다 바깥이라 통 바닥은 다 보임."""
        c = cfg()
        steps, _ = self.seq(100.0)
        self.assertEqual(steps[10].kind, "check")
        T = steps[9].poses[-1]
        self.assertLessEqual(float(np.hypot(*T[:2, 3])), pp.NEAR_R + 1e-6)
        self.assertLessEqual(flange_z(T), 390.0)
        C = camera_at(T)
        for dx in (-c.bin_half, c.bin_half):
            for dy in (-c.bin_half, c.bin_half):
                self.assertTrue(in_image([FAR.point[0] + dx, FAR.point[1] + dy, c.bin_floor], C), (dx, dy))

    def test_goes_out_only_at_drop_height(self):
        for air in (0.0, 100.0):
            steps, _ = self.seq(air)
            for k in (5, 6, 8, 9):                              # 통 위로, 통 안으로, 통 위로(놓은 뒤), 확인 자세로
                for T in steps[k].poses:
                    if float(np.hypot(*T[:2, 3])) > 440.0 + 1e-6:
                        self.assertLessEqual(flange_z(T), pp.FAR_Z_MAX + 1e-6, steps[k].label)
            np.testing.assert_allclose(steps[6].poses[-1][:2, 3], FAR.point[:2], atol=1e-6)

    def test_air_capped_to_drop_height_at_far_bin(self):
        steps, _ = self.seq(100.0)
        self.assertAlmostEqual(flange_z(steps[6].poses[-1]), pp.FAR_Z_MAX, places=6)
        self.assertAlmostEqual(flange_z(steps[2].poses[-1]), 19.5 + 130.0 + 100.0, places=6)   # 집는 쪽은 그대로 공중

    def test_too_far_bin_reported(self):
        _, problems = self.seq(0.0, pp.Bin(np.array([598.0, -45.0, 135.0]), -110.65))
        self.assertTrue(any("닿지 않음" in p for p in problems), problems)

    def test_unreachable_check_pose_reported(self):
        """11-25 실물: 캔 통 (240, −360) 확인 높이 560(플랜지 z 447)은 컨트롤러가 거부 → 계획 단계에서 걸러야 함."""
        bins = dict(pp.DEFAULT_BINS, can=pp.Bin(np.array([240.0, -360.0, 135.0]), -110.65))
        _, problems = pp.pick_sequence(CAN, HOME_T, bins, cfg(check_height=560.0, air=100.0), object_top=60.0)
        self.assertTrue(any("닿지 않음" in p for p in problems), problems)

    def test_near_bins_unchanged(self):
        steps, problems = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(air=100.0), object_top=40.0)
        self.assertEqual(problems, [])
        self.assertEqual(len(steps[6].poses), len(hm.interpolate(steps[5].poses[-1], steps[6].poses[-1], 0.0, 80.0, 20.0)))


class CheckRouteTests(unittest.TestCase):
    """11-25 실물: 캔 통 (240, −360) 위(플랜지 z 390, 반경 437, 3축 −9.5°)에서 확인 자세(반경 360, z 447)로
    비스듬히 오르다 거부. → 같은 높이에서 먼저 안쪽으로 들어온 뒤 수직으로 올라간다."""
    def test_inward_first_then_straight_up(self):
        bins = dict(pp.DEFAULT_BINS, can=pp.Bin(np.array([240.0, -360.0, 135.0]), -110.65))
        steps, problems = pp.pick_sequence(CAN, HOME_T, bins, cfg(air=100.0), object_top=60.0)
        self.assertEqual(problems, [])
        above, chk = steps[8].poses[-1], steps[9].poses[-1]
        self.assertEqual(steps[9].label, "확인 자세로")
        for T in steps[9].poses:
            if flange_z(T) > flange_z(above) + 1e-6:
                np.testing.assert_allclose(T[:2, 3], chk[:2, 3], atol=1e-6)


class BinFootprintTests(unittest.TestCase):
    """병 통(반경 550)은 홈 사진에 걸린다 → 통 자리 안 물건은 집지 않는다(넣은 병을 또 집음)."""
    def test_inside_bin_dropped(self):
        bins = dict(pp.DEFAULT_BINS, plastic_bottle=FAR)
        inside = gp.Grasp(0, "plastic_bottle", np.array([520.0, -20.0, 19.5]), 0.0, 75.0, state="clear")
        kept = pp.outside_bins([inside, BOTTLE, CAN], bins, 82.0)
        self.assertEqual(kept, [BOTTLE, CAN])


class RemovedTests(unittest.TestCase):
    """공중 연습: 한 사이클 뒤 사람이 그 물건을 치웠는지(같은 종류가 잡을 점 40mm 안에 없음)."""
    def shot(self, objects):
        return pp.Shot(view=None, grasps=[], top=0.0, objects=[(c, np.array(xy, float)) for c, xy in objects])

    def test_removed_true_when_class_absent(self):
        self.assertTrue(pp.removed(self.shot([]), "can", np.array([300.0, -80.0])))

    def test_removed_false_when_same_class_within_40mm(self):
        self.assertFalse(pp.removed(self.shot([("can", (325.0, -80.0))]), "can", np.array([300.0, -80.0])))

    def test_removed_true_when_other_class_there(self):
        self.assertTrue(pp.removed(self.shot([("paper_cup", (300.0, -80.0)), ("can", (400.0, -80.0))]), "can",
                                   np.array([300.0, -80.0])))


class PickCellTests(unittest.TestCase):
    def test_objects_include_ungraspable(self):
        """검출은 됐지만 잡기 후보가 없는 물건(작은 마스크)도 objects에 들어가야 '치움'으로 오판하지 않는다."""
        from types import SimpleNamespace
        import test_grasp_plan as tg
        boxes = [tg.can_at(), tg.can_at(dy=150.0, lx=20.0, ly=20.0)]
        depth, ids = tg.render_ids(boxes)
        dets = [gp.Detection("can", 0.9, ids == 0), gp.Detection("can", 0.9, ids == 1)]
        session = SimpleNamespace(status=lambda: SimpleNamespace(position=[0, 0, 0], orientation=[180, 0, 0],
                                                                 joint=[0, 0, 0, 0, 0, 0]))
        cam = SimpleNamespace(K=tg.K, capture_rgbd=lambda: (np.zeros(depth.shape + (3,), np.uint8), depth))
        cell = pp.PickCell(session, cam, gr.FakeGripper(0.0), cfg(), pp.DEFAULT_BINS, "unused", 0.5,
                           detect=lambda img, model, conf: dets, camera_T=lambda pos, ori, q6: tg.T_CAM)
        shot = cell.shoot()
        self.assertEqual(len(shot.grasps), 1)
        self.assertEqual(len(shot.objects), 2)
        self.assertEqual([c for c, _ in shot.objects], ["can", "can"])

    def test_look_finds_objects_without_grasp_planning(self):
        """11-26: 치웠는지 확인은 물건 자리만 필요 → 잡기 계획(충돌 검사 약 10초)을 하지 않는 촬영. 자리는 shoot와 같아야."""
        from types import SimpleNamespace
        from unittest import mock
        import test_grasp_plan as tg
        boxes = [tg.can_at(), tg.can_at(dy=150.0, lx=20.0, ly=20.0)]
        depth, ids = tg.render_ids(boxes)
        dets = [gp.Detection("can", 0.9, ids == 0), gp.Detection("can", 0.9, ids == 1)]
        session = SimpleNamespace(status=lambda: SimpleNamespace(position=[0, 0, 0], orientation=[180, 0, 0],
                                                                 joint=[0, 0, 0, 0, 0, 0]))
        cam = SimpleNamespace(K=tg.K, capture_rgbd=lambda: (np.zeros(depth.shape + (3,), np.uint8), depth))
        cell = pp.PickCell(session, cam, gr.FakeGripper(0.0), cfg(), pp.DEFAULT_BINS, "unused", 0.5,
                           detect=lambda img, model, conf: dets, camera_T=lambda pos, ori, q6: tg.T_CAM)
        full = cell.shoot()
        with mock.patch.object(pp.gp, "plan", side_effect=AssertionError("잡기 계획을 하면 안 됨")):
            quick = cell.look()
        self.assertEqual(quick.grasps, [])
        self.assertEqual([c for c, _ in quick.objects], ["can", "can"])
        for (_, a), (_, b) in zip(quick.objects, full.objects):
            self.assertLess(float(np.linalg.norm(np.asarray(a) - np.asarray(b))), 2.0)


def tip_of(T, c=None):
    """플랜지 자세 → 손가락 끝 가운데(도구 축으로 tool_len)."""
    c = c or pp.PickConfig()
    return T[:3, 3] + T[:3, 2] * c.tool_len


SRC = np.array([326.0, -83.0, -9.6 + 32.5])                    # 집는 통 가운데에 누운 캔


class TiltSequenceTests(unittest.TestCase):
    """기울여 잡기(11-23): 비스듬히 들어가 잡고, 같은 기울기로 위로 들고, 통 위에서는 수직."""
    def seq(self, yaw=90.0, tilt=40.0, **kw):
        g = gp.Grasp(0, "can", SRC.copy(), yaw, 75.0, state="clear", tilt=tilt)
        return g, pp.pick_sequence(g, HOME_T, pp.DEFAULT_BINS, cfg(**kw), object_top=50.0)

    def test_same_steps_and_reachable(self):
        _, (steps, problems) = self.seq()
        self.assertEqual([s.label for s in steps], [s.label for s in SequenceTests.vertical()])
        self.assertEqual(problems, [])

    def test_down_pose_points_fingers_along_tilt(self):
        g, (steps, _) = self.seq()
        down = steps[2].poses[-1]
        c3, a3, _ = gp.tool_axes(g.yaw, g.tilt)
        np.testing.assert_allclose(down[:3, 2], a3, atol=1e-9)                 # 도구 축 = 손가락 방향
        self.assertAlmostEqual(abs(float(down[:3, 0] @ c3)), 1.0, places=9)    # 플랜지 x = 닫는 방향(부호는 rz에 따라)
        np.testing.assert_allclose(tip_of(down), g.center, atol=1e-6)

    def test_approach_comes_in_along_fingers(self):
        g, (steps, _) = self.seq()
        _, a3, _ = gp.tool_axes(g.yaw, g.tilt)
        np.testing.assert_allclose(tip_of(steps[0].poses[-1]), g.center - a3 * pp.PickConfig().approach, atol=1e-6)
        tips = np.array([tip_of(T) for T in steps[2].poses])                     # 하강: 손가락 방향 직선
        d = tips - tips[0]
        self.assertLess(float(np.max(np.linalg.norm(np.cross(d, a3), axis=1))), 1e-6)

    def test_lift_keeps_tilt_then_bin_is_vertical(self):
        g, (steps, _) = self.seq()
        lift = steps[4].poses[-1]
        np.testing.assert_allclose(lift[:3, :3], steps[2].poses[-1][:3, :3], atol=1e-9)
        np.testing.assert_allclose(tip_of(lift)[:2], g.center[:2], atol=1e-6)
        np.testing.assert_allclose(steps[6].poses[-1][:3, 2], [0.0, 0.0, -1.0], atol=1e-9)

    def test_opens_exact_width(self):
        """기울여 잡기는 계산한 벌림 그대로(더 벌리면 벽 쪽 손가락이 벽에 닿음)."""
        g, (steps, _) = self.seq()
        self.assertAlmostEqual(steps[1].arg, g.open_w)

    def test_flipped_rz_keeps_physical_tilt(self):
        """yaw 150 → rz는 −30(180 뒤집힘). 손가락 방향(a3)은 yaw 기준 그대로."""
        g, (steps, _) = self.seq(yaw=150.0, tilt=35.0)
        _, a3, _ = gp.tool_axes(150.0, 35.0)
        np.testing.assert_allclose(steps[2].poses[-1][:3, 2], a3, atol=1e-9)

    def test_no_tilt_is_unchanged(self):
        g = gp.Grasp(0, "can", SRC.copy(), 90.0, 75.0, state="clear")
        a, _ = pp.pick_sequence(g, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=50.0)
        b, _ = pp.pick_sequence(gp.Grasp(0, "can", SRC.copy(), 90.0, 75.0, state="clear", tilt=0.0),
                                HOME_T, pp.DEFAULT_BINS, cfg(), object_top=50.0)
        for sa, sb in zip(a, b):
            np.testing.assert_allclose(np.array(sa.poses), np.array(sb.poses), atol=1e-12)

    def test_air_raises_tilted_poses(self):
        _, (base, _) = self.seq()
        _, (air, problems) = self.seq(air=100.0)
        self.assertEqual(problems, [])
        np.testing.assert_allclose(tip_of(air[2].poses[-1]), tip_of(base[2].poses[-1]) + [0, 0, 100.0], atol=1e-6)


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
        """카메라 광축이 통 바닥 가운데를 지나고, 카메라는 통 바닥에서 check_height 위(반경이 되는 통).
        11-25 컵 통 (80, −280)은 플랜지가 최소 반경(240)에 걸려 잘리므로 뺐다."""
        c = cfg()
        for cls, b in (("can", pp.DEFAULT_BINS["can"]), ("11-20 can", pp.Bin(np.array([170.0, -360.0, 135.0]), -110.65))):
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
            for dx in (-h, h):                                  # 11-25 높이 500: 통 안 물건이 놓이는 바닥은 다,
                for dy in (-h, h):                              # 테두리 귀퉁이는 조금 잘려도 됨
                    self.assertTrue(in_image([b.point[0] + dx, b.point[1] + dy, c.bin_floor], C), (cls, dx, dy))
                    self.assertTrue(in_image([b.point[0] + dx * 0.7, b.point[1] + dy * 0.7, c.bin_top], C), (cls, dx, dy))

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
