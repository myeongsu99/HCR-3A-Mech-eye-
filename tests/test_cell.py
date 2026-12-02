"""집어서 통에 넣기 한 사이클의 순서·자세(로봇 없이), 확인 자세, 치움 판정, 셀 동작 묶음."""
import math
import os
import unittest
from types import SimpleNamespace

import numpy as np

from trashsort.core import cell, vision
from trashsort.core import geometry as hm
from trashsort.core import grasp_plan as gp
from trashsort.drivers.base import Frame
from trashsort.drivers.gripper import FakeGripper
from trashsort.drivers.hcr3a import HCR3A_MODEL
from trashsort.drivers.sim import SimRobot
from tests import scenes as tg

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MOUNT = vision.load_mount(os.path.join(REPO, "sites", "demo", "hand_eye.json"))
K_TEXTURE = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
DEMO_BINS = {                       # 데모 현장 배치(작업대 82 × 75cm, 베이스 왼쪽 12cm·뒤 2.5cm)
    "can": cell.Bin(np.array([240.0, -360.0, 135.0]), -110.65),
    "paper_cup": cell.Bin(np.array([80.0, -280.0, 135.0]), -110.65),
    "plastic_bottle": cell.Bin(np.array([548.4, -41.4, 135.0]), -110.65),
}


class _PP:
    """시험 본문은 시제품 이름(pp.…) 그대로: 통은 데모 배치, 카메라 장착은 데모 보정."""
    DEFAULT_BINS = DEMO_BINS

    def __getattr__(self, name):
        return getattr(cell, name)

    @staticmethod
    def pick_sequence(*a, **kw):
        if len(a) < 6:
            kw.setdefault("mount", MOUNT)
        return cell.pick_sequence(*a, **kw)

    @staticmethod
    def check_pose(b, home_T, c, mount=None, *a, **kw):
        return cell.check_pose(b, home_T, c, mount or MOUNT, *a, **kw)


pp = _PP()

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
        # 수직 잡기: 손가락 끝은 잡는 높이보다 gp.TIP_BELOW(5mm) 아래(잡기 계획의 충돌 검사와 같은 높이)
        self.assertAlmostEqual(flange_z(down), 13.8 - gp.TIP_BELOW + pp.PickConfig().tool_len, places=6)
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
        self.assertAlmostEqual(flange_z(steps[2].poses[-1]), 19.5 - gp.TIP_BELOW + 130.0 + 100.0, places=6)   # 집는 쪽은 그대로 공중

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


    def test_lower_same_class_under_removed_one_counts_as_removed(self):
        """12-02: 캔 위에 캔(종이컵 위에 종이컵). 위 것을 치우면 아래 것이 거의 같은 xy에 남음 → 높이로 다른 물건임을 안다."""
        sh = self.shot([("can", (319.0, -31.0, 18.0))])
        self.assertTrue(pp.removed(sh, "can", np.array([328.0, -15.0, 75.0])))
        self.assertFalse(pp.removed(sh, "can", np.array([328.0, -15.0, 30.0])))      # 같은 높이면 그대로(안 치움)

    def test_objects_carry_center_height(self):
        c = PickCellTests().cell(*PickCellTests().scene())
        objs = c.look().objects
        self.assertTrue(all(len(p) == 3 for _, p in objs))
        self.assertAlmostEqual(objs[0][1][2], tg.TABLE_Z + tg.R, delta=2.0)     # 보통 캔(둘째는 20mm 작은 덩어리)


class PickCellTests(unittest.TestCase):
    def cell(self, dets, depth):
        cam = SimpleNamespace(K=tg.K, capture=lambda: Frame(np.zeros(depth.shape + (3,), np.uint8), depth))
        robot = SimRobot(HCR3A_MODEL)
        return cell.PickCell(robot, cam, FakeGripper(0.0), cfg(), DEMO_BINS, HOME, MOUNT, "unused", 0.5,
                             detect=lambda img, model, conf: dets, camera_T=lambda pos, ori, q6: tg.T_CAM,
                             log=lambda *a: None)

    def test_plan_checks_from_current_joint(self):
        """경로 검사의 시작 관절 = 계획할 때 로봇의 지금 관절(모델의 고정 홈 관절이 아니라)."""
        from unittest import mock
        c = self.cell([], np.zeros((4, 4)))
        q = list(HCR3A_MODEL.home_joint)
        q[0] += 3.0
        c.robot = SimRobot(HCR3A_MODEL, joint=q)
        seen = {}
        real = cell.path_problems

        def spy(poses, home, q_start=None, **kw):
            seen["q"] = q_start
            return real(poses, home, q_start=q_start, **kw)
        with mock.patch.object(cell, "path_problems", spy):
            c.plan(CAN, 40.0)
        np.testing.assert_allclose(seen["q"], q, atol=1e-6)

    def scene(self):
        boxes = [tg.can_at(), tg.can_at(dy=150.0, lx=20.0, ly=20.0)]
        depth, ids = tg.render_ids(boxes)
        return [gp.Detection("can", 0.9, ids == 0), gp.Detection("can", 0.9, ids == 1)], depth

    def test_stray_mask_blobs_ignored(self):
        """마스크가 통 바닥 구석으로 번져 떨어진 얼룩(12-01 새 집는 통의 페트병)은 물건이 아니다 → 가장 큰 덩어리만."""
        depth, ids = tg.render_ids([tg.can_at()])
        mask = ids == 0
        mask[100:160, 100:160] = True                       # 물건과 떨어진 얼룩 두 개
        mask[900:950, 1000:1080] = True
        shot = self.cell([gp.Detection("can", 0.9, mask)], depth).shoot()
        self.assertEqual(len(shot.grasps), 1)
        np.testing.assert_allclose(shot.grasps[0].center[:2], tg.GRASP_C[:2], atol=2.0)

    def test_detections_outside_pick_bin_ignored(self):
        """홈 사진 끝에 걸린 옆 통 안의 물건은 검출해도 무시(잡기·못 잡은 물건·치움 확인 어디에도 안 넣음)."""
        logs = []
        c = self.cell(*self.scene())
        c.log = lambda *a: logs.append(" ".join(map(str, a)))
        c.source_bin = {"x": float(tg.GRASP_C[0]), "y": float(tg.GRASP_C[1]), "deg": 0.0, "w": 200.0, "l": 200.0,
                        "h": 60.0}
        shot = c.shoot()
        self.assertEqual(len(shot.objects), 1)              # 150mm 옆의 캔은 통(반폭 100) 밖
        self.assertTrue(any("집는 통 밖 1개" in m for m in logs), logs)
        self.assertEqual(len(c.look().objects), 1)

    def test_pick_bin_walls_passed_to_grasp_planning(self):
        """벽 바깥은 뎁스가 없으므로 집는 통 벽 점을 잡기 계획에 넘긴다(손가락이 벽 너머에 놓이지 않게)."""
        from unittest import mock
        c = self.cell(*self.scene())
        c.source_bin = {"x": float(tg.GRASP_C[0]), "y": float(tg.GRASP_C[1]), "deg": 0.0, "w": 200.0, "l": 200.0,
                        "h": 60.0}
        real = gp.plan
        seen = {}
        def spy(*a, **kw):
            seen["walls"] = kw.get("walls")
            return real(*a, **kw)
        with mock.patch.object(gp, "plan", side_effect=spy):
            c.shoot()
        self.assertIsNotNone(seen.get("walls"))
        self.assertGreater(len(seen["walls"]), 1000)

    def test_tiny_tall_depth_specks_dropped_before_planning(self):
        """12-02 실물: 캔 뚜껑 반사로 2×2mm 정도의 점이 222mm 높이에 찍혀 실물 여유 검사·손가락 검사를 막음.
        모든 물건보다 높고 아주 작은 덩어리(< 100mm²)는 뎁스 잡티 → 버린다. 큰 높은 물체는 그대로."""
        from unittest import mock
        dets, depth = self.scene()
        depth = depth.copy()
        depth[500:508, 600:608] = 250.0                     # 작은 반사 잡티(카메라 가까이 = 아주 높음)
        depth[100:300, 100:300] = 250.0                     # 큰 높은 물체(사진 구석, 손가락 자리 밖)
        c = self.cell(dets, depth)
        seen = {}
        real = gp.plan
        def spy(dets_, d, *a, **kw):
            seen["d"] = d
            return real(dets_, d, *a, **kw)
        with mock.patch.object(gp, "plan", side_effect=spy):
            c.shoot()
        self.assertTrue(np.all(np.isnan(seen["d"][500:508, 600:608])))
        self.assertTrue(np.all(np.isfinite(seen["d"][100:300, 100:300])))

    def test_objects_include_ungraspable(self):
        """검출은 됐지만 잡기 후보가 없는 물건(작은 마스크)도 objects에 들어가야 '치움'으로 오판하지 않는다."""
        shot = self.cell(*self.scene()).shoot()
        self.assertEqual(len(shot.grasps), 1)
        self.assertEqual([c for c, _ in shot.objects], ["can", "can"])

    def test_look_marks_object_to_remove(self):
        """"빼 주세요" 대기: 홈 사진에 뺄 물건 자리를 빨간 원으로 — 같은 종류가 여럿이면 어느 것인지 알 수 있게."""
        c = self.cell(*self.scene())
        plain = c.look().view
        marked = c.look(mark=np.array([tg.GRASP_C[0], tg.GRASP_C[1], tg.TABLE_Z + tg.R])).view
        diff = np.any(marked != plain, axis=2)
        self.assertGreater(diff.sum(), 500)
        v, u = np.nonzero(diff)
        px = vision.project(np.array([tg.GRASP_C[0], tg.GRASP_C[1], tg.TABLE_Z + tg.R]), tg.K, tg.T_CAM)
        self.assertLess(abs(np.median(u) - px[0]), 60)
        r = marked[..., 2].astype(int) - marked[..., 1].astype(int)
        self.assertGreater(np.count_nonzero(diff & (r > 100)), 300)                 # 빨간색

    def test_look_finds_objects_without_grasp_planning(self):
        """치웠는지 확인은 물건 자리만 필요 → 잡기 계획을 하지 않는 촬영. 자리는 shoot와 같아야."""
        from unittest import mock
        c = self.cell(*self.scene())
        full = c.shoot()
        with mock.patch.object(gp, "plan", side_effect=AssertionError("잡기 계획을 하면 안 됨")):
            quick = c.look()
        self.assertEqual(quick.grasps, [])
        self.assertEqual([k for k, _ in quick.objects], ["can", "can"])
        for (_, a), (_, b) in zip(quick.objects, full.objects):
            self.assertLess(float(np.linalg.norm(np.asarray(a) - np.asarray(b))), 2.0)

    def test_at_home_and_plan_use_robot_state(self):
        c = self.cell(*self.scene())
        c.robot.place(HOME[0], HOME[1])
        self.assertTrue(c.at_home())
        steps, problems = c.plan(CAN, 40.0)
        self.assertEqual(problems, [])
        self.assertEqual(steps[0].label, "접근")

    def test_shoot_saves_replayable_folder(self):
        """홈 사진마다 out_dir/shots/<시각>/에 원본·뎁스·K(다시 돌려 보기 형식)와 표시 그림·결과를 남긴다."""
        import json
        import tempfile
        from trashsort.drivers.sim import ReplayCamera
        with tempfile.TemporaryDirectory() as d:
            c = self.cell(*self.scene())
            c.out_dir = d
            c.shoot()
            folders = os.listdir(os.path.join(d, "shots"))
            self.assertEqual(len(folders), 1)
            f = os.path.join(d, "shots", folders[0])
            for name in ("image.png", "depth.npy", "K.json", "view.png", "result.json"):
                self.assertTrue(os.path.isfile(os.path.join(f, name)), name)
            cam = ReplayCamera(f)
            np.testing.assert_allclose(cam.K, tg.K)
            with open(os.path.join(f, "result.json"), encoding="utf-8") as fh:
                r = json.load(fh)
            self.assertEqual([x["cls"] for x in r["detections"]], ["can", "can"])
            self.assertEqual(len(r["grasps"]), 1)
            self.assertEqual(len(r["rejected"]), 1)
            self.assertIn("joint", r["robot"])

    def test_shoot_save_failure_does_not_stop(self):
        """저장에 실패해도(디스크·권한) 운전은 계속, 기록에 한 줄."""
        logs = []
        c = self.cell(*self.scene())
        c.log = logs.append
        c.out_dir = os.path.join(REPO, "tests", "scenes.py", "not_a_dir")   # 파일 밑이라 폴더를 못 만듦
        shot = c.shoot()
        self.assertEqual(len(shot.grasps), 1)
        self.assertTrue(any("사진 저장 실패" in line for line in logs), logs)

    def test_check_pose_needs_mount(self):
        with self.assertRaises(ValueError):
            cell.check_pose(DEMO_BINS["can"], HOME_T, cfg(), None)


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
    X, sign = MOUNT
    return hm.wrist_T(T, pp.estimate_q6(T, HOME_T, pp.HOME_Q6, sign), sign) @ X


def in_image(p, T_cam):
    u, v = vision.project(p, K_TEXTURE, T_cam)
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
            pp.check_mode(real=True, gripper=FakeGripper(delay=0.0))
        pp.check_mode(real=False, gripper=FakeGripper(delay=0.0))   # 공중 연습은 됨

    def test_check_mode_allows_virtual(self):
        pp.check_mode(real=True, gripper=FakeGripper(delay=0.0), virtual=True)   # 가상 그리퍼 운전: 하강 허용

    def test_fake_gripper_records(self):
        g = FakeGripper(delay=0.0)
        g.open(73.0)
        g.close("gentle")
        self.assertEqual(g.log, [("open", 73.0), ("close", "gentle")])



class RetryStepTests(unittest.TestCase):
    @staticmethod
    def end(steps, label):
        return [s for s in steps if s.label == label][0].poses[-1]

    def setUp(self):
        from dataclasses import replace
        self.cur, _ = pp.pick_sequence(CAN, HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)
        self.new, _ = pp.pick_sequence(replace(CAN, yaw=45.0), HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)

    def test_retry_steps_lift_move_then_new_descent(self):
        r = pp.retry_steps(self.cur, self.new)
        self.assertEqual([s.label for s in r[:3]], ["벌리기", "상승", "다른 자리로"])
        self.assertEqual(r[0].kind, "open")
        self.assertAlmostEqual(r[0].arg, self.new[1].arg)
        np.testing.assert_allclose(r[1].poses[-1], self.end(self.cur, "접근"), atol=1e-9)
        np.testing.assert_allclose(r[2].poses[-1], self.end(self.new, "접근"), atol=1e-9)
        self.assertEqual([s.label for s in r[3:]], [s.label for s in self.new[2:]])
        np.testing.assert_allclose(r[3].poses[-1], self.end(self.new, "하강"), atol=1e-9)

    def test_second_retry_starts_from_retry_steps(self):
        from dataclasses import replace
        first = pp.retry_steps(self.cur, self.new)                  # "접근" 없음(벌리기·상승·다른 자리로·하강…)
        third, _ = pp.pick_sequence(replace(CAN, yaw=0.0), HOME_T, pp.DEFAULT_BINS, cfg(), object_top=40.0)
        r = pp.retry_steps(first, third)
        np.testing.assert_allclose(r[1].poses[-1], first[2].poses[-1], atol=1e-9)   # 직전 접근 자세(다른 자리로 끝)로 상승
        self.assertEqual(pp.giveup_steps(first)[1].poses[-1].tolist(), first[2].poses[-1].tolist())

    def test_giveup_steps_open_and_lift(self):
        r = pp.giveup_steps(self.cur)
        self.assertEqual([(s.kind, s.label) for s in r], [("open", "벌리기"), ("move", "상승")])
        self.assertAlmostEqual(r[0].arg, gp.GripperSpec().max_open)
        np.testing.assert_allclose(r[1].poses[-1], self.end(self.cur, "접근"), atol=1e-9)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "spike", "vision")), "시제품(spike/) 없음")
class PrototypeParityTests(unittest.TestCase):
    """같은 잡기·홈·통·장착이면 시제품(spike/vision/pick_place.py)과 모든 자세가 같다. 시제품이 남아 있는 동안만.
    다른 점 하나: 수직 잡기의 하강 끝은 잡기 계획대로 손가락 끝이 gp.TIP_BELOW 더 아래(시제품은 잡는 높이에서 멈춤)."""

    def test_matches_prototype_sequence(self):
        import importlib
        import sys
        spike = os.path.join(REPO, "spike")
        sys.path[:0] = [os.path.join(spike, d) for d in ("vision", "point", "calib", "gui")] + [REPO]
        old = importlib.import_module("pick_place")
        old_bins = {k: old.Bin(b.point.copy(), b.rz) for k, b in DEMO_BINS.items()}
        for g in (CAN, CUP):
            for air in (0.0, 100.0):
                new_steps, new_p = cell.pick_sequence(g, HOME_T, DEMO_BINS, cfg(air=air), 40.0, MOUNT)
                old_steps, old_p = old.pick_sequence(g, HOME_T, old_bins, old.PickConfig(tip_offset=(0.0, 0.0), air=air),
                                                     40.0, MOUNT)
                self.assertEqual(new_p, old_p)
                self.assertEqual([s.label for s in new_steps], [s.label for s in old_steps])
                for a, b in zip(new_steps, old_steps):
                    if a.label in ("하강", "상승"):        # 중간 점 수가 달라짐: 끝점만 — 하강 끝은 TIP_BELOW 아래, 상승 끝은 같음
                        shift = [0, 0, gp.TIP_BELOW] if a.label == "하강" else [0, 0, 0]
                        np.testing.assert_allclose(a.poses[-1][:3, 3], b.poses[-1][:3, 3] - shift, atol=1e-6)
                        np.testing.assert_allclose(a.poses[-1][:3, :3], b.poses[-1][:3, :3], atol=1e-6)
                        continue
                    self.assertEqual(len(a.poses), len(b.poses))
                    for x, y in zip(a.poses, b.poses):
                        np.testing.assert_allclose(x, y, atol=1e-6)


if __name__ == "__main__":
    unittest.main()


class NudgeSequenceTests(unittest.TestCase):
    """가상 건드려 잡기: 닫고 → 윗면에 눌러 대고 → 벽 반대쪽으로 끌고 → 가상 물건 옮김 → 올라가서 → 옮긴 자리 잡기."""
    def nudge(self):
        from trashsort.core import nudge
        g = gp.Grasp(0, "can", np.array([300.0, -20.0, 32.5]), 90.0, 75.0, state="clear", source="N")
        return nudge.Nudge(0, np.array([300.0, -76.25, 57.6]), np.array([0.0, 1.0]), 40.0, g)

    def steps(self):
        pick, _ = pp.pick_sequence(self.nudge().grasp, HOME_T, DEMO_BINS, cfg(), 60.0)
        return cell.nudge_sequence(self.nudge(), HOME_T, cfg(), 60.0, pick), pick

    def test_order_then_pick_from_its_approach(self):
        steps, pick = self.steps()
        labels = [s.label for s in steps]
        k = labels.index("하강")
        self.assertEqual(labels[:k], ["건드리러 접근", "손가락 닫기", "건드리러 내려감", "끌기", "건드림",
                                      "건드린 뒤 상승", "다른 자리로", "벌리기"])
        self.assertEqual(labels[k:], [s.label for s in pick][2:])
        kinds = {s.label: s.kind for s in steps}
        self.assertEqual((kinds["손가락 닫기"], kinds["건드림"]), ("close_empty", "shift"))
        self.assertEqual(steps[4].arg, (0, 0.0, 40.0))

    def test_pick_cell_plans_nudge_from_current_joint(self):
        c = PickCellTests().cell([], np.zeros((4, 4)))
        steps, problems = c.plan_nudge(self.nudge(), 60.0)
        self.assertEqual(problems, [])
        self.assertEqual(steps[0].label, "건드리러 접근")
        self.assertIn("닫기", [s.label for s in steps])

    def test_press_at_contact_then_level_drag_along_direction(self):
        steps, pick = self.steps()
        nd = self.nudge()
        tip = lambda T: T[:3, 3] + T[:3, :3] @ [0.0, 0.0, cfg().tool_len]       # tip_offset 0
        end = {s.label: s.poses[-1] for s in steps if s.kind == "move"}
        np.testing.assert_allclose(tip(end["건드리러 내려감"]), nd.contact, atol=0.5)
        np.testing.assert_allclose(tip(end["끌기"]), nd.contact + [0.0, 40.0, 0.0], atol=0.5)
        drag = [s for s in steps if s.label == "끌기"][0].poses
        self.assertTrue(all(abs(tip(T)[2] - nd.contact[2]) < 0.5 for T in drag))
        self.assertGreater(tip(end["건드리러 접근"])[2], nd.contact[2] + 30.0)    # 위에서 내려옴
