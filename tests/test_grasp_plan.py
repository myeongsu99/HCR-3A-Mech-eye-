"""잡을 자리 계산: 가짜 장면(tests/scenes.py)에서 후보·걸림·기울여 잡기·가려짐·중복 검출."""
import unittest

import numpy as np

from trashsort.core import grasp_plan as gp
from trashsort.core import vision
from tests import scenes as sc
from tests.scenes import CAN, GRASP_C, K, R, T_CAM, TABLE, TABLE_Z, can_at, render_ids, run

C = sc.GRASP_C

class SingleTests(unittest.TestCase):
    def test_single_can(self):
        grasps, rejected = run([can_at()], ["can"])
        self.assertEqual(len(grasps), 1, rejected)
        g = grasps[0]
        np.testing.assert_allclose(g.center[:2], C[:2], atol=2.0)
        self.assertAlmostEqual(g.center[2], TABLE_Z + R, delta=1.5)      # 잰 반지름(상자 모서리 원근으로 ~1mm 넓게 보임)
        self.assertLess(abs(g.yaw - 90.0), 3.0)                    # 캔이 x로 길다 → y 방향으로 닫음
        self.assertEqual(g.state, "clear")
        self.assertLess(abs(g.open_w - (2 * R + 2 * 5)), 4.0)

    def test_alternatives_are_ranked_and_distinct(self):
        grasps, _ = run([can_at()], ["can"])
        g = grasps[0]
        self.assertGreaterEqual(len(g.alts), 2)
        self.assertLessEqual(len(g.alts), gp.MAX_ALTS)
        scores = [a.score for a in g.alts]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertLessEqual(max(scores), g.score)
        chosen = [g] + g.alts
        for i, a in enumerate(chosen):
            for b in chosen[:i]:
                self.assertTrue(gp.distinct(a, b), (a.yaw, a.axis_off, a.tilt, b.yaw, b.axis_off, b.tilt))

    def test_distinct_rules(self):
        base = gp.Grasp(0, "can", np.zeros(3), 90.0, 75.0)
        self.assertTrue(gp.distinct(base, gp.Grasp(0, "can", np.zeros(3), 105.0, 75.0)))
        self.assertTrue(gp.distinct(base, gp.Grasp(0, "can", np.zeros(3), 90.0, 75.0, tilt=20.0)))
        self.assertTrue(gp.distinct(base, gp.Grasp(0, "can", np.zeros(3), 90.0, 75.0, axis_off=10.0)))
        self.assertFalse(gp.distinct(base, gp.Grasp(0, "can", np.zeros(3), 95.0, 75.0, axis_off=5.0)))
        self.assertFalse(gp.distinct(gp.Grasp(0, "can", np.zeros(3), 178.0, 75.0),
                                     gp.Grasp(0, "can", np.zeros(3), 3.0, 75.0)))     # 0°와 180°는 같은 닫는 방향

    def test_too_wide_rejected(self):
        grasps, rejected = run([can_at(ly=110.0, h=55.0)], ["can"])
        self.assertEqual(grasps, [])
        self.assertTrue(any("벌림" in r for _, r in rejected), rejected)

    def test_tiny_mask_rejected(self):
        grasps, rejected = run([can_at(lx=12.0, ly=12.0, h=12.0)], ["can"])
        self.assertEqual(grasps, [])
        self.assertEqual(len(rejected), 1)


class StackTests(unittest.TestCase):
    """쌓인 물건: 잡는 높이 = 뎁스로 본 윗면 − 누운 높이 + 반지름(바닥에 누웠다고 치지 않음)."""
    def test_can_on_top_of_another_object_grasped_at_its_height(self):
        under = (GRASP_C[0], GRASP_C[1], 160.0, 160.0, 60.0)              # 검출 안 된 받침(아래 물건)
        top = (GRASP_C[0], GRASP_C[1], 120.0, 2 * R, 2 * R, 60.0)         # 받침 위에 누운 캔
        grasps, rejected = run([under, top], [None, "can"])
        self.assertEqual(len(grasps), 1, rejected)
        self.assertAlmostEqual(grasps[0].center[2], TABLE_Z + 60.0 + R, delta=3.0)

    def test_can_lying_on_floor_stays_at_floor_height(self):
        grasps, rejected = run([(GRASP_C[0], GRASP_C[1], 120.0, 2 * R, 2 * R)], ["can"])
        self.assertEqual(len(grasps), 1, rejected)
        self.assertAlmostEqual(grasps[0].center[2], TABLE_Z + R, delta=1.5)   # 상자 윗모서리가 원근으로 넓게 보임


RB = gp.SHAPES["plastic_bottle"].radius


class BodyTests(unittest.TestCase):
    """그리퍼 몸통(손바닥 위, 물건 긴 방향 ±25mm)도 다른 물체에 닿으면 안 됨 — 손가락 자리만 보면 높이 쌓인 옆 물건에 몸통이 부딪힘."""
    def test_tall_neighbour_under_body_not_chosen(self):
        pole = (GRASP_C[0] + 20.0, GRASP_C[1] + 40.0, 6.0, 6.0, 100.0)    # 손가락 자리 밖, 몸통 자리 안의 높은 기둥
        grasps, rejected = run([can_at(), pole], ["can", None])
        spec = gp.GripperSpec()
        for g in [c for c in grasps for c in [c] + c.alts]:
            if g.tilt:
                continue
            t = np.radians(g.yaw)
            close, along = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
            rel = np.array(pole[:2]) - g.center[:2]
            under = abs(rel @ along) <= spec.body_width / 2 + 3 and abs(rel @ close) <= g.open_w / 2 + spec.finger_thick + 3
            self.assertFalse(under, (g.axis_off, g.ang_off))


class SlimCanTests(unittest.TestCase):
    """가는 캔(지름 53): 잡는 높이 = 바닥 + 잰 반지름(26.5). 보통 캔 반지름(32.5)으로 치면 손가락이 가장 넓은 선 위에서 닫힘."""
    def test_slim_can_grasp_height_from_measured_radius(self):
        grasps, rejected = run([can_at(ly=53.0, h=26.5)], ["can"])
        self.assertEqual(len(grasps), 1, rejected)
        self.assertAlmostEqual(grasps[0].center[2], TABLE_Z + 26.5, delta=1.5)

    def test_measured_radius_clamped(self):
        xy = np.column_stack([np.repeat(np.linspace(-60, 60, 61), 41), np.tile(np.linspace(-45, 45, 41), 61)])
        self.assertEqual(gp.measured_radius(xy, "can"), gp.R_RANGE["can"][1])
        self.assertEqual(gp.measured_radius(xy, "paper_cup"), gp.SHAPES["paper_cup"].radius)

    def test_stacked_slim_can_rest_uses_measured_diameter(self):
        self.assertAlmostEqual(gp.rest_z(np.full(100, 113.0), 0.0, "can", radius=26.5), 60.0)


class EdgeTests(unittest.TestCase):
    """사진 끝에 한쪽 끝만 걸린 물건: 보이는 끝 + 제 길이의 반 = 실제 가운데를 잡는다(이 장면 사진 아래 끝 ≈ 베이스 x 262)."""
    def test_bottle_with_end_past_image_edge_grasped_at_true_middle(self):
        bottle = (342.0, -130.0, 200.0, 2 * RB, RB)          # x 242~442: 아래 끝 약 20mm가 사진 밖
        grasps, rejected = run([bottle], ["plastic_bottle"])
        self.assertEqual(len(grasps), 1, rejected)
        self.assertAlmostEqual(grasps[0].center[0], 342.0, delta=10.0)
        self.assertGreater(grasps[0].center[0] - 262.0, gp.CUT_CLEAR)

    def test_mostly_outside_still_rejected(self):
        grasps, rejected = run([(242.0, -130.0, 200.0, 2 * RB, RB)], ["plastic_bottle"])   # 반 넘게 사진 밖
        self.assertEqual(grasps, [])
        self.assertEqual(rejected[0][1], "화면 가장자리에 걸림")

    def test_paper_cup_at_edge_still_rejected(self):
        grasps, rejected = run([(280.0, -130.0, 76.0, 60.0, 29.5)], ["paper_cup"])          # 컵은 넓은 쪽을 몰라서
        self.assertEqual(grasps, [])
        self.assertEqual(rejected[0][1], "화면 가장자리에 걸림")


class SourceBinWallTests(unittest.TestCase):
    """벽 바깥은 카메라에서 벽에 가려 뎁스가 없다 → 설정한 집는 통 벽을 장애물 점으로 넣어야 손가락이 벽에 안 놓인다."""
    def bin_with_floor_edge_at(self, dy):
        # 안쪽 바닥 아래 변(−y 쪽)이 캔 중심에서 dy인 통(가로 300 × 세로 200, 회전 0)
        return {"x": GRASP_C[0], "y": GRASP_C[1] + dy + 100.0, "deg": 0.0, "w": 300.0, "l": 200.0, "h": 60.0}

    def test_wall_points_lie_on_the_four_walls_up_to_rim(self):
        sb = self.bin_with_floor_edge_at(-38.0)
        w = gp.wall_points(sb, TABLE_Z)
        self.assertAlmostEqual(w[:, 2].max(), TABLE_Z + 60.0, delta=3.0)
        inside = (np.abs(w[:, 0] - sb["x"]) < 150 - 1) & (np.abs(w[:, 1] - sb["y"]) < 100 - 1)
        self.assertFalse(inside.any())                     # 안쪽 바닥 위에는 없음

    def test_finger_beyond_unseen_wall_rejected(self):
        """벽 상자를 그리지 않음(뎁스 없음). 캔 손가락(중심 ±40)이 바닥 끝(−38) 너머 벽 자리에 놓이는 수직 잡기는 안 됨."""
        free, _ = run([can_at()], ["can"])
        self.assertTrue(any(g.tilt == 0.0 for g in [free[0]] + free[0].alts))          # 벽을 모르면 수직으로 잡음
        walled, rejected = run([can_at()], ["can"], walls=gp.wall_points(self.bin_with_floor_edge_at(-38.0), TABLE_Z))
        for g in walled:
            self.assertFalse(any(a.tilt == 0.0 for a in [g] + g.alts), g)


class TouchingTests(unittest.TestCase):
    def test_row_of_three(self):
        """나란히 붙은 캔 3개: 직각으로 닫으면 손가락이 옆 캔 위 → 모두 밀어 넣기.
        바깥 캔은 한쪽만 밀고(자기가 빈 바깥쪽으로 비킴), 가운데는 양쪽 다 밀어야 하므로 맨 뒤."""
        boxes = [can_at(dy=-2 * R), can_at(), can_at(dy=2 * R)]
        grasps, rejected = run(boxes, ["can"] * 3)
        self.assertEqual(sorted(g.det for g in grasps[:2]), [0, 2], (grasps, rejected))
        # 바깥 캔: 밀어 넣기, 또는 옆 캔 쪽으로 기울여 잡기(11-23). 이 가짜 캔은 윗면이 잡는 높이(실제의 반)라
        # 20°로도 옆 캔 "위"를 지나간다. 실제 원통이면 뎁스 점이 더 높아 더 기울여야 함
        self.assertTrue(all(g.state == "wedge" or g.tilt != 0.0 for g in grasps[:2]), grasps)
        if len(grasps) == 3:
            self.assertEqual(grasps[2].det, 1)
            self.assertEqual(grasps[2].state, "wedge")
            self.assertLess(grasps[2].score, grasps[1].score)

    def test_clear_beats_wedge(self):
        s = -40.0                                                 # 셋 다 화면 안에 들어오게 로봇 반대쪽으로
        boxes = [can_at(dy=s - 2 * R), can_at(dy=s), can_at(dy=s + 2 * R + 42.0)]   # 0·1 붙음, 2는 42mm 떨어짐
        grasps, _ = run(boxes, ["can"] * 3)
        self.assertEqual(grasps[0].det, 2)
        self.assertEqual(grasps[0].state, "clear")

    def test_wall_side_never_wedge(self):
        """한쪽이 검출 안 된 높은 물체(통 벽)에 붙으면 그쪽 손가락은 밀어 넣을 수 없다.
        수직으로는 못 잡고, 잡는다면 기울여 잡기뿐(11-23)."""
        wall = (C[0], C[1] + R + 10.0, 300.0, 20.0, 80.0)              # 캔 +y쪽에 바로 붙은 벽
        grasps, rejected = run([can_at(), wall], ["can", None])
        self.assertTrue(all(g.tilt != 0.0 and g.state == "clear" for g in grasps), (grasps, rejected))


def wall_at(gap, side=1.0, h=60.0):
    """캔(+y 또는 −y쪽)에서 gap만큼 떨어진 통 벽(검출 안 됨). 두께 20, 높이 h."""
    return (C[0], C[1] + side * (R + gap + 10.0), 300.0, 20.0, h)


class TiltTests(unittest.TestCase):
    def test_axes_vertical_without_tilt(self):
        c3, a3, along = gp.tool_axes(30.0, 0.0)
        np.testing.assert_allclose(c3, [np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0], atol=1e-12)
        np.testing.assert_allclose(a3, [0.0, 0.0, -1.0], atol=1e-12)
        self.assertAlmostEqual(float(along @ c3), 0.0)

    def test_tilt_leans_body_away_from_plus_side(self):
        """t > 0: 손가락은 +닫는 방향(벽 쪽)·아래를 가리킴 = 몸통은 반대쪽 위."""
        c3, a3, along = gp.tool_axes(90.0, 40.0)
        np.testing.assert_allclose(a3, [0.0, np.sin(np.radians(40)), -np.cos(np.radians(40))], atol=1e-12)
        self.assertAlmostEqual(float(c3 @ a3), 0.0)
        self.assertAlmostEqual(float(c3[2]), np.sin(np.radians(40)))

    def test_lowest_finger_vs_floor(self):
        """캔(벌림 75): 40°는 바닥 + 3 위, 45°는 아래 손가락이 바닥에 닿음."""
        spec = gp.GripperSpec()
        def low(t):
            g = gp.Grasp(0, "can", np.array([0.0, 0.0, TABLE_Z + R]), 90.0, 75.0, tilt=t)
            return min(gp.box_corners(b)[:, 2].min() for b in gp.gripper_boxes(g, spec))
        self.assertGreaterEqual(low(40.0), TABLE_Z + gp.FLOOR_GAP)
        self.assertLess(low(45.0), TABLE_Z + gp.FLOOR_GAP)
        self.assertAlmostEqual(low(0.0), TABLE_Z + R - gp.TIP_BELOW, places=6)   # 수직은 지금과 같음

    def test_single_can_stays_vertical(self):
        grasps, _ = run([can_at()], ["can"])
        self.assertEqual(grasps[0].tilt, 0.0)

    def test_wall_2mm_tilts_away_from_wall(self):
        """벽과 틈 2mm: 수직(11mm 필요)은 안 되고 35~40° 기울여 잡는다. 벽이 +y → +y 손가락이 위(t > 0)."""
        grasps, rejected = run([can_at(), wall_at(2.0)], ["can", None])
        self.assertEqual(len(grasps), 1, rejected)
        g = grasps[0]
        self.assertEqual(g.state, "clear")
        c3, a3, _ = gp.tool_axes(g.yaw, g.tilt)
        self.assertGreater(float(c3 @ [0.0, 1.0, 0.0]) * float(c3[2]), 0.0)    # 위쪽 손가락이 벽(+y) 쪽
        self.assertGreaterEqual(abs(g.tilt), 35.0)
        self.assertLess(abs(g.open_w - (2 * R + 2 * 5)), 4.0)

    def test_wall_on_minus_side_tilts_other_way(self):
        grasps, rejected = run([can_at(), wall_at(2.0, side=-1.0)], ["can", None])
        self.assertEqual(len(grasps), 1, rejected)
        c3, _, _ = gp.tool_axes(grasps[0].yaw, grasps[0].tilt)
        self.assertGreater(float(c3 @ [0.0, -1.0, 0.0]) * float(c3[2]), 0.0)

    def test_least_tilt_wins(self):
        """틈 9mm: 수직은 안 되고(11 필요) 20°면 된다(8 필요) → 가장 덜 기울인 20°."""
        grasps, rejected = run([can_at(), wall_at(9.0)], ["can", None])
        self.assertEqual(len(grasps), 1, rejected)
        self.assertEqual(abs(grasps[0].tilt), 20.0)

    def test_walls_both_sides_rejected(self):
        grasps, rejected = run([can_at(), wall_at(2.0), wall_at(2.0, side=-1.0)], ["can", None, None])
        self.assertEqual(grasps, [])
        self.assertEqual(len(rejected), 1)

    def test_neighbour_under_body_blocks_tilt(self):
        """벽 반대쪽(몸통이 기우는 쪽)에 캔이 붙어 있으면 몸통/손가락이 걸려 기울여 잡기도 안 됨."""
        grasps, rejected = run([can_at(), wall_at(2.0), can_at(dy=-2 * R - 1.0)], ["can", None, "can"])
        self.assertFalse(any(g.det == 0 and g.tilt != 0.0 for g in grasps), grasps)


class DrawTests(unittest.TestCase):
    def test_finger_polygons_inside_image_and_beside_can(self):
        grasps, _ = run([can_at()], ["can"])
        polys = vision.finger_polygons_px(grasps[0], K, T_CAM, gp.GripperSpec())
        self.assertEqual(len(polys), 2)
        for p in polys:
            self.assertEqual(p.shape, (4, 2))
            self.assertTrue(((p >= 0) & (p < [sc.W, sc.H])).all())
        u0, v0 = np.array(polys[0]).mean(axis=0)
        u1, v1 = np.array(polys[1]).mean(axis=0)
        cu, cv = vision.project(grasps[0].center, K, T_CAM)
        self.assertAlmostEqual((u0 + u1) / 2, cu, delta=3)            # 두 손가락 가운데 = 잡을 점
        self.assertAlmostEqual((v0 + v1) / 2, cv, delta=3)



class YawTests(unittest.TestCase):
    def test_yaw_to_rz_stays_near_home(self):
        for yaw in (0.0, 45.0, 89.0, 91.0, 135.0, 179.0):
            rz = gp.yaw_to_rz(yaw, -110.65)
            self.assertLessEqual(abs((rz + 110.65 + 180) % 360 - 180), 90.0 + 1e-9)
            self.assertAlmostEqual((rz - yaw) % 180.0, 0.0, places=6)



class DuplicateTests(unittest.TestCase):
    """11-24 실물: 종이컵 하나를 통째로 + 입구 쪽만 따로 두 번 검출(작은 상자가 큰 상자 안이라 상자 NMS로 안 지워짐)."""
    @staticmethod
    def det(cls, conf, r0, r1, c0, c1):
        m = np.zeros((100, 100), bool)
        m[r0:r1, c0:c1] = True
        return gp.Detection(cls, conf, m)

    def test_part_inside_whole_is_dropped(self):
        whole = self.det("paper_cup", 0.9, 10, 60, 10, 50)
        part = self.det("paper_cup", 0.95, 20, 50, 35, 50)          # 전부 whole 안(신뢰도는 더 높아도)
        self.assertEqual(gp.drop_duplicates([part, whole]), [whole])

    def test_mostly_inside_other_class_is_dropped(self):
        whole = self.det("can", 0.9, 10, 60, 10, 50)
        part = self.det("paper_cup", 0.6, 20, 50, 40, 56)           # 10/16 열이 안 → 62% 겹침
        self.assertEqual(gp.drop_duplicates([whole, part]), [whole])

    def test_touching_neighbours_are_kept(self):
        a = self.det("can", 0.9, 10, 60, 10, 50)
        b = self.det("paper_cup", 0.9, 10, 60, 45, 90)               # 경계 5열만 겹침(마스크 번짐)
        self.assertEqual(gp.drop_duplicates([a, b]), [a, b])


class OccludedTests(unittest.TestCase):
    """11-24 실물: 누운 종이컵 입구가 캔 옆 위로 걸쳐 캔 가운데 폭이 사진에서 41mm로 보임(실제 53).
    보이는 폭을 그대로 쓰면 손가락이 캔 위에 부딪힌다. 원통은 길이 방향으로 폭이 같거나(캔) 고르게 변하므로(컵)
    제 몸의 다른 곳보다 갑자기 좁은 자리는 가려진 것."""
    def occluder(self, over, lx=70.0):
        # 캔 +y쪽을 over mm 덮는 더 높은 물체(검출됨). 캔 길이 120 중 가운데 lx만 덮음
        return (C[0], C[1] + R - over + 30.0, lx, 60.0, 70.0)

    def test_middle_hidden_can_not_grasped_narrow(self):
        """가운데가 가려진 캔: 가려진 자리의 직각 후보는 모두 '가려짐'. 잡는다면 가려진 곳을 비켜 비스듬히,
        실제 폭(직각 65 + 여유)만큼 벌려서."""
        boxes = [can_at(), self.occluder(25.0)]
        depth, ids = render_ids(boxes)
        xy = gp.footprint_xy(ids == 0, K, T_CAM, TABLE_Z + R)
        straight = [c for c in gp.analytic_candidates(0, "can", xy, TABLE_Z, gp.GripperSpec()) if c.ang_off == 0.0]
        self.assertTrue(straight and all(c.reason.startswith("가려짐") for c in straight), straight)
        grasps, _ = run(boxes, ["can", "paper_cup"])
        for g in (g for g in grasps if g.det == 0):
            self.assertGreaterEqual(g.open_w * np.cos(np.radians(g.ang_off)), 2 * R + 2 * 5.0 - 4.0, g)

    def test_whole_middle_hidden_rejected_as_hidden(self):
        grasps, rejected = run([can_at(), self.occluder(25.0, lx=110.0)], ["can", "paper_cup"])
        self.assertEqual([g for g in grasps if g.det == 0], [])
        self.assertTrue(any(i == 0 and r.startswith("가려짐") for i, r in rejected), rejected)

    def test_unhidden_slim_can_still_grasped(self):
        """가늘고 긴 캔(240mL, 지름 53 × 140)은 가려진 게 아니다."""
        grasps, rejected = run([can_at(lx=140.0, ly=53.0, h=26.5)], ["can"])
        self.assertEqual(len(grasps), 1, rejected)
        self.assertLess(abs(grasps[0].open_w - (53.0 + 10.0)), 4.0)

    def test_width_profile_ignores_taper(self):
        """종이컵처럼 고르게 넓어지면 가려짐 아님."""
        s = np.linspace(-40, 40, 17)
        w = 58.0 + 0.3 * s + np.random.default_rng(0).normal(0, 1.0, 17)     # 마스크 잡음 1mm
        self.assertFalse(gp.hidden_slices(s, w, 0.3)[0].any())
        w2 = w.copy()
        w2[5:11] -= 15.0                                                   # 35%가 가려짐
        w2[[0, 16]] += 10.0                                                # 양 끝 마스크 번짐(11-24 펩시)
        self.assertEqual(list(np.nonzero(gp.hidden_slices(s, w2, 0.3)[0])[0]), list(range(5, 11)))