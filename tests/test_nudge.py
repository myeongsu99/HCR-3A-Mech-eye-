"""가상 건드려 잡기: 벽에 붙은 물건을 벽 반대쪽으로 끌고, 옮긴 자리에서 잡을 자리."""
import unittest

import numpy as np

from trashsort.core import grasp_plan as gp
from trashsort.core import nudge
from trashsort.core import virtual_grip as vg

SB = {"x": 300.0, "y": -80.0, "deg": 0.0, "w": 200.0, "l": 200.0, "h": 60.0}   # 안쪽 바닥 x 200~400, y −180~20
R = gp.SHAPES["can"].radius


def can(x, y, axis=(1.0, 0.0)):
    T = np.eye(4)
    T[:3, 0] = [axis[0], axis[1], 0.0]
    T[:3, 1] = [-axis[1], axis[0], 0.0]
    T[:3, 3] = [x, y, R]
    return vg.VObject("can", T, 120.0, R, R)


def blob(x, y, z=30.0, n=6, size=10.0):
    """(x, y) 둘레 size 범위, 높이 z의 점 무더기(다른 물건)."""
    g = np.linspace(-size, size, n)
    X, Y = np.meshgrid(g, g)
    return np.column_stack([x + X.ravel(), y + Y.ravel(), np.full(X.size, z)])


def scene(objects, others=()):
    walls = gp.wall_points(SB, 0.0)
    pts, own = [walls], [np.full(len(walls), -1)]
    for k, p in others:
        pts.append(p)
        own.append(np.full(len(p), k))
    P = np.concatenate(pts)
    return vg.Scene(list(objects), P, np.concatenate(own), np.zeros((len(P), 3), np.uint8), 0.0)


WALL_CAN = can(300.0, -180.0 + R + 1.0)          # 아래 벽(y −180)에 1mm 틈으로 붙은 캔, 긴 축 x


class PlanTests(unittest.TestCase):
    def test_pushes_away_from_nearest_wall_and_grasps_moved_object(self):
        nd, why = nudge.plan(0, scene([WALL_CAN]), SB, gp.GripperSpec())
        self.assertIsNotNone(nd, why)
        np.testing.assert_allclose(nd.direction, [0.0, 1.0], atol=1e-6)
        self.assertAlmostEqual(nd.dist, nudge.NUDGE_MM)
        g = nd.grasp
        np.testing.assert_allclose(g.center, [300.0, WALL_CAN.T[1, 3] + nudge.NUDGE_MM, R], atol=0.5)
        self.assertAlmostEqual(g.yaw, 90.0, delta=0.5)                  # 긴 축 x → y로 닫음
        self.assertAlmostEqual(g.open_w, 2 * R + 2 * gp.GripperSpec().margin, delta=0.5)
        self.assertEqual((g.cls, g.det, g.tilt), ("can", 0, 0.0))

    def test_contact_on_top_wall_side_pressed_in(self):
        nd, _ = nudge.plan(0, scene([WALL_CAN]), SB, gp.GripperSpec())
        c = nd.contact
        self.assertLess(c[1], WALL_CAN.T[1, 3])                          # 벽 쪽 절반
        self.assertAlmostEqual(WALL_CAN.T[1, 3] - c[1], R / 2, delta=0.5)
        top = R + R * np.sqrt(1 - 0.25)                                   # 그 자리 윗면
        self.assertAlmostEqual(c[2], top - nudge.PRESS, delta=0.5)

    def test_rolls_off_side_wall_even_if_longer_than_bin(self):
        """통보다 긴 병(양 끝이 끝 벽에 걸침)이 옆 벽에 붙음: 긴 축 방향(끝 벽)이 아니라 옆 벽에서 굴려 뗀다."""
        T = np.eye(4)
        T[:3, 3] = [300.0, -180.0 + 31.5 + 1.0, 31.5]
        bottle = vg.VObject("plastic_bottle", T, 215.0, 31.5, 31.5)
        nd, why = nudge.plan(0, scene([bottle]), SB, gp.GripperSpec())
        self.assertIsNotNone(nd, why)
        np.testing.assert_allclose(nd.direction, [0.0, 1.0], atol=1e-6)

    def test_slim_can_overlapping_wall_band_uses_its_own_radius(self):
        """12-02 실물: 가는 캔(반지름 26.5)이 벽(설정한 바닥 끝)에 겹쳐 보임. 누르는 점·윗면은 그 캔의 반지름으로
        (보통 캔 반지름 32.5로 치면 닫은 손가락 뒤쪽이 벽 띠에 걸려 막힘)."""
        T = np.eye(4)
        T[:3, 3] = [300.0, -180.0 + 26.5 - 5.0, 26.5]
        slim = vg.VObject("can", T, 138.0, 26.5, 26.5)
        nd, why = nudge.plan(0, scene([slim]), SB, gp.GripperSpec())
        self.assertIsNotNone(nd, why)
        self.assertAlmostEqual(T[1, 3] - nd.contact[1], 26.5 / 2, delta=0.5)
        self.assertAlmostEqual(nd.grasp.open_w, 2 * 26.5 + 2 * gp.GripperSpec().margin, delta=0.5)

    def test_object_away_from_walls_not_nudged(self):
        nd, why = nudge.plan(0, scene([can(300.0, -80.0)]), SB, gp.GripperSpec())
        self.assertIsNone(nd)
        self.assertIn("벽", why)

    def test_neighbour_in_the_way_blocks(self):
        others = [(1, blob(300.0, WALL_CAN.T[1, 3] + 2 * R + 15.0))]     # 끌려 갈 자리 바로 앞의 다른 물건
        nd, why = nudge.plan(0, scene([WALL_CAN, can(300.0, 0.0)], others), SB, gp.GripperSpec())
        self.assertIsNone(nd)
        self.assertIn("다른 물건", why)

    def test_moved_place_still_blocked_for_fingers(self):
        others = [(1, blob(300.0, WALL_CAN.T[1, 3] + nudge.NUDGE_MM + R + 12.0, z=40.0, size=4.0))]   # 옮긴 뒤 손가락 자리
        nd, why = nudge.plan(0, scene([WALL_CAN, can(300.0, 0.0)], others), SB, gp.GripperSpec())
        self.assertIsNone(nd)

    def test_candidates_skip_objects_with_grasps(self):
        sc = scene([WALL_CAN, can(300.0, -60.0)])
        self.assertEqual(nudge.candidates(sc, SB, grasp_xy=[]), [0])          # 벽에서 먼 캔은 대상 아님
        self.assertEqual(nudge.candidates(sc, SB, grasp_xy=[WALL_CAN.T[:2, 3]]), [])


if __name__ == "__main__":
    unittest.main()
