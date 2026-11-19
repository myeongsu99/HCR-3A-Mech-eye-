"""실행: .\.venv\Scripts\python.exe -m unittest spike/point/test_auto_point.py"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "calib"))
import auto_point as ap  # noqa: E402
import find_objects as fo  # noqa: E402
import handeye_math as hm  # noqa: E402
import pointing as pt  # noqa: E402

HOME = ([285.0, -150.0, 315.0], [180.0, 0.0, -110.65])
HOME_T = hm.pose_to_T(*HOME)
HOVER = 120.0


def obj(x, y, top, reasons=()):
    return fo.Found(pixel=(640, 512), bbox=(600, 480, 80, 60), center=np.array([x, y, top]), top=top,
                    height=top + 20.0, length=40.0, width=30.0, angle=0.0, pixels=3000, reasons=list(reasons))


class OrderTests(unittest.TestCase):
    def test_nearest_first_from_home(self):
        far = obj(380.0, -150.0, 10.0)
        near = obj(300.0, -150.0, 10.0)
        mid = obj(340.0, -150.0, 10.0)
        tour = ap.plan_tour([far, near, mid], HOME_T, HOVER)
        self.assertEqual([s.obj for s in tour.stops], [near, mid, far])
        self.assertEqual([s.number for s in tour.stops], [1, 2, 3])

    def test_not_ok_objects_left_out(self):
        good = obj(320.0, -150.0, 10.0)
        edge = obj(330.0, -120.0, 10.0, reasons=["화면 가장자리에 걸림(일부만 보임)"])
        tour = ap.plan_tour([edge, good], HOME_T, HOVER)
        self.assertEqual([s.obj for s in tour.stops], [good])

    def test_unreachable_skipped(self):
        good = obj(320.0, -150.0, 10.0)
        far = obj(440.0, -150.0, 10.0)          # 반경 465mm > 440mm
        tour = ap.plan_tour([good, far], HOME_T, HOVER)
        self.assertEqual([s.obj for s in tour.stops], [good])
        self.assertEqual(len(tour.skipped), 1)
        self.assertIs(tour.skipped[0][0], far)
        self.assertTrue(tour.skipped[0][1])

    def test_empty(self):
        tour = ap.plan_tour([], HOME_T, HOVER)
        self.assertEqual(tour.stops, [])
        self.assertEqual(tour.back, [])


class PoseTests(unittest.TestCase):
    def test_stop_pose_uses_hover_and_offset(self):
        o = obj(320.0, -160.0, 15.0)
        tour = ap.plan_tour([o], HOME_T, HOVER, offset=pt.TIP_OFFSET)
        pos, ori = pt.pointing_pose(o.center, HOVER, HOME[1][2], pt.TIP_OFFSET)
        np.testing.assert_allclose(tour.stops[0].pos, pos, atol=1e-9)
        self.assertEqual(tour.stops[0].ori, ori)
        np.testing.assert_allclose(tour.stops[0].steps[-1][:3, 3], pos, atol=1e-9)

    def test_back_ends_at_home(self):
        tour = ap.plan_tour([obj(320.0, -150.0, 10.0), obj(340.0, -110.0, 10.0)], HOME_T, HOVER)
        np.testing.assert_allclose(tour.back[-1], HOME_T, atol=1e-9)


class TransitTests(unittest.TestCase):
    """물건 사이를 옮겨 갈 때는 가장 높은 윗면 + hover 위로 다닌다(가운데 높은 물건에 부딪히지 않게)."""

    def test_travel_above_tallest(self):
        low_a = obj(300.0, -190.0, -10.0)
        tall = obj(320.0, -150.0, 60.0, reasons=["작음(12mm < 15mm)"])   # 가지 않는 물건도 높이는 피한다
        low_b = obj(340.0, -110.0, -10.0)
        tour = ap.plan_tour([low_a, tall, low_b], HOME_T, HOVER)
        self.assertAlmostEqual(tour.transit_z, 60.0 + HOVER)
        legs = [s.steps for s in tour.stops] + [tour.back]
        goals = [s.pos for s in tour.stops] + [HOME[0]]
        for steps, goal in zip(legs, goals):
            for T in steps:
                p = T[:3, 3]
                if np.hypot(p[0] - goal[0], p[1] - goal[1]) > 1.0:          # 목표 바로 위가 아닌 곳
                    self.assertGreaterEqual(p[2], tour.transit_z - 1e-6)

    def test_steps_within_limits(self):
        tour = ap.plan_tour([obj(300.0, -190.0, -10.0), obj(360.0, -110.0, 20.0)], HOME_T, HOVER)
        prev = HOME_T
        for steps in [s.steps for s in tour.stops] + [tour.back]:
            for T in steps:
                self.assertLessEqual(np.linalg.norm(T[:3, 3] - prev[:3, 3]), 80.0 + 1e-6)
                prev = T


class SceneToTourTests(unittest.TestCase):
    """가짜 작업대 뎁스 → 물건 찾기 → 도는 계획 → 창 그림까지 이어서."""

    def test_three_boxes_all_visited(self):
        import test_find_objects as tf
        c = tf.ground(640, 640)            # 화면 아래쪽(로봇 쪽). 홈에서 화면 가운데는 반경 약 415mm라 끝이 넘는다
        boxes = [(c[0] - 40, c[1] + 40, 40, 40, 30), (c[0] + 40, c[1] + 30, 60, 25, 50),
                 (c[0] + 10, c[1] - 50, 30, 50, 15)]
        scene = fo.find_objects(tf.render(boxes), tf.K, tf.T_CAM)
        tour = ap.plan_tour(scene.objects, HOME_T, HOVER, pt.TIP_OFFSET)
        self.assertEqual(len(tour.stops), 3, [(o.center, p) for o, p in tour.skipped])
        self.assertTrue(tour.back)
        for s in tour.stops:                                     # 그리퍼 끝(오프셋 반영)이 윗면 위 40mm
            T = hm.pose_to_T(s.pos, s.ori)
            tip = (T @ [pt.TIP_OFFSET[0], pt.TIP_OFFSET[1], 80.0, 1.0])[:3]
            np.testing.assert_allclose(tip, s.obj.center + [0, 0, 40.0], atol=1e-6)
        img = np.zeros((1024, 1280, 3), np.uint8)
        view = ap.draw(img, scene, tour)
        self.assertEqual(view.shape, img.shape)
        self.assertGreater(int(view.sum()), 0)
        self.assertEqual(int(img.sum()), 0)                      # 원본은 그대로


class ReachMaskTests(unittest.TestCase):
    """창에서 갈 수 없는 곳(플랜지 목표 반경 200–440mm 밖)을 어둡게 보여 준다."""

    def test_mask_by_flange_radius(self):
        pts = np.array([[[300.0, 0.0, -20.0], [500.0, 0.0, -20.0]],
                        [[100.0, 0.0, -20.0], [np.nan, np.nan, np.nan]]])
        ok = ap.reach_mask(pts, -110.65, (0.0, 0.0))
        np.testing.assert_array_equal(ok, [[True, False], [False, False]])

    def test_offset_moves_flange(self):
        pts = np.array([[[0.0, 438.0, -20.0]]])                  # 그리퍼 끝 반경 438mm
        self.assertTrue(ap.reach_mask(pts, -110.65, (0.0, 0.0))[0, 0])
        # 오프셋 (−4.68, 1.76)은 rz −110.65°에서 플랜지를 베이스 −Y로 5mm → 반경 433mm
        self.assertTrue(ap.reach_mask(pts, -110.65, pt.TIP_OFFSET)[0, 0])
        pts = np.array([[[0.0, -438.0, -20.0]]])                 # 반대쪽이면 반경 443mm → 못 감
        self.assertFalse(ap.reach_mask(pts, -110.65, pt.TIP_OFFSET)[0, 0])


if __name__ == "__main__":
    unittest.main()
