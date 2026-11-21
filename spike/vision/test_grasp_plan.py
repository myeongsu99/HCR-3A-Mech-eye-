"""실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s spike/vision -t spike/vision -p "test_*.py"

가짜 장면: test_find_objects의 홈 카메라와 작업대(z = -20)에 축 정렬 상자를 놓고 광선 추적.
상자는 눕힌 캔 대용(길이 x, 폭 y, 높이 = 지름). 물건별 마스크는 광선이 처음 맞은 상자 번호로 만든다.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "point"), os.path.join(HERE, "..", "calib")]
import find_objects as fo  # noqa: E402
import grasp_plan as gp  # noqa: E402
import test_find_objects as tf  # noqa: E402

K, T_CAM, TABLE_Z = tf.K, tf.T_CAM, tf.TABLE_Z
TABLE = (np.array([0.0, 0.0, 1.0]), -TABLE_Z)          # n·p + d = 0
C = tf.ground(640, 600)                                  # 화면 가운데보다 조금 아래(로봇 쪽)
R = gp.SHAPES["can"].radius               # 실측 캔 지름 65 → 32.5
CAN = dict(lx=120.0, ly=2 * R, h=R)       # 윗면 = 잡는 높이: 상자 모서리가 원근으로 바깥에 투영되지 않게(원통 테두리는 중간 높이)


def render_ids(boxes):
    """(뎁스, 화소마다 처음 맞은 상자 번호 또는 -1)."""
    d = tf.rays_base()
    o = T_CAM[:3, 3]
    depth = (TABLE_Z - o[2]) / d[..., 2]
    ids = np.full(depth.shape, -1, np.int32)
    for k, (cx, cy, lx, ly, h) in enumerate(boxes):
        lo = np.array([cx - lx / 2, cy - ly / 2, TABLE_Z])
        hi = np.array([cx + lx / 2, cy + ly / 2, TABLE_Z + h])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tfar = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tn <= tfar) & (tn > 0) & (tn < depth)
        depth = np.where(hit, tn, depth)
        ids = np.where(hit, k, ids)
    return depth.astype(np.float32), ids


def run(boxes, classes):
    """classes[k] = 상자 k의 종류, None이면 검출 안 된 물체(통 벽 등)."""
    depth, ids = render_ids(boxes)
    dets = [gp.Detection(c, 0.9, ids == k) for k, c in enumerate(classes) if c is not None]
    return gp.plan(dets, depth, K, T_CAM, TABLE, gp.GripperSpec())


def can_at(dx=0.0, dy=0.0, **kw):
    s = dict(CAN, **kw)
    return (C[0] + dx, C[1] + dy, s["lx"], s["ly"], s["h"])


class SingleTests(unittest.TestCase):
    def test_single_can(self):
        grasps, rejected = run([can_at()], ["can"])
        self.assertEqual(len(grasps), 1, rejected)
        g = grasps[0]
        np.testing.assert_allclose(g.center[:2], C[:2], atol=2.0)
        self.assertAlmostEqual(g.center[2], TABLE_Z + R, delta=0.5)
        self.assertLess(abs(g.yaw - 90.0), 3.0)                    # 캔이 x로 길다 → y 방향으로 닫음
        self.assertEqual(g.state, "clear")
        self.assertLess(abs(g.open_w - (2 * R + 2 * 5)), 4.0)

    def test_too_wide_rejected(self):
        grasps, rejected = run([can_at(ly=110.0, h=55.0)], ["can"])
        self.assertEqual(grasps, [])
        self.assertTrue(any("벌림" in r for _, r in rejected), rejected)

    def test_tiny_mask_rejected(self):
        grasps, rejected = run([can_at(lx=12.0, ly=12.0, h=12.0)], ["can"])
        self.assertEqual(grasps, [])
        self.assertEqual(len(rejected), 1)


class TouchingTests(unittest.TestCase):
    def test_row_of_three(self):
        """나란히 붙은 캔 3개: 직각으로 닫으면 손가락이 옆 캔 위 → 모두 밀어 넣기.
        바깥 캔은 한쪽만 밀고(자기가 빈 바깥쪽으로 비킴), 가운데는 양쪽 다 밀어야 하므로 맨 뒤."""
        boxes = [can_at(dy=-2 * R), can_at(), can_at(dy=2 * R)]
        grasps, rejected = run(boxes, ["can"] * 3)
        self.assertEqual(sorted(g.det for g in grasps[:2]), [0, 2], (grasps, rejected))
        self.assertTrue(all(g.state == "wedge" for g in grasps))
        if len(grasps) == 3:
            self.assertEqual(grasps[2].det, 1)
            self.assertLess(grasps[2].score, grasps[1].score)

    def test_clear_beats_wedge(self):
        s = -40.0                                                 # 셋 다 화면 안에 들어오게 로봇 반대쪽으로
        boxes = [can_at(dy=s - 2 * R), can_at(dy=s), can_at(dy=s + 2 * R + 42.0)]   # 0·1 붙음, 2는 42mm 떨어짐
        grasps, _ = run(boxes, ["can"] * 3)
        self.assertEqual(grasps[0].det, 2)
        self.assertEqual(grasps[0].state, "clear")

    def test_wall_side_never_wedge(self):
        """한쪽이 검출 안 된 높은 물체(통 벽)에 붙으면 그쪽 손가락은 밀어 넣을 수 없다."""
        wall = (C[0], C[1] + R + 10.0, 300.0, 20.0, 80.0)              # 캔 +y쪽에 바로 붙은 벽
        grasps, rejected = run([can_at(), wall], ["can", None])
        self.assertEqual(grasps, [])
        self.assertTrue(any("벽" in r or "모르는" in r for _, r in rejected), rejected)


class DrawTests(unittest.TestCase):
    def test_finger_polygons_inside_image_and_beside_can(self):
        import grasp_view as gv
        grasps, _ = run([can_at()], ["can"])
        polys = gv.finger_polygons_px(grasps[0], K, T_CAM, gp.GripperSpec())
        self.assertEqual(len(polys), 2)
        for p in polys:
            self.assertEqual(p.shape, (4, 2))
            self.assertTrue(((p >= 0) & (p < [tf.W, tf.H])).all())
        u0, v0 = tf.np.array(polys[0]).mean(axis=0)
        u1, v1 = tf.np.array(polys[1]).mean(axis=0)
        cu, cv = gv.project(grasps[0].center, K, T_CAM)
        self.assertAlmostEqual((u0 + u1) / 2, cu, delta=3)            # 두 손가락 가운데 = 잡을 점
        self.assertAlmostEqual((v0 + v1) / 2, cv, delta=3)


class GRConvAngleTests(unittest.TestCase):
    def test_image_angle_to_yaw(self):
        """GR-ConvNet 각도 θ(사진, 집게 방향 = (cos θ, -sin θ))를 베이스 닫는 방향으로."""
        import grasp_view as gv
        import grconv
        for yaw in (0.0, 30.0, 90.0, 150.0):
            t = np.radians(yaw)
            p0 = np.array([C[0], C[1], TABLE_Z + R])
            p1 = p0 + 20.0 * np.array([np.cos(t), np.sin(t), 0.0])
            (u0, v0), (u1, v1) = gv.project(p0, K, T_CAM), gv.project(p1, K, T_CAM)
            theta = np.arctan2(-(v1 - v0), u1 - u0)
            got = grconv.image_angle_to_yaw(u0, v0, theta, K, T_CAM, TABLE_Z + R)
            self.assertLess(abs((got - yaw + 90) % 180 - 90), 0.5, (yaw, got))


class YawTests(unittest.TestCase):
    def test_hover_plan_turns_j6_to_finger_direction(self):
        import grasp_point as gpt
        import handeye_math as hm
        import pointing as pt
        home_pos, home_ori = [231.9, -122.1, 395.1], [180.0, 0.0, -110.65]
        g = gp.Grasp(0, "can", np.array([300.0, -60.0, 13.0]), 30.0, 63.0, state="clear")
        goal_pos, goal_ori, out, back, problems = gpt.hover_plan(g, hm.pose_to_T(home_pos, home_ori), 160.0,
                                                                  pt.TIP_OFFSET)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(goal_ori[2], gp.yaw_to_rz(30.0, -110.65), places=6)
        self.assertAlmostEqual(goal_pos[2], 13.0 + 160.0, places=6)
        np.testing.assert_allclose(hm.T_to_pose(out[-1])[0], goal_pos, atol=1e-6)
        np.testing.assert_allclose(hm.T_to_pose(back[-1])[0], home_pos, atol=1e-6)

    def test_yaw_to_rz_stays_near_home(self):
        for yaw in (0.0, 45.0, 89.0, 91.0, 135.0, 179.0):
            rz = gp.yaw_to_rz(yaw, -110.65)
            self.assertLessEqual(abs((rz + 110.65 + 180) % 360 - 180), 90.0 + 1e-9)
            self.assertAlmostEqual((rz - yaw) % 180.0, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
