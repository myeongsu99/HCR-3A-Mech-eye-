"""실물 여유 검사: 플랜지를 비운 실물 로봇에서 닿을 수 있는 것(플랜지 끝면, 카메라)이 장면·통·작업대보다 충분히 위인지."""
import os
import unittest

import numpy as np

from trashsort.core import cell
from trashsort.core import clearance as cl
from trashsort.core import geometry as hm
from trashsort.core import vision

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS = os.path.join(ROOT, "trashsort", "app", "static", "models")
MOUNT = vision.load_mount(os.path.join(ROOT, "sites", "demo", "hand_eye.json"))
CAM = cl.load_stl_points(os.path.join(MODELS, "nano-gl", "camera.stl"))
C = cell.PickConfig(air=0.0)
WS = {"table": {"z": 0.0}, "source_bin": {"x": 330.0, "y": -80.0, "deg": 0.0, "w": 200.0, "l": 200.0, "h": 60.0}}
Q = [0.0, -30.0, 90.0, 0.0, 90.0, 0.0]


def can_points(x=330.0, y=-80.0, top=65.0):
    g = np.linspace(-30, 30, 13)
    return np.array([[x + a, y + b, top] for a in g for b in g])


def T_down(x, y, z):
    return hm.pose_to_T([x, y, z], [180.0, 0.0, 0.0])


def T_tilt(x, y, z, deg):
    return hm.pose_to_T([x, y, z], [180.0, float(deg), 0.0])


def obs(points):
    return cl.obstacles_from(WS, {}, C, np.asarray(points, float).reshape(-1, 3))


class ClearanceTests(unittest.TestCase):
    def test_straight_down_grasp_passes(self):
        self.assertEqual(cl.clearance_problems([T_down(330, -80, 157.5)], [Q], obs(can_points()), MOUNT, CAM), [])

    def test_tilted_near_wall_rejected_flange(self):
        # 40° 기울인 플랜지 가장자리가 집는 통 벽(x 430, 윗면 60) 바로 위 z 약 69 → 60 + 30보다 낮음
        T = T_tilt(420, -80, 95, 40)
        lowest = min((T @ [40 * np.cos(a), 40 * np.sin(a), 0, 1])[2] for a in np.linspace(0, 2 * np.pi, 33))
        self.assertLess(lowest, 90.0)
        p = cl.clearance_problems([T], [Q], obs(np.zeros((0, 3))), MOUNT, CAM)
        self.assertTrue(p and "플랜지" in p[0] and "집는 통 벽" in p[0], p)

    def test_camera_over_tall_stack_rejected(self):
        T = T_down(330, -80, 157.5)
        cam = (vision.hand_T(T, Q[5], MOUNT[1]) @ MOUNT[0] @ np.c_[CAM, np.ones(len(CAM))].T).T[:, :3]
        far = cam[np.argmax(np.hypot(cam[:, 0] - 330, cam[:, 1] + 80))]   # 플랜지 축에서 가장 먼 카메라 점
        cx, cy = far[0], far[1]
        stack = np.array([[cx + a, cy + b, cam[:, 2].min() - 10.0] for a in (-3, 0, 3) for b in (-3, 0, 3)])
        self.assertGreater(np.hypot(cx - 330, cy + 80), 40 + 20 + 20)     # 플랜지 발자국(+여유, 칸) 밖
        p = cl.clearance_problems([T], [Q], obs(stack), MOUNT, CAM)
        self.assertTrue(p and "카메라" in p[0] and "물건" in p[0], p)

    def test_passing_over_tall_object_rejected(self):
        p = cl.clearance_problems([T_down(330, -80, 140)], [Q], obs(can_points(top=120.0)), MOUNT, CAM)
        self.assertTrue(p and "플랜지" in p[0] and "물건" in p[0], p)

    def test_empty_cloud_uses_table_and_bins_only(self):
        o = obs(np.zeros((0, 3)))
        self.assertEqual(cl.clearance_problems([T_down(330, -80, 157.5)], [Q], o, MOUNT, CAM), [])
        p = cl.clearance_problems([T_down(330, -80, 20)], [Q], o, MOUNT, CAM)
        self.assertTrue(p and "작업대" in p[0], p)

    def test_target_bin_rim_counts(self):
        bins = {"can": cell.Bin(np.array([240.0, -360.0, 135.0]), 0.0)}
        o = cl.obstacles_from(WS, bins, C, np.zeros((0, 3)))
        rim_x = 240.0 + C.bin_half + 1.0                                   # 테두리 바로 위
        p = cl.clearance_problems([T_down(rim_x, -360, C.bin_top + 10)], [Q], o, MOUNT, CAM)
        self.assertTrue(p and "담는 통" in p[0], p)

    def test_label_names_the_step(self):
        p = cl.clearance_problems([T_down(330, -80, 20)], [Q], obs(np.zeros((0, 3))), MOUNT, CAM, labels=["하강"])
        self.assertTrue(p[0].startswith("실물 여유 부족 — 하강에서"), p)

    def test_flange_radius_covers_link6_mesh(self):
        V = cl.load_stl_points(os.path.join(MODELS, "hcr3a", "link6.stl"), max_points=100000)
        self.assertGreaterEqual(cl.FLANGE_R, float(np.hypot(V[:, 0], V[:, 1]).max()))


if __name__ == "__main__":
    unittest.main()
