"""가르치기 계산: 도구 끝 ↔ 플랜지, 홈 검사, 담는 통 경로 검사, 집는 통 네 모서리, 작업대 높이."""
import json
import math
import os
import unittest
from types import SimpleNamespace

import numpy as np

from trashsort import config
from trashsort.core import cell, vision
from trashsort.core import geometry as hm
from trashsort.core import kin
from trashsort.drivers.hcr3a import HCR3A_MODEL as M
from trashsort.drivers.sim import ReplayCamera
from trashsort.setup import teach

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEMO = config.load_site(os.path.join(REPO, "sites", "demo"), check_files=False)
MOUNT = vision.load_mount(os.path.join(REPO, "sites", "demo", "hand_eye.json"))
C = cell.PickConfig(tip_offset=vision.TIP_OFFSET)
HOME_Q = list(M.home_joint)


def home_state():
    return SimpleNamespace(position=list(DEMO.home[0]), orientation=list(DEMO.home[1]), joint=HOME_Q)


def home_cam():
    return vision.camera_T(DEMO.home[0], DEMO.home[1], HOME_Q[5], MOUNT)


def source_corners(sb, z):
    a = math.radians(sb["deg"])
    ex, ey = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array([sb["x"], sb["y"]])
    pts = [c - ex * sb["w"] / 2 - ey * sb["l"] / 2, c + ex * sb["w"] / 2 - ey * sb["l"] / 2,
           c + ex * sb["w"] / 2 + ey * sb["l"] / 2, c - ex * sb["w"] / 2 + ey * sb["l"] / 2]
    return [np.array([p[0], p[1], z]) for p in pts]


class TeachTests(unittest.TestCase):
    def test_tool_tip_inverts_pointing_pose(self):
        p = [300.0, -120.0, 40.0]
        pos, ori = vision.pointing_pose(p, C.tool_len, -110.65, C.tip_offset)
        np.testing.assert_allclose(teach.tool_tip(pos, ori, C), p, atol=0.01)

    def test_home_problems_camera_must_look_down(self):
        self.assertEqual(teach.home_problems(M, home_state(), MOUNT), [])
        T = hm.pose_to_T(*DEMO.home) @ hm.pose_to_T([0, 0, 0], [0.0, 40.0, 0.0])   # 홈에서 40° 기울임(손이 닿는 쪽)
        pos, ori = hm.T_to_pose(T)
        q = kin.ik(M, T, HOME_Q)
        probs = teach.home_problems(M, SimpleNamespace(position=pos, orientation=ori, joint=list(q)), MOUNT)
        self.assertTrue(any("카메라" in p for p in probs), probs)

    def test_home_needs_hand_eye(self):
        self.assertTrue(teach.home_problems(M, home_state(), None))

    def test_bin_problems_far_bin_ok(self):
        b = cell.Bin(np.array([548.4, -41.4, 135.0]), -110.65)
        self.assertEqual(teach.bin_problems(M, DEMO.home, HOME_Q, "plastic_bottle", b, C, MOUNT), [])

    def test_bin_problems_unreachable(self):
        b = cell.Bin(np.array([900.0, 0.0, 135.0]), -110.65)
        self.assertTrue(teach.bin_problems(M, DEMO.home, HOME_Q, "can", b, C, MOUNT))

    def test_source_bin_from_demo_photo(self):
        cam = ReplayCamera(os.path.join(REPO, "sites", "demo", "replay"))
        f = cam.capture()
        T = home_cam()
        sb = DEMO.workspace["source_bin"]
        z = teach.table_z(f.depth, cam.K, T)
        px = [vision.project(p, cam.K, T)[:2] for p in source_corners(sb, z)]
        got = teach.source_bin_from_corners(px, f.depth, cam.K, T, z)
        self.assertLess(math.hypot(got["x"] - sb["x"], got["y"] - sb["y"]), 3.0, got)
        self.assertLess(abs(got["deg"] - sb["deg"]), 1.0, got)
        self.assertLess(abs(got["w"] - sb["w"]), 3.0, got)
        self.assertLess(abs(got["l"] - sb["l"]), 3.0, got)

    def test_corner_without_depth_uses_plane(self):
        K = np.array([[1800.0, 0, 640], [0, 1800.0, 512], [0, 0, 1]])
        T = hm.pose_to_T([300, -100, 500], [180, 0, 0])
        depth = np.full((1024, 1280), np.nan)
        got = teach.source_bin_from_corners([[540, 412], [740, 412], [740, 612], [540, 612]], depth, K, T, -13.0)
        self.assertTrue(all(math.isfinite(v) for v in got.values()), got)
        self.assertAlmostEqual(got["x"], 300.0, delta=0.5)

    def test_table_z_demo(self):
        cam = ReplayCamera(os.path.join(REPO, "sites", "demo", "replay"))
        self.assertAlmostEqual(teach.table_z(cam.capture().depth, cam.K, home_cam()), -13.0, delta=3.0)


if __name__ == "__main__":
    unittest.main()
