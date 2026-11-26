"""ChArUco 보정판: 규격, 찾기·자세, 합성 영상, 장비 없이 쓰는 설정용 카메라."""
import json
import math
import os
import unittest

import numpy as np

from trashsort.core import geometry as hm
from trashsort.drivers.hcr3a import HCR3A_MODEL
from trashsort.drivers.sim import ReplayCamera, SimRobot
from trashsort.setup import board

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPLAY = os.path.join(REPO, "sites", "demo", "replay")
K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
SIZE = (1280, 1024)


def facing(spec, dist=350.0, tilt=15.0):
    """카메라 앞 dist mm에 보정판 가운데, 보정판 x축 둘레로 tilt° 기운 T_cam_board."""
    w, h = spec.cols * spec.square_mm, spec.rows * spec.square_mm
    T = np.eye(4)
    T[:3, 3] = [0, 0, dist]
    R = np.eye(4)
    R[:3, :3] = hm.euler_to_R(tilt, 0, 0)
    C = np.eye(4)
    C[:3, 3] = [-w / 2, -h / 2, 0]
    return T @ R @ C


def rot_deg(A, B):
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class BoardTests(unittest.TestCase):
    def test_spec_from_six(self):
        s = board.spec_from_six(145.5)
        self.assertAlmostEqual(s.square_mm, 24.25)
        self.assertAlmostEqual(s.marker_mm, 17.46)
        self.assertEqual((s.cols, s.rows), (7, 5))

    def test_render_detect_round_trip(self):
        spec = board.spec_from_six(145.5)
        T = facing(spec)
        img = board.render(spec, K, SIZE, T)
        self.assertEqual(img.shape, (SIZE[1], SIZE[0], 3))
        d = board.detect(img, spec, K)
        self.assertGreaterEqual(d["corners"], 20)
        self.assertLess(np.linalg.norm(d["T_cam_board"][:3, 3] - T[:3, 3]), 0.5)
        self.assertLess(rot_deg(d["T_cam_board"], T), 0.1)
        self.assertLess(d["rms"], 1.0)

    def test_too_few_corners(self):
        spec = board.spec_from_six(145.5)
        T = facing(spec)
        T[:3, 3] += [2000.0, 0, 0]                    # 화면 밖
        d = board.detect(board.render(spec, K, SIZE, T), spec, K)
        self.assertLess(d["corners"], 6)
        self.assertNotIn("T_cam_board", d)

    def test_sim_camera_switches(self):
        with open(os.path.join(REPLAY, "sim_truth.json"), encoding="utf-8") as f:
            truth = json.load(f)
        robot = SimRobot(HCR3A_MODEL, move_time=0.0)
        cam = board.SimSetupCamera(REPLAY, robot, truth)
        np.testing.assert_array_equal(cam.capture().rgb, ReplayCamera(REPLAY).capture().rgb)
        cam.set_board(True)
        f = cam.capture()
        d = board.detect(f.rgb, board.spec_from_six(truth["six_mm"]), cam.K)
        self.assertGreaterEqual(d["corners"], 20)
        self.assertTrue(np.isfinite(f.depth).mean() > 0.9)


if __name__ == "__main__":
    unittest.main()
