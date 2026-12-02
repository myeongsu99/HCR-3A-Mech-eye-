"""손눈 보정: 시제품 수집 자료로 같은 결과, 장비 없이(합성 보정판) 수집 → 참값 되찾기."""
import json
import math
import os
import tempfile
import unittest

import numpy as np

from trashsort.core import motion
from trashsort.drivers.hcr3a import HCR3A_MODEL
from trashsort.drivers.sim import SimRobot
from trashsort.setup import board, handeye

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROTO = os.path.join(REPO, "spike", "calib", "output", "handeye_20261117_194723")
REPLAY = os.path.join(REPO, "sites", "demo", "replay")


def rot_deg(A, B):
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class HandEyeTests(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir(PROTO), "시제품 수집 자료 없음")
    def test_solve_matches_prototype(self):
        with open(os.path.join(PROTO, "samples.json"), encoding="utf-8") as f:
            data = json.load(f)
        with open(os.path.join(PROTO, "hand_eye_result.json"), encoding="utf-8") as f:
            want = json.load(f)
        r = handeye.solve(data)
        self.assertEqual(r["mount"], want["mount"])
        self.assertEqual(r["method"], want["method"])
        np.testing.assert_allclose(r["X"][:3, 3], want["hand_to_camera"]["position"], atol=0.01)
        self.assertAlmostEqual(r["spread_mm"], want["spread_mm"], delta=0.01)
        self.assertTrue(r["passed"])
        self.assertEqual(len(r["per_pose"]), want["samples"])

    def test_collect_recovers_truth_in_sim(self):
        truth = board.load_truth(REPLAY)
        robot = SimRobot(HCR3A_MODEL, move_time=0.0)
        cam = board.SimSetupCamera(REPLAY, robot, truth)
        cam.set_board(True)
        mover = motion.Mover(robot, sleep=lambda s: None)
        with tempfile.TemporaryDirectory() as out:
            data = handeye.collect(robot, cam, board.spec_from_six(truth["six_mm"]), mover, out, settle=0.0,
                                   log=lambda *a: None)
            self.assertTrue(os.path.isfile(os.path.join(out, "samples.json")))
        self.assertGreaterEqual(len(data["samples"]), 12)
        self.assertEqual(data["mount_check"]["mount"], "wrist")
        r = handeye.solve(data)
        X = np.array(truth["hand_eye"])
        self.assertEqual(r["mount"], "wrist+")
        self.assertLess(np.linalg.norm(r["X"][:3, 3] - X[:3, 3]), 0.5)
        self.assertLess(rot_deg(r["X"], X), 0.1)
        self.assertTrue(r["passed"])

    @unittest.skipUnless(os.path.isdir(PROTO), "시제품 수집 자료 없음")
    def test_write_hand_eye_same_keys_as_demo(self):
        with open(os.path.join(REPO, "sites", "demo", "hand_eye.json"), encoding="utf-8") as f:
            demo = json.load(f)
        with open(os.path.join(PROTO, "samples.json"), encoding="utf-8") as f:
            r = handeye.solve(json.load(f))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "hand_eye.json")
            handeye.write_hand_eye(p, r)
            with open(p, encoding="utf-8") as f:
                got = json.load(f)
        self.assertLessEqual(set(demo), set(got))
        self.assertEqual(got["q6_sign"], 1)


if __name__ == "__main__":
    unittest.main()
