"""확인 a·b·c 계산(로봇 없이)."""
import os
import unittest

import numpy as np

from trashsort import config
from trashsort.core import cell, kin, vision
from trashsort.drivers.hcr3a import HCR3A_MODEL as M
from trashsort.drivers.sim import SimRobot
from trashsort.setup import board, checks, teach

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPLAY = os.path.join(REPO, "sites", "demo", "replay")
DEMO = config.load_site(os.path.join(REPO, "sites", "demo"), check_files=False)
MOUNT = vision.load_mount(os.path.join(REPO, "sites", "demo", "hand_eye.json"))
C = cell.PickConfig(tip_offset=vision.TIP_OFFSET)
HOME_Q = list(M.home_joint)


class CheckTests(unittest.TestCase):
    def test_point_pose_tip_above_origin(self):
        o = np.array([320.0, -90.0, -13.0])
        pos, ori = checks.point_pose(o, DEMO.home[1], C)
        np.testing.assert_allclose(teach.tool_tip(pos, ori, C), o + [0, 0, checks.POINT_HOVER], atol=0.01)

    def test_board_origin_in_sim(self):
        truth = board.load_truth(REPLAY)
        robot = SimRobot(M, move_time=0.0)
        cam = board.SimSetupCamera(REPLAY, robot, truth)
        cam.set_board(True)
        s = robot.state()
        T_cam = vision.camera_T(s.position, s.orientation, s.joint[5], MOUNT)
        o = checks.board_origin(cam.capture(), board.spec_from_six(truth["six_mm"]), cam.K, T_cam)
        self.assertLess(np.linalg.norm(o - np.array(truth["board_T"])[:3, 3]), 1.0)

    def test_board_origin_none_without_board(self):
        robot = SimRobot(M, move_time=0.0)
        cam = board.SimSetupCamera(REPLAY, robot, board.load_truth(REPLAY))
        self.assertIsNone(checks.board_origin(cam.capture(), board.spec_from_six(145.5), cam.K, np.eye(4)))

    def test_visit_steps_reach_each_bin(self):
        bins = cell.bins_from_config(DEMO.bins)
        for cls in bins:
            steps, problems = checks.visit_steps(cls, bins, DEMO.workspace["source_bin"], -13.0, DEMO.home, C,
                                                 MOUNT, HOME_Q, M)
            self.assertEqual(problems, [], cls)
            self.assertTrue(all(s.kind == "move" for s in steps))
            zs = [T[2, 3] for s in steps for T in s.poses]
            if cls == "plastic_bottle":
                self.assertTrue(any(z <= cell.FAR_Z_MAX + 0.01 for z in zs))
            last = steps[-1].poses[-1]
            self.assertLess(np.linalg.norm(last[:3, 3] - DEMO.home[0]), 0.5)


if __name__ == "__main__":
    unittest.main()
