"""장비 연결 규격 시험. 새 로봇 드라이버도 RobotContract를 통과해야 한다."""
import json
import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from trashsort import config
from trashsort.core import geometry as geo
from trashsort.drivers.base import RobotEvent
from trashsort.drivers.gripper import FakeGripper
from trashsort.drivers.hcr3a import HCR3A_MODEL
from trashsort.drivers.sim import ReplayCamera, SimRobot

ORI = [180.0, 0.0, -110.65]


def wait_until(cond, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


class RobotContract:
    """하위 클래스가 make_robot()(움직임이 0.2초 안에 끝나는 로봇)과 reject_next(robot, text)를 준다."""

    def make_robot(self):
        raise NotImplementedError

    def reject_next(self, robot, text):
        raise NotImplementedError

    def setUp(self):
        self.robot = self.make_robot()

    def tearDown(self):
        self.robot.close()

    def test_state_has_fields(self):
        s = self.robot.state()
        self.assertEqual(len(s.joint), 6)
        self.assertEqual(len(s.position), 3)
        self.assertEqual(len(s.orientation), 3)
        self.assertTrue(s.can_move)
        self.assertFalse(s.moving)
        self.assertEqual(s.warnings, [])

    def test_move_linear_reaches_target(self):
        p = list(np.add(self.robot.state().position, [20.0, 10.0, -15.0]))
        self.robot.move_linear(p, self.robot.state().orientation)
        self.assertTrue(wait_until(lambda: not self.robot.state().moving
                                   and np.linalg.norm(np.subtract(self.robot.state().position, p)) < 0.01))

    def test_rejection_is_an_event(self):
        self.robot.events()
        self.reject_next(self.robot, "move_linear 거부: singular points")
        self.robot.move_linear(list(np.add(self.robot.state().position, [10.0, 0, 0])), self.robot.state().orientation)
        ev = []
        self.assertTrue(wait_until(lambda: ev.extend(self.robot.events()) or ev))
        self.assertEqual(ev[0].kind, "rejected")
        self.assertIn("거부", ev[0].text)
        self.assertEqual(self.robot.events(), [])

    def test_stop_halts(self):
        start = self.robot.state().position
        self.robot.move_linear(list(np.add(start, [60.0, 0, 0])), self.robot.state().orientation)
        time.sleep(0.05)
        self.robot.stop()
        time.sleep(0.05)
        a = self.robot.state().position
        time.sleep(0.2)
        np.testing.assert_allclose(self.robot.state().position, a, atol=0.01)
        self.assertLess(np.linalg.norm(np.subtract(a, start)), 59.0)


class SimRobotContract(RobotContract, unittest.TestCase):
    def make_robot(self):
        return SimRobot(HCR3A_MODEL, move_time=0.2)

    def reject_next(self, robot, text):
        robot.fail_next(text)

    def test_warning_shows_in_state(self):
        self.robot.set_warning("연결 끊김")
        s = self.robot.state()
        self.assertEqual(s.warnings, ["연결 끊김"])
        self.assertFalse(s.can_move)

    def test_starts_at_model_home(self):
        np.testing.assert_allclose(self.robot.state().joint, HCR3A_MODEL.home_joint, atol=1e-9)
        self.assertIs(self.robot.model, HCR3A_MODEL)


class CameraAndGripperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = self.tmp.name
        cv2.imwrite(os.path.join(self.folder, "image.png"), np.full((8, 10, 3), 7, np.uint8))
        np.save(os.path.join(self.folder, "depth.npy"), np.full((8, 10), 500.0, np.float32))

    def tearDown(self):
        self.tmp.cleanup()

    def test_replay_camera_reads_folder(self):
        with open(os.path.join(self.folder, "K.json"), "w") as f:
            json.dump({"K": [[1800, 0, 640], [0, 1800, 512], [0, 0, 1]]}, f)
        cam = ReplayCamera(self.folder)
        fr = cam.capture()
        self.assertEqual(fr.rgb.shape, (8, 10, 3))
        self.assertEqual(fr.depth.shape, (8, 10))
        self.assertEqual(cam.K[0, 0], 1800)
        fr.rgb[:] = 0                                               # 돌려준 것은 복사본
        self.assertEqual(int(cam.capture().rgb[0, 0, 0]), 7)
        cam.close()

    def test_replay_camera_needs_K(self):
        with self.assertRaises(config.ConfigError) as e:
            ReplayCamera(self.folder)
        self.assertIn("K.json", str(e.exception))

    def test_fake_gripper(self):
        g = FakeGripper(0.0)
        g.open(80.0)
        self.assertTrue(g.close("strong"))
        self.assertFalse(g.real)


if __name__ == "__main__":
    unittest.main()
