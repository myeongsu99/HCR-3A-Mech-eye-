"""HCR-3A 드라이버: hcr3a_remote RobotSession을 감싼다. 실물 대신 같은 함수를 가진 가짜 세션으로 시험."""
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from tests.test_drivers import RobotContract
from trashsort.drivers.hcr3a import HCR3A_MODEL, HCR3ARobot

HOME = ([231.9, -122.1, 395.1], [180.0, 0.0, -110.65])


class FakeRemoteSession:
    """hcr3a_remote.session.RobotSession 흉내: 이동은 0.1초 동안 직선, 알림은 tick 때 생긴다."""

    def __init__(self, ready_after=0, speed_follows=True, warnings=None, servo_on=True):
        self.lock = threading.Lock()
        self.p0 = self.p1 = list(HOME[0])
        self.ori = list(HOME[1])
        self.t0 = -1e9
        self.speed = 0.1
        self.speed_follows = speed_follows
        self.ready_after = ready_after
        self.views = 0
        self.warnings = list(warnings or [])
        self.servo_on = servo_on
        self.notices = []
        self.on_tick = []                     # 다음 tick에 생길 알림
        self.reject = None
        self.calls = []

    def _pos(self):
        s = min(1.0, (time.monotonic() - self.t0) / 0.1)
        return [a + (b - a) * s for a, b in zip(self.p0, self.p1)], s < 1.0

    def connect(self, host, port):
        self.calls.append(("connect", host, port))

    def tick(self):
        with self.lock:
            self.notices += self.on_tick
            self.on_tick = []

    def status(self):
        pos, moving = self._pos()
        return SimpleNamespace(servo_on=self.servo_on, moving=moving, robot_state="IDLE", joint=list(HCR3A_MODEL.home_joint),
                               position=pos, orientation=list(self.ori), speed=self.speed)

    def view(self):
        self.views += 1
        ready = self.views > self.ready_after and not self.warnings and self.servo_on
        return SimpleNamespace(warnings=list(self.warnings), can_move=ready)

    def drain_notices(self):
        with self.lock:
            out, self.notices = self.notices, []
        return out

    def move_linear(self, position, orientation):
        self.calls.append(("move_linear", list(position)))
        if self.reject:
            self.on_tick.append(self.reject)
            self.reject = None
            return
        pos, _ = self._pos()
        self.p0, self.p1, self.t0 = pos, list(position), time.monotonic()
        self.ori = list(orientation)

    def move_joint(self, target):
        self.calls.append(("move_joint", list(target)))

    def stop(self):
        self.calls.append(("stop",))
        pos, _ = self._pos()
        self.p0 = self.p1 = pos
        self.t0 = -1e9

    def set_speed(self, value):
        self.calls.append(("set_speed", value))
        if self.speed_follows:
            self.speed = value

    def shutdown(self, timeout=2.0):
        self.calls.append(("shutdown",))
        return True

    def close(self):
        self.calls.append(("close",))


def connect(fake, speed=0.2, wait_sec=2.0):
    return HCR3ARobot.connect("192.168.10.100", speed, "unused", "unused", session_factory=lambda: fake,
                              wait_sec=wait_sec, settle_sec=0.0)


class HCR3AContract(RobotContract, unittest.TestCase):
    def make_robot(self):
        self.fake = FakeRemoteSession()
        return connect(self.fake)

    def reject_next(self, robot, text):
        self.fake.reject = text


class HCR3ADriverTests(unittest.TestCase):
    def test_model_is_hcr3a(self):
        self.assertIs(connect(FakeRemoteSession()).model, HCR3A_MODEL)

    def test_notice_seen_during_state_is_kept_for_events(self):
        fake = FakeRemoteSession()
        robot = connect(fake)
        robot.events()
        fake.on_tick.append("move_linear 거부: singular points")
        robot.state()                                         # 여기서 tick → 알림을 받아 둔다
        ev = robot.events()
        self.assertEqual([(e.kind, e.text) for e in ev], [("rejected", "move_linear 거부: singular points")])

    def test_other_notice_is_error(self):
        fake = FakeRemoteSession()
        robot = connect(fake)
        robot.events()
        fake.on_tick.append("move_linear: 응답이 없습니다")
        self.assertEqual([e.kind for e in robot.events()], ["error"])

    def test_connect_waits_until_can_move(self):
        fake = FakeRemoteSession(ready_after=3)
        robot = connect(fake)
        self.assertGreaterEqual(fake.views, 4)
        self.assertEqual(fake.calls[0], ("connect", "192.168.10.100", 20001))
        self.assertIn(("set_speed", 0.2), fake.calls)
        self.assertTrue(robot.state().can_move)

    def test_connect_times_out_with_warnings(self):
        fake = FakeRemoteSession(warnings=["비상정지 눌림"])
        with self.assertRaises(ConnectionError) as cm:
            connect(fake, wait_sec=0.3)
        self.assertIn("비상정지 눌림", str(cm.exception))
        self.assertIn(("shutdown",), fake.calls)

    def test_connect_servo_off_says_so(self):
        """경고가 비어 있어도 서보가 꺼져 있으면 원인과 할 일을 알려 준다(빈 목록 [] 대신)."""
        fake = FakeRemoteSession(servo_on=False)
        with self.assertRaises(ConnectionError) as cm:
            connect(fake, wait_sec=0.3)
        self.assertIn("서보", str(cm.exception))
        self.assertIn("펜던트", str(cm.exception))
        self.assertNotIn("[]", str(cm.exception))
        self.assertIn(("shutdown",), fake.calls)

    def test_connect_no_status_says_so(self):
        fake = FakeRemoteSession()
        fake.status = lambda: None
        with self.assertRaises(ConnectionError) as cm:
            connect(fake, wait_sec=0.3)
        self.assertIn("상태", str(cm.exception))
        self.assertNotIn("[]", str(cm.exception))

    def test_speed_mismatch_fails(self):
        fake = FakeRemoteSession(speed_follows=False)
        with self.assertRaises(ConnectionError) as cm:
            connect(fake, speed=0.2)
        self.assertIn("10%", str(cm.exception))

    def test_missing_sdk_folder(self):
        with self.assertRaises(ConnectionError) as cm:
            HCR3ARobot.connect("192.168.10.100", 0.2, "C:/no/such/hcr3a_remote", "logs")
        self.assertIn("hcr3a_remote", str(cm.exception))

    def test_state_none_when_no_status(self):
        fake = FakeRemoteSession()
        robot = connect(fake)
        fake.status = lambda: None
        self.assertIsNone(robot.state())


if __name__ == "__main__":
    unittest.main()
