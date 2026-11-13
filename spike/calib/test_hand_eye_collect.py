"""실행: .\.venv\Scripts\python.exe -m unittest spike/calib/test_hand_eye_collect.py"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_eye_collect as hc  # noqa: E402

START = ([400.0, -150.0, 250.0], [180.0, 0.0, -90.0])


def st(pos, ori=START[1], moving=False):
    return SimpleNamespace(position=list(pos), orientation=list(ori), moving=moving, joint=[0.0] * 6)


class FakeSession:
    """move_linear를 받으면 script에 따라 상태를 바꾼다. script(now, target) -> status"""

    def __init__(self, script=None):
        self.current = st(START[0])
        self.calls = []
        self.notices = []
        self.warnings = []
        self.script = script

    def move_linear(self, pos, ori):
        self.calls.append(("move_linear", list(pos), list(ori)))
        self.target = (list(pos), list(ori))

    def stop(self):
        self.calls.append(("stop",))

    def tick(self):
        pass

    def status(self):
        return self.current

    def drain_notices(self):
        n, self.notices = self.notices, []
        return n

    def view(self):
        return SimpleNamespace(warnings=list(self.warnings), can_move=not self.warnings)

    def idle(self):
        return True


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def mover(session, clock, on_wait=None, stop_key=lambda: False):
    def wait(dt):
        clock.sleep(dt)
        if on_wait:
            on_wait(clock.t)
    return hc.Mover(session, clock=clock, sleep=wait, stop_requested=stop_key)


class MoverTests(unittest.TestCase):
    def test_arrives(self):
        s, c = FakeSession(), Clock()
        target = ([400.0, -150.0, 260.0], START[1])

        def on_wait(t):
            if t > 1.0:
                s.current = st(target[0])
        mover(s, c, on_wait).move(*target)
        self.assertEqual(s.calls[0][0], "move_linear")
        self.assertNotIn(("stop",), s.calls)

    def test_notice_aborts_and_stops(self):
        s, c = FakeSession(), Clock()
        s.notices = ["이전 알림"]          # 명령 전에 쌓인 알림은 비우고 시작한다

        def on_wait(t):
            s.notices.append("move_linear 거부: 범위")
        with self.assertRaises(hc.Abort) as cm:
            mover(s, c, on_wait).move([400.0, -150.0, 260.0], START[1])
        self.assertIn("거부", str(cm.exception))
        self.assertIn(("stop",), s.calls)

    def test_warning_aborts(self):
        s, c = FakeSession(), Clock()

        def on_wait(t):
            s.warnings = ["비상정지"]
        with self.assertRaises(hc.Abort):
            mover(s, c, on_wait).move([400.0, -150.0, 260.0], START[1])
        self.assertIn(("stop",), s.calls)

    def test_moving_without_progress_aborts(self):
        """직접교시 중처럼 MOVING인데 목표 쪽으로 안 가면 멈춘다."""
        s, c = FakeSession(), Clock()
        s.current = st(START[0], moving=True)
        with self.assertRaises(hc.Abort) as cm:
            mover(s, c).move([400.0, -150.0, 260.0], START[1])
        self.assertIn("움직이지", str(cm.exception))
        self.assertLess(c.t, 5.0)
        self.assertIn(("stop",), s.calls)

    def test_stopped_off_target_aborts(self):
        s, c = FakeSession(), Clock()

        def on_wait(t):
            if t > 0.5:
                s.current = st([400.0, -150.0, 255.0])  # 중간에서 멈춤
        with self.assertRaises(hc.Abort):
            mover(s, c, on_wait).move([400.0, -150.0, 260.0], START[1])

    def test_escape_aborts(self):
        s, c = FakeSession(), Clock()
        with self.assertRaises(hc.Abort) as cm:
            mover(s, c, stop_key=lambda: True).move([400.0, -150.0, 260.0], START[1])
        self.assertIn("Esc", str(cm.exception))
        self.assertIn(("stop",), s.calls)


class FrameCheckTests(unittest.TestCase):
    def test_flange_frame_passes(self):
        self.assertIsNone(hc.frame_check_error(START[0], [400.0, -150.0, 260.0], 10.0))

    def test_tcp_frame_detected(self):
        self.assertIsNotNone(hc.frame_check_error(START[0], [400.0, -150.0, 350.0], 10.0))


if __name__ == "__main__":
    unittest.main()
