"""실행: .\.venv\Scripts\python.exe -m unittest spike/calib/test_hand_eye_collect.py"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_eye_collect as hc  # noqa: E402
import handeye_math as hm  # noqa: E402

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


    def test_rejection_is_distinguished(self):
        """컨트롤러 거부(FAIL_SET)는 실행되지 않은 것 → 건너뛸 수 있다."""
        s, c = FakeSession(), Clock()

        def on_wait(t):
            s.notices.append("move_linear 거부: The motion with given parameters is not runnable")
        with self.assertRaises(hc.Rejected):
            mover(s, c, on_wait).move([400.0, -150.0, 260.0], START[1])

    def test_no_response_is_not_rejection(self):
        """응답 없음은 실행됐는지 모른다 → 건너뛰지 않고 전체 중단."""
        s, c = FakeSession(), Clock()

        def on_wait(t):
            s.notices.append("move_linear: 응답이 없습니다. 실행 여부를 알 수 없습니다.")
        with self.assertRaises(hc.Abort) as cm:
            mover(s, c, on_wait).move([400.0, -150.0, 260.0], START[1])
        self.assertNotIsInstance(cm.exception, hc.Rejected)


class InstantSession(FakeSession):
    """명령 즉시 도착. reject에 든 위치(x 기준)는 거부하고 움직이지 않는다."""

    def __init__(self, reject=()):
        super().__init__()
        self.reject = set(reject)

    def move_linear(self, pos, ori):
        super().move_linear(pos, ori)
        if round(pos[0]) in self.reject:
            self.notices.append("move_linear 거부: singular points")
        else:
            self.current = st(pos, ori)


class VisitTests(unittest.TestCase):
    def targets(self, xs):
        return [(f"v{i}", [hm.pose_to_T([x, -150.0, 250.0], START[1])]) for i, x in enumerate(xs)]

    def test_waypoints_are_visited_in_order(self):
        s = InstantSession()
        via = hm.pose_to_T([380.0, -150.0, 250.0], START[1])
        goal = hm.pose_to_T([430.0, -150.0, 250.0], START[1])
        arrived = []
        current = lambda: hm.pose_to_T(s.current.position, s.current.orientation)  # noqa: E731
        hc.visit_all([("v0", [via, goal])], mover(s, Clock()), current, arrived.append, 300.0)
        xs = [round(c[1][0]) for c in s.calls if c[0] == "move_linear"]
        self.assertEqual(xs, [380, 430])
        self.assertEqual(arrived, ["v0"])

    def visit(self, s, xs, **kw):
        arrived = []
        current = lambda: hm.pose_to_T(s.current.position, s.current.orientation)  # noqa: E731
        skipped = hc.visit_all(self.targets(xs), mover(s, Clock()), current, arrived.append, 300.0, **kw)
        return arrived, skipped

    def test_rejected_view_is_skipped_and_next_starts_from_actual_pose(self):
        s = InstantSession(reject={440})
        arrived, skipped = self.visit(s, [420.0, 440.0, 430.0])
        self.assertEqual(arrived, ["v0", "v2"])
        self.assertEqual(skipped, ["v1"])
        self.assertEqual(round(s.current.position[0]), 430)

    def test_too_many_rejections_abort(self):
        s = InstantSession(reject={440, 450})
        with self.assertRaises(hc.Abort) as cm:
            self.visit(s, [440.0, 450.0, 430.0], max_skips=2)
        self.assertNotIsInstance(cm.exception, hc.Rejected)


class SpeedCheckTests(unittest.TestCase):
    """11-17: 연결 때 robot_speed 0.1이 FAIL_SET → 이전 20%가 남아 있을 수 있다."""

    def test_matching_speed(self):
        self.assertIsNone(hc.speed_error(0.1, 0.10))

    def test_other_speed(self):
        self.assertIn("20%", hc.speed_error(0.2, 0.10))

    def test_unknown_speed(self):
        self.assertIsNotNone(hc.speed_error(None, 0.10))


class FrameCheckTests(unittest.TestCase):
    def test_flange_frame_passes(self):
        self.assertIsNone(hc.frame_check_error(START[0], [400.0, -150.0, 260.0], 10.0))

    def test_tcp_frame_detected(self):
        self.assertIsNotNone(hc.frame_check_error(START[0], [400.0, -150.0, 350.0], 10.0))


class SpinCheckTests(unittest.TestCase):
    """플랜지만 10° 돌려 6축 부호와 카메라가 같이 도는지 본다."""

    def test_wrist_mount_positive_sign(self):
        r = hc.spin_check(20.0, 30.0, [0, 0, 400], [0.2, -0.1, 400.1], 10.0)
        self.assertEqual((r["mount"], r["sign"]), ("wrist", 1))

    def test_negative_sign_across_wrap(self):
        r = hc.spin_check(-175.0, 175.0, [0, 0, 400], [0, 0, 400], 10.0)
        self.assertEqual(r["sign"], -1)

    def test_camera_turning_with_flange(self):
        r = hc.spin_check(0.0, 10.0, [0, 0, 400], [20.0, 5.0, 400], 10.0)
        self.assertEqual(r["mount"], "flange")

    def test_board_missing_leaves_mount_unknown(self):
        r = hc.spin_check(0.0, -10.0, [0, 0, 400], None, 10.0)
        self.assertEqual((r["mount"], r["sign"]), (None, -1))

    def test_joint6_change_not_matching_gives_no_sign(self):
        r = hc.spin_check(0.0, 2.0, [0, 0, 400], [0, 0, 400], 10.0)
        self.assertIsNone(r["sign"])


if __name__ == "__main__":
    unittest.main()
