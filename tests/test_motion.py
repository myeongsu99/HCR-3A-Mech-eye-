"""도착 확인 이동(Mover)과 관절 이동: 거부·경고·정체·정지 요청이면 정지를 보내고 멈춘다."""
import unittest

from trashsort.core import motion
from trashsort.drivers.base import RobotEvent, RobotState

START = ([400.0, -150.0, 250.0], [180.0, 0.0, -90.0])


def st(pos, ori=START[1], moving=False, joint=None):
    return RobotState(position=list(pos), orientation=list(ori), joint=list(joint or [0.0] * 6), servo_on=True,
                      moving=moving, speed=0.2, can_move=not moving)


class FakeRobot:
    """명령을 기록하고, 시험이 current·pending·warnings를 바꾼다."""

    def __init__(self):
        self.current = st(START[0])
        self.calls = []
        self.pending = []           # 아직 꺼내지 않은 RobotEvent
        self.warnings = []

    def state(self):
        s = self.current
        return RobotState(s.position, s.orientation, s.joint, True, s.moving, 0.2, not self.warnings,
                          list(self.warnings))

    def events(self):
        out, self.pending = self.pending, []
        return out

    def move_linear(self, pos, ori):
        self.calls.append(("move_linear", list(pos), list(ori)))

    def move_joint(self, q):
        self.calls.append(("move_joint", list(q)))

    def stop(self):
        self.calls.append(("stop",))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def mover(robot, clock, on_wait=None, stop_requested=lambda: False):
    def wait(dt):
        clock.sleep(dt)
        if on_wait:
            on_wait(clock.t)
    return motion.Mover(robot, clock=clock, sleep=wait, stop_requested=stop_requested)


TARGET = ([400.0, -150.0, 260.0], START[1])


class MoverTests(unittest.TestCase):
    def test_arrives(self):
        r, c = FakeRobot(), Clock()

        def on_wait(t):
            if t > 1.0:
                r.current = st(TARGET[0])
        mover(r, c, on_wait).move(*TARGET)
        self.assertEqual(r.calls[0][0], "move_linear")
        self.assertNotIn(("stop",), r.calls)

    def test_old_events_are_cleared_before_moving(self):
        r, c = FakeRobot(), Clock()
        r.pending = [RobotEvent("error", "이전 알림")]

        def on_wait(t):
            r.current = st(TARGET[0])
        mover(r, c, on_wait).move(*TARGET)
        self.assertNotIn(("stop",), r.calls)

    def test_rejection_raises_rejected_and_stops(self):
        r, c = FakeRobot(), Clock()

        def on_wait(t):
            r.pending.append(RobotEvent("rejected", "move_linear 거부: The motion with given parameters is not runnable"))
        with self.assertRaises(motion.Rejected) as cm:
            mover(r, c, on_wait).move(*TARGET)
        self.assertIn("거부", str(cm.exception))
        self.assertIn(("stop",), r.calls)

    def test_error_event_is_not_rejection(self):
        """응답 없음은 실행됐는지 모른다 → 건너뛰지 않고 전체 중단."""
        r, c = FakeRobot(), Clock()

        def on_wait(t):
            r.pending.append(RobotEvent("error", "move_linear: 응답이 없습니다. 실행 여부를 알 수 없습니다."))
        with self.assertRaises(motion.Abort) as cm:
            mover(r, c, on_wait).move(*TARGET)
        self.assertNotIsInstance(cm.exception, motion.Rejected)
        self.assertIn(("stop",), r.calls)

    def test_warning_aborts(self):
        r, c = FakeRobot(), Clock()

        def on_wait(t):
            r.warnings = ["비상정지"]
        with self.assertRaises(motion.Abort) as cm:
            mover(r, c, on_wait).move(*TARGET)
        self.assertIn("비상정지", str(cm.exception))
        self.assertIn(("stop",), r.calls)

    def test_moving_without_progress_aborts(self):
        """직접교시 중처럼 움직이는 중인데 목표 쪽으로 안 가면 멈춘다."""
        r, c = FakeRobot(), Clock()
        r.current = st(START[0], moving=True)
        with self.assertRaises(motion.Abort) as cm:
            mover(r, c).move(*TARGET)
        self.assertIn("움직이지", str(cm.exception))
        self.assertLess(c.t, 5.0)
        self.assertIn(("stop",), r.calls)

    def test_stopped_off_target_aborts(self):
        r, c = FakeRobot(), Clock()

        def on_wait(t):
            if t > 0.5:
                r.current = st([400.0, -150.0, 255.0])
        with self.assertRaises(motion.Abort):
            mover(r, c, on_wait).move(*TARGET)

    def test_stop_request_aborts(self):
        r, c = FakeRobot(), Clock()
        with self.assertRaises(motion.Abort) as cm:
            mover(r, c, stop_requested=lambda: True).move(*TARGET)
        self.assertIn("정지", str(cm.exception))
        self.assertIn(("stop",), r.calls)


class JointMoveTests(unittest.TestCase):
    def test_joint_steps_split_big_moves(self):
        steps = motion.joint_steps([0.0] * 6, [50.0, 0, 0, 0, 0, -10.0])
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[-1], [50.0, 0, 0, 0, 0, -10.0])
        self.assertLessEqual(max(abs(a - b) for a, b in zip([0.0] * 6, steps[0])), motion.JOINT_STEP)

    def test_move_joint_wait_arrives(self):
        r = FakeRobot()
        goal = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        r.current = st(START[0], joint=goal)
        self.assertEqual(motion.move_joint_wait(r, goal).joint, goal)
        self.assertEqual(r.calls[0], ("move_joint", goal))

    def test_move_joint_wait_event_aborts(self):
        r = FakeRobot()
        r.pending = []
        orig = r.move_joint

        def move_joint(q):
            orig(q)
            r.pending.append(RobotEvent("rejected", "move_joint 거부"))
        r.move_joint = move_joint
        with self.assertRaises(motion.Abort):
            motion.move_joint_wait(r, [1.0] * 6)
        self.assertIn(("stop",), r.calls)


class SpeedCheckTests(unittest.TestCase):
    def test_matching_speed(self):
        self.assertIsNone(motion.speed_error(0.1, 0.10))

    def test_other_speed(self):
        self.assertIn("20%", motion.speed_error(0.2, 0.10))

    def test_unknown_speed(self):
        self.assertIsNotNone(motion.speed_error(None, 0.10))


if __name__ == "__main__":
    unittest.main()
