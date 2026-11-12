import unittest

import teach.remote_path  # noqa: F401
from panel_state import PanelView
from protocol import RobotStatus
from teach.teach_motion import JointHistory
from teach.teach_player import DIRECT_TEACH_HINT, TeachPlayer
from teach.teach_program import Point, Program

WIDE = [(-360.0, 360.0)] * 6


def st(joint, moving=False):
    return RobotStatus(True, moving, "ROBOT_STATE_MOVING" if moving else "ROBOT_STATE_IDLE",
                       [float(v) for v in joint], [300.0, 0.0, 300.0], [180.0, 0.0, 0.0], speed=0.1)


def make_view(can_move=True, warnings=None):
    return PanelView(can_connect=False, can_disconnect=True, can_stop=True, can_servo=True,
                     can_move=can_move, show_auth=False, warnings=list(warnings or []),
                     can_request_control=True)


def j1(value):
    return [value, 0, 0, 0, 0, 0]


def program(*joints):
    return Program([Point(f"P{i + 1}", list(j), [0.0] * 6, "t") for i, j in enumerate(joints)])


class FakeSession:
    def __init__(self, joint=(0,) * 6, instant=False):
        self.current_status = st(joint)
        self.current_view = make_view()
        self.notices = []
        self.busy = False
        self.instant = instant
        self.sent = []
        self.stopped = 0

    def move_joint(self, target):
        self.sent.append(list(target))
        self.busy = not self.instant

    def stop(self):
        self.stopped += 1

    def idle(self):
        return not self.busy

    def status(self):
        return self.current_status

    def view(self):
        return self.current_view

    def drain_notices(self):
        notices, self.notices = self.notices, []
        return notices

    def arrive(self, joint):
        self.busy = False
        self.current_status = st(joint)


class PlayerTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.session = FakeSession()
        self.ranges = WIDE
        self.history = JointHistory()
        for i in range(12):
            self.history.add(st([0] * 6), self.now - 2.2 + i * 0.2)
        self.player = TeachPlayer(self.session, lambda: self.ranges, self.history, clock=lambda: self.now)

    def tick(self, n=1):
        lines = []
        for _ in range(n):
            self.now += 0.1
            lines += self.player.tick()
        return lines

    def test_full_run_visits_points_in_order(self):
        self.player.start(program(j1(5), j1(10)), 0, single=False)
        self.tick()
        self.assertEqual(self.session.sent[0][0], 5)
        self.session.arrive(j1(5))
        self.tick(2)
        self.assertEqual(self.session.sent[1][0], 10)
        self.session.arrive(j1(10))
        self.tick(2)
        self.assertEqual(self.player.state, "done")
        self.assertEqual(len(self.session.sent), 2)

    def test_large_move_split_into_30_degree_segments(self):
        self.player.start(program(j1(70)), 0, single=False)
        self.tick()
        self.assertAlmostEqual(self.session.sent[0][0], 70 / 3)
        self.session.arrive(j1(70 / 3))
        self.tick()
        self.assertAlmostEqual(self.session.sent[1][0], 140 / 3)

    def test_next_segment_from_actual_joints(self):
        self.player.start(program(j1(60)), 0, single=False)
        self.tick()
        self.assertAlmostEqual(self.session.sent[0][0], 20)
        self.session.arrive(j1(19.6))
        self.tick()
        self.assertAlmostEqual(self.session.sent[1][0], 39.8)

    def test_single_step_advances_next_index(self):
        self.player.start(program(j1(5), j1(10)), 0, single=True)
        self.tick()
        self.session.arrive(j1(5))
        self.tick(2)
        self.assertEqual(self.player.state, "done")
        self.assertEqual(self.player.next_index, 1)
        self.assertEqual(len(self.session.sent), 1)

    def test_start_drains_old_notices(self):
        self.session.notices = ["이전 알림"]
        lines = self.player.start(program(j1(5)), 0, single=False)
        self.assertIn("이전 알림", lines)
        self.tick()
        self.assertEqual(self.player.state, "running")

    def test_notice_during_run_aborts_and_stops(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.session.notices = ["move_joint 실패: x"]
        self.tick()
        self.assertEqual(self.player.state, "aborted")
        self.assertIn("실패", self.player.reason)
        self.assertEqual(self.session.stopped, 1)

    def test_rejected_move_adds_direct_teach_hint(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.session.notices = ["move_joint 거부: CTRL_ERROR"]
        self.tick()
        self.assertIn(DIRECT_TEACH_HINT, self.player.reason)

    def test_warning_aborts(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.session.current_view = make_view(False, ["비상정지가 눌려 있습니다. 펜던트에서 처리하세요."])
        self.tick()
        self.assertEqual(self.player.state, "aborted")
        self.assertIn("비상정지", self.player.reason)
        self.assertEqual(self.session.stopped, 1)

    def test_stop_button(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.player.stop()
        self.assertEqual((self.player.state, self.player.reason), ("aborted", "정지"))
        self.assertEqual(self.session.stopped, 1)
        self.session.arrive(j1(5))
        self.tick(2)
        self.assertEqual(len(self.session.sent), 1)

    def test_start_rejected_when_arm_moved_recently(self):
        self.history.add(st([0, 1, 0, 0, 0, 0]), self.now - 1.0)
        reason = self.player.check_start(program(j1(5)), 0)
        self.assertIn("2초", reason)

    def test_start_rejected_out_of_range(self):
        self.ranges = [(-10.0, 10.0)] + WIDE[1:]
        self.assertIn("J1", self.player.check_start(program(j1(20)), 0))

    def test_start_rejected_when_cannot_move(self):
        self.session.current_view = make_view(False, [])
        self.assertEqual(self.player.check_start(program(j1(5)), 0), "지금은 이동할 수 없습니다")

    def test_start_rejected_empty_program(self):
        self.assertEqual(self.player.check_start(Program(), 0), "재생할 점이 없습니다")

    def test_rejected_start_sets_aborted(self):
        self.session.current_view = make_view(False, [])
        self.assertEqual(self.player.start(program(j1(5)), 0, single=False), [])
        self.assertEqual(self.player.state, "aborted")
        self.tick()
        self.assertEqual(self.session.sent, [])

    def test_waits_while_session_busy(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick(3)
        self.assertEqual(len(self.session.sent), 1)

    def test_falls_through_when_busy_never_seen(self):
        self.session.instant = True
        self.player.start(program(j1(5), j1(10)), 0, single=False)
        self.tick()
        self.session.arrive(j1(5))
        self.tick(2)
        self.assertEqual(len(self.session.sent), 1)  # under 0.5 s: still waiting
        self.tick(5)
        self.assertEqual(self.session.sent[1][0], 10)

    def test_exact_30_degree_move_keeps_margin(self):
        self.player.start(program(j1(30.000000000000014)), 0, single=False)
        self.tick()
        self.assertAlmostEqual(self.session.sent[0][0], 15)

    def test_waits_while_tracker_active(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.session.busy = False                       # ACK done, robot still moving
        self.session.current_view = make_view(False, [])
        self.tick(5)
        self.assertEqual(len(self.session.sent), 1)
        self.assertEqual(self.player.state, "running")

    def test_start_rejected_without_two_seconds_of_status(self):
        self.history = JointHistory()
        self.player = TeachPlayer(self.session, lambda: self.ranges, self.history, clock=lambda: self.now)
        self.history.add(st([0] * 6), self.now - 0.2)
        self.assertIn("2초", self.player.check_start(program(j1(5)), 0))

    def run_moving(self, seconds, step_deg):
        """ACK done; controller reports MOVING; joints advance step_deg per 0.1 s tick."""
        self.session.busy = False
        self.session.current_view = make_view(False, [])
        joint = 0.0
        for _ in range(int(seconds * 10)):
            joint += step_deg
            self.session.current_status = st(j1(joint), moving=True)
            self.tick()

    def test_stall_aborts_when_moving_but_joints_still(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.run_moving(3.3, 0.0)   # e.g. pendant direct teaching: accepted, MOVING, arm still
        self.assertEqual(self.player.state, "aborted")
        self.assertIn("움직이지 않습니다", self.player.reason)
        self.assertIn(DIRECT_TEACH_HINT, self.player.reason)
        self.assertEqual(self.session.stopped, 1)

    def test_stall_not_defeated_by_sagging_arm(self):
        # real test 20:40:10: in direct teaching the camera weight made J2/J3 sink while
        # the controller said MOVING; that change must not count as progress
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.session.busy = False
        self.session.current_view = make_view(False, [])
        sag = 0.0
        for _ in range(33):
            sag -= 0.03
            self.session.current_status = st([0, sag, -sag, 0, 0, 0], moving=True)
            self.tick()
        self.assertEqual(self.player.state, "aborted")
        self.assertIn("움직이지 않습니다", self.player.reason)

    def test_no_stall_while_joints_advance(self):
        self.player.start(program(j1(5)), 0, single=False)
        self.tick()
        self.run_moving(4.0, 0.02)  # slow but real motion (0.2 deg/s)
        self.assertEqual(self.player.state, "running")
        self.assertEqual(self.session.stopped, 0)

    def test_plan_reports_segment_count(self):
        current, target, segments = self.player.plan(program([0, 0, 0, -75, 0, 0]), 0)
        self.assertEqual((current, target, segments), ([0.0] * 6, [0, 0, 0, -75, 0, 0], 3))


if __name__ == "__main__":
    unittest.main()
