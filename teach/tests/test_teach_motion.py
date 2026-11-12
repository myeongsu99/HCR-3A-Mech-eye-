import unittest

import teach.remote_path  # noqa: F401  (puts hcr3a_remote on sys.path)
from protocol import RobotStatus
from teach.teach_motion import CaptureRejected, JointHistory, capture_point


def st(joint, moving=False):
    return RobotStatus(True, moving, "ROBOT_STATE_MOVING" if moving else "ROBOT_STATE_IDLE",
                       list(joint), [300.0, 0.0, 300.0], [180.0, 0.0, 0.0], speed=0.1)


def still(history, times, joint=(0,) * 6):
    for t in times:
        history.add(st(joint), t)


class JointHistoryTests(unittest.TestCase):
    def test_same_status_object_counted_once(self):
        h = JointHistory()
        s = st([0] * 6)
        for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            h.add(s, t)
        self.assertFalse(h.stable(0.6))

    def test_three_still_samples_stable(self):
        h = JointHistory()
        still(h, (0.0, 0.2, 0.4))
        self.assertTrue(h.stable(0.5))

    def test_small_motion_breaks_stability(self):
        h = JointHistory()
        still(h, (0.0, 0.2))
        h.add(st([0.06, 0, 0, 0, 0, 0]), 0.4)
        self.assertFalse(h.stable(0.5))

    def test_moved_within_two_seconds(self):
        h = JointHistory()
        h.add(st([0, 0, 1, 0, 0, 0]), 0.0)
        still(h, (0.2, 0.4))
        self.assertTrue(h.moved_within(1.9))
        self.assertFalse(h.moved_within(2.5))

    def test_old_samples_dropped(self):
        h = JointHistory(keep_sec=3.0)
        h.add(st([5, 0, 0, 0, 0, 0]), 0.0)
        still(h, (3.5, 4.0))
        self.assertFalse(h.moved_within(4.0, window=10.0))


class CapturePointTests(unittest.TestCase):
    def test_capture_ok(self):
        h = JointHistory()
        still(h, (0.0, 0.2, 0.4), joint=(1, 2, 3, 4, 5, 6))
        p = capture_point(st([1, 2, 3, 4, 5, 6]), h, 0.5, "P1", "2026-11-12T20:00:00")
        self.assertEqual(p.name, "P1")
        self.assertEqual(p.joint, [1, 2, 3, 4, 5, 6])
        self.assertEqual(p.flange, [300.0, 0.0, 300.0, 180.0, 0.0, 0.0])
        self.assertEqual(p.saved_at, "2026-11-12T20:00:00")

    def test_reject_stale(self):
        h = JointHistory()
        still(h, (0.0, 0.2, 0.4))
        with self.assertRaises(CaptureRejected) as cm:
            capture_point(st([0] * 6), h, 1.0, "P1", "t")
        self.assertIn("0.5초", str(cm.exception))

    def test_reject_moving_state(self):
        h = JointHistory()
        still(h, (0.0, 0.2, 0.4))
        with self.assertRaises(CaptureRejected):
            capture_point(st([0] * 6, moving=True), h, 0.5, "P1", "t")

    def test_reject_not_stable(self):
        h = JointHistory()
        still(h, (0.0, 0.2))
        h.add(st([0, 0.1, 0, 0, 0, 0]), 0.4)
        with self.assertRaises(CaptureRejected):
            capture_point(st([0, 0.1, 0, 0, 0, 0]), h, 0.5, "P1", "t")


if __name__ == "__main__":
    unittest.main()
