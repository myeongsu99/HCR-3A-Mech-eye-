"""이동 시간 모델: 거리·회전에 따라 늘고, 실측 기록으로 맞춘 값이 실물 사이클과 맞는지."""
import os
import random
import unittest

import numpy as np

from trashsort.core import geometry as hm
from trashsort.plan import layout, review, timing
from trashsort.tools import fit_motion_time as fit

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOGS = os.path.join(REPO, "spike", "robot", "logs")
HOME = [231.9, -122.1, 395.1]


class TimingTests(unittest.TestCase):
    def test_move_time_grows_with_distance(self):
        I = hm.pose_to_T([300, 0, 300], [180, 0, 0])
        near = hm.pose_to_T([310, 0, 300], [180, 0, 0])
        far = hm.pose_to_T([380, 0, 300], [180, 0, 0])
        turn = hm.pose_to_T([300, 0, 300], [180, 0, 20])
        self.assertLess(timing.move_time(I, near), timing.move_time(I, far))
        self.assertGreaterEqual(timing.move_time(I, turn), timing.move_time(I, I))   # 회전으로 시간이 줄지는 않음

    def test_estimate_shape(self):
        l = layout.demo()
        r = review.review(l)
        e = timing.estimate(r["routes"], hm.pose_to_T(*layout.home_pose(l)))
        self.assertEqual(set(e["per_bin"]), {"can", "paper_cup", "plastic_bottle"})
        self.assertGreater(e["mean"], timing.ANALYSIS_SEC)
        self.assertEqual(e["per_hour"], round(3600 / e["mean"]))
        self.assertAlmostEqual(e["mean"], e["move"] + e["stop"] + e["analysis"], places=6)

    def test_fit_recovers_known_model(self):
        rnd = random.Random(1)
        moves = []
        for _ in range(300):
            d, a = rnd.uniform(0, 80), rnd.uniform(0, 20)
            moves.append((d, a, 1.0 + 0.05 * d + 0.02 * a + rnd.gauss(0, 0.02)))
        moves += [(10.0, 0.0, 9.0), (40.0, 5.0, 12.0), (5.0, 1.0, 8.0)]      # 사진·그리퍼로 늘어난 간격
        a, b, c = fit.fit(moves)
        self.assertAlmostEqual(a, 1.0, delta=0.02)
        self.assertAlmostEqual(b, 0.05, delta=0.001)
        self.assertAlmostEqual(c, 0.02, delta=0.003)

    def test_fit_never_negative(self):
        rnd = random.Random(2)
        moves = [(d, a, 1.0 + 0.05 * d - 0.001 * a + rnd.gauss(0, 0.01))
                 for d, a in ((rnd.uniform(0, 80), rnd.uniform(0, 20)) for _ in range(200))]
        a, b, c = fit.fit(moves)
        self.assertEqual(c, 0.0)
        self.assertAlmostEqual(b, 0.05, delta=0.002)

    @unittest.skipUnless(os.path.isdir(LOGS), "실측 기록 없음")
    def test_model_matches_real_cycles(self):
        cycles = fit.load_cycles(LOGS, HOME)
        self.assertGreaterEqual(len(cycles), 8)
        start = hm.pose_to_T(HOME, [180.0, 0.0, -110.65])
        for targets, seconds in cycles:
            pred = timing.targets_time(targets, start) + timing.STOP_SEC
            self.assertLess(abs(pred - seconds) / seconds, 0.15, (pred, seconds))


if __name__ == "__main__":
    unittest.main()
