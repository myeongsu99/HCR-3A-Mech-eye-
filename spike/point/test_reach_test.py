"""도달 시험 계획(로봇 없이). 실행: .\.venv\Scripts\python.exe -m unittest discover -s spike/point -t spike/point -p "test_reach_test.py" """
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "calib")]
import handeye_math as hm  # noqa: E402
import reach_test as rt  # noqa: E402

HOME = ([231.9, -122.1, 395.1], [180.0, 0.0, -110.65])


class PlanTests(unittest.TestCase):
    def segs(self, max_reach):
        return rt.plan(hm.pose_to_T(*HOME), HOME, (530.0, -40.0), 365.0, 265.0, max_reach)

    def test_order_and_heights(self):
        segs = self.segs(570.0)
        self.assertEqual([n for n, _, _ in segs], ["공중", "놓는 높이", "공중(올라옴)", "홈"])
        self.assertAlmostEqual(segs[1][1][-1][2, 3], 265.0, places=6)
        for _, steps, _ in segs[:3]:
            self.assertAlmostEqual(steps[-1][2, 2], -1.0, places=6)       # 도구 똑바로 아래

    def test_passes_with_test_limit_only(self):
        self.assertFalse(any(p for _, _, p in self.segs(570.0)))
        self.assertTrue(any("440" in q for _, _, p in self.segs(440.0) for q in p))

    def test_steps_within_controller_step_limit(self):
        for _, steps, _ in self.segs(570.0):
            for a, b in zip(steps, steps[1:]):
                self.assertLessEqual(math.dist(a[:3, 3], b[:3, 3]), 80.0 + 1e-6)


class ProbeTests(unittest.TestCase):
    """11-25: z 365에서 반경 약 460에서 거부 → 놓는 높이에서 1cm씩 밀어 실제 한계를 잰다."""
    def setUp(self):
        self.start, self.out = rt.probe_plan(hm.pose_to_T(*HOME), HOME, (530.0, -40.0), 265.0, 420.0, 560.0, 10.0)

    def test_start_on_target_line_at_probe_height(self):
        p = self.start[-1][:3, 3]
        self.assertAlmostEqual(math.hypot(p[0], p[1]), 420.0, places=6)
        self.assertAlmostEqual(math.atan2(p[1], p[0]), math.atan2(-40.0, 530.0), places=6)
        self.assertAlmostEqual(p[2], 265.0, places=6)

    def test_outward_steps_10mm_to_max_tool_down(self):
        r = [math.hypot(T[0, 3], T[1, 3]) for T in self.out]
        self.assertAlmostEqual(r[0], 430.0, places=6)
        self.assertAlmostEqual(r[-1], 560.0, places=6)
        for a, b in zip(r, r[1:]):
            self.assertAlmostEqual(b - a, 10.0, places=6)
        for T in self.out:
            self.assertAlmostEqual(T[2, 3], 265.0, places=6)
            self.assertAlmostEqual(T[2, 2], -1.0, places=6)

    def test_start_steps_within_step_limit(self):
        for a, b in zip(self.start, self.start[1:]):
            self.assertLessEqual(math.dist(a[:3, 3], b[:3, 3]), 80.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
