"""조그 한 번의 목표와 검사(로봇 없이)."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from trashsort.core import geometry as hm
from trashsort.core import kin
from trashsort.drivers.hcr3a import HCR3A_MODEL as M
from trashsort.setup import jog

HOME_Q = list(M.home_joint)


def state_at(q):
    pos, ori = hm.T_to_pose(kin.fk(M, q))
    return SimpleNamespace(position=pos, orientation=ori, joint=list(q))


def state_pose(pos, ori):
    q = kin.ik(M, hm.pose_to_T(pos, ori), HOME_Q)
    return SimpleNamespace(position=list(pos), orientation=list(ori), joint=list(q))


class JogTests(unittest.TestCase):
    def test_linear_x_moves_base_x_only(self):
        s = state_at(HOME_Q)
        T = jog.linear_target(s, "x", 10.0)
        np.testing.assert_allclose(T[:3, 3] - np.array(s.position), [10, 0, 0], atol=1e-9)
        np.testing.assert_allclose(T[:3, :3], hm.pose_to_T(s.position, s.orientation)[:3, :3], atol=1e-12)

    def test_rz_rotates_about_tool_axis(self):
        s = state_at(HOME_Q)
        T = jog.linear_target(s, "rz", 5.0)
        pos, ori = hm.T_to_pose(T)
        np.testing.assert_allclose(pos, s.position, atol=1e-9)
        self.assertAlmostEqual(hm.angle_diff(ori[2], s.orientation[2] + 5.0), 0.0, places=6)
        self.assertAlmostEqual(hm.angle_diff(ori[0], s.orientation[0]), 0.0, places=6)

    def test_floor_blocks(self):
        s = state_pose([300.0, -100.0, 85.0], [180.0, 0.0, -110.65])
        probs = jog.linear_problems(M, s, jog.linear_target(s, "z", -10.0))
        self.assertTrue(probs and "바닥" in probs[0], probs)

    def test_near_base_blocks(self):
        s = state_pose([205.0, 0.0, 300.0], [180.0, 0.0, -110.65])
        probs = jog.linear_problems(M, s, jog.linear_target(s, "x", -10.0))
        self.assertTrue(probs and "반경" in probs[0], probs)

    def test_ok_move_has_no_problems(self):
        s = state_at(HOME_Q)
        self.assertEqual(jog.linear_problems(M, s, jog.linear_target(s, "z", 10.0)), [])

    def test_joint_target_and_j3_limit(self):
        q = list(HOME_Q)
        self.assertEqual(jog.joint_target(SimpleNamespace(joint=q), 5, 5.0)[5], q[5] + 5.0)
        q[2] = 159.0
        probs = jog.joint_problems(M, jog.joint_target(SimpleNamespace(joint=q), 2, 5.0))
        self.assertTrue(any("3축" in p for p in probs), probs)

    def test_allowed_steps(self):
        self.assertTrue(jog.step_ok("linear", "x", -50.0))
        self.assertFalse(jog.step_ok("linear", "x", 7.0))
        self.assertTrue(jog.step_ok("linear", "rz", 5.0))
        self.assertFalse(jog.step_ok("linear", "rz", 10.0))
        self.assertTrue(jog.step_ok("joint", 3, -1.0))
        self.assertFalse(jog.step_ok("joint", 6, 1.0))


if __name__ == "__main__":
    unittest.main()
