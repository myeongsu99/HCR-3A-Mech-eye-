import json
import os
import tempfile
import unittest

from teach.teach_program import (FORMAT, Point, Program, ProgramError, load_program,
                                 out_of_range, save_program, split_move)


def point(name, joint=None):
    return Point(name, list(joint or [0.0] * 6), [300.0, 0.0, 300.0, 180.0, 0.0, 0.0],
                 "2026-11-12T20:00:00")


class SplitMoveTests(unittest.TestCase):
    def test_exactly_30_is_one_segment(self):
        self.assertEqual(split_move([0] * 6, [30, 0, 0, 0, 0, 0]), [[30, 0, 0, 0, 0, 0]])

    def test_just_over_30_is_two_segments(self):
        segs = split_move([0] * 6, [30.01, 0, 0, 0, 0, 0])
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0][0], 15.005)
        self.assertEqual(segs[-1], [30.01, 0, 0, 0, 0, 0])

    def test_largest_axis_sets_count_and_all_axes_interpolate(self):
        segs = split_move([0] * 6, [-75, 10, 0, 0, 0, 0])
        self.assertEqual(len(segs), 3)
        self.assertEqual([round(s[0], 6) for s in segs], [-25, -50, -75])
        self.assertTrue(all(abs(b - a) <= 30
                            for s0, s1 in zip([[0] * 6] + segs, segs) for a, b in zip(s0, s1)))

    def test_no_difference_returns_end(self):
        self.assertEqual(split_move([1] * 6, [1] * 6), [[1] * 6])


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, text):
        path = os.path.join(self.dir.name, "p.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def valid_body(self, joint="[0, 0, 0, 0, 0, 0]"):
        return ('{"format": "hcr3a-teach/1", "robot_model": "HCR3", "created": "", "points": '
                '[{"name": "P1", "joint": %s, "flange": [1, 2, 3, 4, 5, 6], "saved_at": "t"}]}' % joint)

    def test_next_name_fills_gap(self):
        program = Program([point("P1"), point("P3")])
        self.assertEqual(program.next_name(), "P2")

    def test_move_clamps_at_edges(self):
        program = Program([point("P1"), point("P2")])
        self.assertEqual(program.move(0, -1), 0)
        self.assertEqual([p.name for p in program.points], ["P1", "P2"])
        self.assertEqual(program.move(0, 1), 1)
        self.assertEqual([p.name for p in program.points], ["P2", "P1"])

    def test_rename_empty_rejected(self):
        program = Program([point("P1")])
        with self.assertRaises(ProgramError):
            program.rename(0, "  ")

    def test_save_load_roundtrip(self):
        program = Program([point("P1", [1, 2, 3, 4, 5, 6]), point("home")])
        path = os.path.join(self.dir.name, "out.json")
        save_program(program, path)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["format"], FORMAT)
        loaded = load_program(path)
        self.assertEqual(loaded.points, program.points)
        self.assertTrue(loaded.created)

    def test_load_rejects_wrong_format(self):
        path = self.write(self.valid_body().replace("hcr3a-teach/1", "x"))
        with self.assertRaises(ProgramError):
            load_program(path)

    def test_load_rejects_five_joints(self):
        with self.assertRaises(ProgramError):
            load_program(self.write(self.valid_body("[0, 0, 0, 0, 0]")))

    def test_load_rejects_nan(self):
        with self.assertRaises(ProgramError):
            load_program(self.write(self.valid_body("[0, 0, NaN, 0, 0, 0]")))

    def test_load_rejects_bool_joint(self):
        with self.assertRaises(ProgramError):
            load_program(self.write(self.valid_body("[0, true, 0, 0, 0, 0]")))

    def test_out_of_range_reports_axis(self):
        program = Program([point("P1", [0, 20, 0, 0, 0, 0])])
        ranges = [(-360, 360), (-10, 10)] + [(-360, 360)] * 4
        self.assertIn("J2", out_of_range(program, ranges))

    def test_in_range_returns_none(self):
        program = Program([point("P1", [0, 5, 0, 0, 0, 0])])
        self.assertIsNone(out_of_range(program, [(-10, 10)] * 6))


if __name__ == "__main__":
    unittest.main()
