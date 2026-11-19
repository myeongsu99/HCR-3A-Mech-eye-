"""실행: .\.venv\Scripts\python.exe -m unittest spike/calib/test_hand_eye_solve.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_eye_solve as hs  # noqa: E402


class RecordedMountTests(unittest.TestCase):
    """수집 때 장착 확인 결과가 있으면 그것을 쓰고, 없으면 흩어짐으로 고른다(None)."""

    def test_wrist_with_sign(self):
        self.assertEqual(hs.recorded_mount({"mount": "wrist", "sign": 1}), "wrist+")
        self.assertEqual(hs.recorded_mount({"mount": "wrist", "sign": -1}), "wrist-")

    def test_flange(self):
        self.assertEqual(hs.recorded_mount({"mount": "flange", "sign": 1}), "flange")

    def test_unknown(self):
        self.assertIsNone(hs.recorded_mount(None))
        self.assertIsNone(hs.recorded_mount({"mount": None, "sign": 1}))
        self.assertIsNone(hs.recorded_mount({"mount": "wrist", "sign": None}))


if __name__ == "__main__":
    unittest.main()
