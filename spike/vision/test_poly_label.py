"""겹친 장면 손 라벨: 라벨 줄 만들기, 홈 사진 폴더 넣기 → 데이터로 옮기기."""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset as ds  # noqa: E402
import poly_label as pl  # noqa: E402


class LabelLineTests(unittest.TestCase):
    def test_class_ids_and_normalized(self):
        lines = pl.label_lines([("can", [(0, 0), (100, 0), (100, 50)]),
                                ("plastic_bottle", [(10, 10), (20, 10), (20, 20), (10, 20)])], 200, 100)
        self.assertEqual([l.split()[0] for l in lines], ["1", "0"])
        self.assertEqual(lines[0].split()[1:], ["0.000000", "0.000000", "0.500000", "0.000000", "0.500000", "0.500000"])

    def test_too_few_points_dropped(self):
        self.assertEqual(pl.label_lines([("can", [(0, 0), (1, 1)])], 10, 10), [])


class FolderTests(unittest.TestCase):
    def test_add_then_move_keeps_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            shot = os.path.join(tmp, "20261201_182702_228")
            os.makedirs(shot)
            cv2.imwrite(os.path.join(shot, "image.png"), np.zeros((20, 30, 3), np.uint8))
            np.save(os.path.join(shot, "depth.npy"), np.full((20, 30), 500.0, np.float32))
            raw, data = os.path.join(tmp, "raw"), os.path.join(tmp, "data")
            names = pl.add_folders([shot], raw=raw)
            self.assertEqual(names, ["mixed_20261201_182702_228"])
            img = cv2.imread(os.path.join(raw, "images", names[0] + ".png"))
            pl.move_to_data(names[0], img, ["1 0 0 1 0 1 1"], raw=raw, data=data)
            self.assertFalse(os.path.exists(os.path.join(raw, "images", names[0] + ".png")))
            with open(os.path.join(data, "labels", names[0] + ".txt"), encoding="utf-8") as f:
                self.assertEqual(f.read().split(), "1 0 0 1 0 1 1".split())
            self.assertAlmostEqual(float(np.nanmean(ds.load_depth(data, names[0]))), 500.0, places=1)


if __name__ == "__main__":
    unittest.main()
