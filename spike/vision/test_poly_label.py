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


class SamHelperTests(unittest.TestCase):
    def test_visible_part_removes_earlier_objects(self):
        """먼저 둘린 물건(위)이 덮은 곳은 나중 물건(아래)에서 뺀다 → 한 화소는 한 물건에만."""
        top = np.zeros((40, 40), bool)
        top[10:20, :] = True
        lower = np.zeros((40, 40), bool)
        lower[:, 15:25] = True
        vis = pl.visible_part(lower, [top])
        self.assertFalse((vis & top).any())
        self.assertEqual(int(vis.sum()), int(lower.sum()) - 100)

    def test_mask_polygon_keeps_largest_piece(self):
        """아래 물건이 위 물건에 갈려 두 조각이면 큰 조각만(두 물건으로 배우지 않게)."""
        m = np.zeros((100, 100), np.uint8)
        m[10:30, 10:90] = 1          # 큰 조각 1600
        m[60:70, 10:30] = 1          # 작은 조각 200
        p = pl.mask_polygon(m.astype(bool))
        self.assertIsNotNone(p)
        self.assertTrue((p[:, 1] < 40).all())

    def test_mask_polygon_none_for_empty(self):
        self.assertIsNone(pl.mask_polygon(np.zeros((10, 10), bool)))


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
