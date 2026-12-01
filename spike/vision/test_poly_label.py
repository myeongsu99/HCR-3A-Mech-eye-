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

    def test_split_object_joined_into_one_polygon(self):
        """아래 물건이 위 물건에 갈려 두 조각이면 두 조각을 한 테두리로 잇는다(한 물건, 두 물건으로 배우지 않게)."""
        m = np.zeros((100, 100), bool)
        m[10:30, 10:90] = True       # 조각 1600
        m[60:80, 10:70] = True       # 조각 1200 (가운데 30~60은 위 물건에 가려짐)
        p = pl.mask_polygon(m)
        filled = pl.poly_mask(p, m.shape)
        self.assertGreater(np.count_nonzero(filled & m), 0.95 * m.sum())
        self.assertLess(np.count_nonzero(filled & ~m), 0.05 * m.sum())

    def test_specks_dropped(self):
        m = np.zeros((100, 100), bool)
        m[10:50, 10:90] = True       # 물건 3200
        m[80:84, 80:84] = True       # 테두리 잡티 16
        filled = pl.poly_mask(pl.mask_polygon(m), m.shape)
        self.assertFalse(filled[82, 82])

    def test_mask_polygon_none_for_empty(self):
        self.assertIsNone(pl.mask_polygon(np.zeros((10, 10), bool)))


class PrelabelTests(unittest.TestCase):
    def test_top_first_by_depth_and_no_depth_first(self):
        """가까운(뎁스 작은) 물건이 위. 뎁스가 거의 없는 물건(투명 병)은 맨 위로 친다."""
        a = np.zeros((10, 10), bool); a[0:5] = True
        b = np.zeros((10, 10), bool); b[5:10] = True
        c = np.zeros((10, 10), bool); c[:, 0:2] = True
        depth = np.full((10, 10), 500.0, np.float32)
        depth[0:5] = 520.0                       # a는 멀다(아래)
        depth[:, 0:2] = np.nan                   # c는 뎁스 없음
        self.assertEqual(pl.order_top_first([a, b, c], depth), [2, 1, 0])

    def test_load_objects_round_trip(self):
        lines = pl.label_lines([("paper_cup", [(10, 10), (60, 10), (60, 40), (10, 40)])], 100, 80)
        objs = pl.load_objects(lines, (80, 100))
        self.assertEqual(objs[0][0], "paper_cup")
        self.assertAlmostEqual(int(objs[0][2].sum()), 51 * 31, delta=120)


class EditTests(unittest.TestCase):
    def objs(self):
        a = np.zeros((60, 60), bool); a[10:30, 5:55] = True
        pa = pl.mask_polygon(a)
        return [("can", pa, pl.poly_mask(pa, a.shape))]

    def test_put_in_front_cuts_existing(self):
        """빠뜨린 물건이 위에 있으면(f) 기존 물건에서 그 자리를 뺀다."""
        top = np.zeros((60, 60), bool); top[:, 25:35] = True
        out = pl.put_in_front(self.objs(), top, "plastic_bottle", (60, 60))
        self.assertEqual([c for c, _, _ in out], ["can", "plastic_bottle"])
        self.assertLess(np.count_nonzero(out[0][2] & top), 30)   # 갈린 두 조각을 잇는 폭 0 다리가 지나는 한 줄뿐
        self.assertEqual(int(out[1][2].sum()), int(top.sum()))

    def test_object_at(self):
        self.assertEqual(pl.object_at(self.objs(), 20, 15), 0)
        self.assertIsNone(pl.object_at(self.objs(), 20, 50))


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
