"""실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s spike/vision -t spike/vision -p "test_*.py" """
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "point")]
import dataset as ds  # noqa: E402
import find_objects as fo  # noqa: E402

W, H = 640, 480


def polygon_area(p):
    return cv2.contourArea(np.asarray(p, np.float32))


def found(label, reasons=()):
    return fo.Found(pixel=(0, 0), bbox=(0, 0, 1, 1), center=np.zeros(3), top=0.0, height=30.0, length=60.0,
                    width=30.0, angle=0.0, pixels=1, reasons=list(reasons), label=label)


class PolygonTests(unittest.TestCase):
    def test_square(self):
        m = np.zeros((H, W), bool)
        m[100:200, 300:400] = True
        polys = ds.mask_to_polygons(m)
        self.assertEqual(len(polys), 1)
        self.assertAlmostEqual(polygon_area(polys[0]), 100 * 100, delta=300)
        self.assertTrue(((polys[0] >= [299, 99]) & (polys[0] <= [400, 200])).all())

    def test_hole_is_filled(self):
        """뎁스 구멍(반짝이는 캔 윗면)으로 마스크에 구멍이 나도 바깥 테두리만 쓴다."""
        m = np.zeros((H, W), bool)
        m[100:300, 100:300] = True
        m[150:250, 150:250] = False
        polys = ds.mask_to_polygons(m)
        self.assertEqual(len(polys), 1)
        self.assertAlmostEqual(polygon_area(polys[0]), 200 * 200, delta=600)

    def test_tiny_piece_dropped(self):
        m = np.zeros((H, W), bool)
        m[100:200, 100:200] = True
        m[300:305, 300:305] = True                     # 25화소 잡티
        self.assertEqual(len(ds.mask_to_polygons(m)), 1)

    def test_yolo_line_normalized(self):
        line = ds.yolo_seg_line(1, np.array([[0, 0], [640, 0], [640, 480]]), W, H)
        self.assertEqual(line, "1 0.000000 0.000000 1.000000 0.000000 1.000000 1.000000")


class SceneLabelTests(unittest.TestCase):
    def test_lines_from_scene_keep_edge_drop_small(self):
        labels = np.zeros((H, W), np.int32)
        labels[50:150, 50:150] = 1                     # 보통 물건
        labels[200:300, 0:80] = 2                      # 화면 가장자리: 일부만 보여도 학습 라벨로는 씀
        labels[400:404, 400:404] = 3                   # 작음: 잡티
        scene = fo.Scene(np.array([0, 0, 1.0]), 0.0,
                         [found(1), found(2, ["화면 가장자리에 걸림(일부만 보임)"]), found(3, ["작음(3mm < 15mm)"])],
                         np.zeros((H, W), np.float32), labels)
        lines = ds.lines_from_scene(scene, ds.CLASSES.index("can"))
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(l.startswith("1 ") for l in lines))


    def test_sliver_dropped(self):
        """11-19 캔 사진: 어두운 캔 옆에 뎁스 조각(600–1700화소)이 따로 잡혀 '캔'으로 라벨됐다."""
        labels = np.zeros((H, W), np.int32)
        labels[50:150, 50:150] = 1                     # 캔(10000화소)
        labels[200:260, 300:320] = 2                   # 조각(1200화소)
        scene = fo.Scene(np.array([0, 0, 1.0]), 0.0, [found(1), found(2)], np.zeros((H, W), np.float32), labels)
        self.assertEqual(len(ds.lines_from_scene(scene, 1)), 1)

    def test_hull_fills_notch(self):
        """반짝이는 캔 가장자리의 뎁스 빈 곳이 테두리에 홈을 낸다 → 볼록 껍질로 메움(캔·컵은 위에서 보면 볼록)."""
        labels = np.zeros((H, W), np.int32)
        labels[100:200, 100:300] = 1
        labels[100:140, 180:220] = 0                   # 가장자리 홈 40x40
        scene = fo.Scene(np.array([0, 0, 1.0]), 0.0, [found(1)], np.zeros((H, W), np.float32), labels)
        area = lambda line: polygon_area(np.array(line.split()[1:], float).reshape(-1, 2) * [W, H])
        self.assertLess(area(ds.lines_from_scene(scene, 1)[0]), 200 * 100 - 1000)
        self.assertGreater(area(ds.lines_from_scene(scene, 1, hull=True)[0]), 200 * 100 - 300)

    def test_fragments_of_one_can_merged(self):
        """11-19 #50: 반사로 캔 하나가 두 덩어리로 갈려 겹치는 라벨 2개가 됐다 → 볼록 껍질이 겹치면 한 물건으로 합침."""
        labels = np.zeros((H, W), np.int32)
        labels[100:300, 100:400] = 1
        labels[100:200, 200:300] = 0                   # 큰 홈
        labels[105:195, 205:295] = 2                   # 홈 안의 조각(8100화소, 따로 잡힘)
        scene = fo.Scene(np.array([0, 0, 1.0]), 0.0, [found(1), found(2)], np.zeros((H, W), np.float32), labels)
        lines = ds.lines_from_scene(scene, 1, hull=True)
        self.assertEqual(len(lines), 1)
        p = np.array(lines[0].split()[1:], float).reshape(-1, 2) * [W, H]
        self.assertGreater(polygon_area(p), 300 * 200 - 600)

    def test_rim_strip_next_to_cup_merged(self):
        """11-19 종이컵 #14: 입구 테두리가 몸통과 몇 화소 떨어져 따로 잡혀 '컵'으로 라벨됐다 → 아주 가까우면 합침.
        따로 놓은 물건은 2cm 넘게(약 70화소) 떨어져 있다."""
        labels = np.zeros((H, W), np.int32)
        labels[100:250, 100:250] = 1                   # 컵 몸통
        labels[100:250, 254:290] = 2                   # 4화소 띄운 입구 띠 36x150 = 5400화소(넓이 기준에는 안 걸림)
        scene = fo.Scene(np.array([0, 0, 1.0]), 0.0, [found(1), found(2)], np.zeros((H, W), np.float32), labels)
        self.assertEqual(len(ds.lines_from_scene(scene, 2, hull=True)), 1)

    def test_separate_cans_not_merged(self):
        labels = np.zeros((H, W), np.int32)
        labels[100:200, 100:300] = 1
        labels[230:330, 100:300] = 2                   # 30화소 떨어진 다른 캔
        scene = fo.Scene(np.array([0, 0, 1.0]), 0.0, [found(1), found(2)], np.zeros((H, W), np.float32), labels)
        self.assertEqual(len(ds.lines_from_scene(scene, 1, hull=True)), 2)


class SplitTests(unittest.TestCase):
    NAMES = [f"can_{i:03d}" for i in range(50)] + [f"paper_cup_{i:03d}" for i in range(27)]

    def test_each_class_in_val_and_no_overlap(self):
        train, val = ds.split_names(self.NAMES)
        self.assertEqual(set(train) | set(val), set(self.NAMES))
        self.assertFalse(set(train) & set(val))
        for c in ("can", "paper_cup"):
            n_val = sum(v.startswith(c + "_") for v in val)
            n_all = sum(v.startswith(c + "_") for v in self.NAMES)
            self.assertGreaterEqual(n_val, 1)
            self.assertAlmostEqual(n_val / n_all, 0.2, delta=0.05)

    def test_adding_shots_keeps_old_split(self):
        """사진을 더 찍어도 이미 검증에 쓴 사진이 학습으로 넘어가면 안 된다(검증 점수가 부풀려짐)."""
        _, val = ds.split_names(self.NAMES)
        _, val2 = ds.split_names(self.NAMES + [f"can_{i:03d}" for i in range(50, 70)])
        self.assertTrue(set(val) <= set(val2))


    def test_mixed_scenes_split_too(self):
        """여러 종류가 섞인(겹친) 장면 mixed_*도 학습·검증에 들어간다."""
        names = self.NAMES + [f"mixed_{i:03d}" for i in range(10)]
        train, val = ds.split_names(names)
        self.assertEqual(set(train) | set(val), set(names))
        self.assertEqual(sum(v.startswith("mixed_") for v in val), 2)


class FileTests(unittest.TestCase):
    def test_depth_saved_and_deleted(self):
        """다음에 라벨 방법을 고쳐 다시 만들 수 있게 뎁스도 같이 저장(0.1mm 단위 정수, 압축)."""
        with tempfile.TemporaryDirectory() as root:
            depth = np.full((H, W), 512.34, np.float32)
            depth[0, 0] = np.nan
            ds.write_sample(root, "can_002", np.zeros((H, W, 3), np.uint8), [], depth=depth)
            back = ds.load_depth(root, "can_002")
            self.assertTrue(np.isnan(back[0, 0]))
            self.assertAlmostEqual(float(back[1, 1]), 512.3, places=3)
            ds.delete_sample(root, "can_002")
            self.assertFalse(os.path.exists(os.path.join(root, "depth", "can_002.npz")))

    def test_write_then_delete(self):
        with tempfile.TemporaryDirectory() as root:
            img = np.zeros((H, W, 3), np.uint8)
            ip, lp = ds.write_sample(root, "can_001", img, ["1 0.1 0.1 0.2 0.1 0.2 0.2"])
            self.assertTrue(os.path.exists(ip))
            with open(lp, encoding="utf-8") as f:
                self.assertEqual(f.read().strip(), "1 0.1 0.1 0.2 0.1 0.2 0.2")
            ds.delete_sample(root, "can_001")
            self.assertFalse(os.path.exists(ip) or os.path.exists(lp))

    def test_data_yaml_lists_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = ds.write_data_yaml(os.path.join(tmp, "new_data"))     # 처음 쓰는 폴더도 만들어야 함
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for i, name in enumerate(ds.CLASSES):
                self.assertIn(f"{i}: {name}", text)


if __name__ == "__main__":
    unittest.main()
