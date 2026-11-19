"""실행: .\.venv\Scripts\python.exe -m unittest spike/point/test_find_objects.py

가짜 장면: 홈 자세 카메라가 작업대(z = -20 평면)와 그 위 상자들을 내려다본 뎁스 맵(광선 추적).
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "calib"))
import find_objects as fo  # noqa: E402
import handeye_math as hm  # noqa: E402

K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
X = hm.pose_to_T([24.1, -93.0, -102.7], [-0.43, -5.70, -0.37])
HOME = ([285.0, -150.0, 315.0], [180.0, 0.0, -110.65])
T_CAM = hm.wrist_T(hm.pose_to_T(*HOME), 4.0, 1) @ X
TABLE_Z = -20.0
H, W = 1024, 1280


def rays_base():
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    return rays @ T_CAM[:3, :3].T            # 카메라 z 성분이 1인 광선의 베이스 방향


def ground(u, v):
    """픽셀 (u, v)가 작업대에서 가리키는 베이스 점."""
    d = T_CAM[:3, :3] @ [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]
    s = (TABLE_Z - T_CAM[2, 3]) / d[2]
    return T_CAM[:3, 3] + s * d


def render(boxes, noise=0.0, holes=0.0, seed=0):
    """boxes: (cx, cy, 길이x, 폭y, 높이) 베이스 좌표 mm. 작업대 위에 축 정렬 상자."""
    d = rays_base()
    o = T_CAM[:3, 3]
    depth = (TABLE_Z - o[2]) / d[..., 2]
    for box in boxes:                         # (cx, cy, lx, ly, h[, 바닥 z]) 바닥 기본은 작업대
        cx, cy, lx, ly, h = box[:5]
        z0 = box[5] if len(box) > 5 else TABLE_Z
        lo = np.array([cx - lx / 2, cy - ly / 2, z0])
        hi = np.array([cx + lx / 2, cy + ly / 2, z0 + h])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d
            t2 = (hi - o) / d
        tnear = np.nanmax(np.minimum(t1, t2), axis=-1)
        tfar = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tnear <= tfar) & (tnear > 0)
        depth = np.where(hit & (tnear < depth), tnear, depth)
    depth = depth.astype(np.float32)
    rng = np.random.default_rng(seed)
    if noise:
        depth += rng.normal(0, noise, depth.shape).astype(np.float32)
    if holes:
        depth[rng.random(depth.shape) < holes] = np.nan
    return depth


C = ground(640, 512)            # 화면 가운데의 작업대 점
BOXES = [
    (C[0] - 50, C[1] + 40, 40, 40, 30),     # 정육면체에 가까운 상자
    (C[0] + 45, C[1] + 35, 60, 25, 50),     # 길쭉하고 높은 상자 (x 방향으로 김)
    (C[0] + 10, C[1] - 55, 30, 50, 15),     # 낮은 상자 (y 방향으로 김)
]


def match(objects, box):
    cx, cy = box[0], box[1]
    return min(objects, key=lambda o: np.hypot(o.center[0] - cx, o.center[1] - cy))


class PlaneTests(unittest.TestCase):
    def test_empty_table(self):
        res = fo.find_objects(render([]), K, T_CAM)
        self.assertEqual(res.objects, [])
        self.assertGreater(res.normal[2], 0.999)                          # 위를 향함
        self.assertAlmostEqual(res.table_z_at(C[0], C[1]), TABLE_Z, places=1)

    def test_big_box_top_is_not_the_table(self):
        """11-18 실물: 화면의 40%를 덮은 큰 상자 윗면을 작업대로 잡아 물건이 0개였다 → 가장 낮은 넓은 면이 작업대."""
        big = (430.0, -150.0, 260, 400, 60)     # 화면 먼 쪽 대부분을 덮음: 윗면 화소가 작업대의 약 10배
        can = (268.0, -150.0, 40, 60, 30)       # 화면 아래쪽 남은 작업대 띠 위
        res = fo.find_objects(render([big, can]), K, T_CAM)
        self.assertAlmostEqual(res.table_z_at(300.0, -150.0), TABLE_Z, places=1)
        self.assertTrue(any(abs(o.height - 30) < 2 for o in res.objects), [o.height for o in res.objects])
        self.assertTrue(any(abs(o.height - 60) < 2 for o in res.objects), [o.height for o in res.objects])

    def test_corrugated_table_uses_rib_tops(self):
        """11-18 실물: 작업대가 골 깊이 약 10mm인 금속판. 물건이 놓이는 솟은 면이 작업대, 골 바닥이 아니다."""
        ribs = [(x, C[1], 25, 600, 10) for x in np.arange(150.0, 620.0, 35.0)]     # 솟은 면 25mm, 골 10mm
        obj = (C[0] + 2.5, C[1], 40, 40, 30, TABLE_Z + 10)                          # 솟은 면 위 상자
        res = fo.find_objects(render(ribs + [obj]), K, T_CAM)
        self.assertAlmostEqual(res.table_z_at(C[0], C[1]), TABLE_Z + 10, places=1)
        found = [o for o in res.objects if o.ok]
        self.assertEqual(len(found), 1, [(round(o.height), o.reasons) for o in res.objects])
        self.assertAlmostEqual(found[0].height, 30, delta=1.0)

    def test_thin_wide_object_is_not_the_table(self):
        """얇고 넓은 물건(높이 8mm)이 작업대 층으로 잡히면 안 된다."""
        res = fo.find_objects(render([(C[0], C[1], 70, 140, 8)]), K, T_CAM)
        self.assertAlmostEqual(res.table_z_at(C[0], C[1]), TABLE_Z, places=1)
        self.assertEqual(len([o for o in res.objects if o.ok]), 1)

    def test_fit_plane_ignores_boxes(self):
        res = fo.find_objects(render(BOXES), K, T_CAM)
        self.assertGreater(res.normal[2], 0.999)
        self.assertAlmostEqual(res.table_z_at(C[0], C[1]), TABLE_Z, places=1)


class ObjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = fo.find_objects(render(BOXES), K, T_CAM)
        cls.found = [o for o in cls.res.objects if o.ok]

    def test_finds_three_boxes(self):
        self.assertEqual(len(self.found), 3, [o.reasons for o in self.res.objects])

    def test_center_and_top(self):
        for box in BOXES:
            o = match(self.found, box)
            np.testing.assert_allclose(o.center[:2], box[:2], atol=2.0)
            self.assertAlmostEqual(o.top, TABLE_Z + box[4], delta=1.0)     # 윗면 높이(베이스 z)
            self.assertAlmostEqual(o.height, box[4], delta=1.0)            # 작업대에서 높이

    def test_size_and_angle(self):
        o = match(self.found, BOXES[1])                                    # 60 x 25, x 방향
        self.assertAlmostEqual(o.length, 60, delta=4)
        self.assertAlmostEqual(o.width, 25, delta=4)
        self.assertLess(min(o.angle % 180, 180 - o.angle % 180), 5)        # 긴 방향 ≈ 베이스 x
        o = match(self.found, BOXES[2])                                    # 30 x 50, y 방향
        self.assertLess(abs(o.angle % 180 - 90), 5)

    def test_object_mask_in_label_image(self):
        """학습 라벨용: 물건마다 화소 마스크(scene.labels == o.label)가 그 물건 화소 수·상자와 맞는다."""
        for o in self.found:
            m = self.res.labels == o.label
            self.assertEqual(int(m.sum()), o.pixels)
            ys, xs = np.nonzero(m)
            x, y, w, h = o.bbox
            self.assertEqual((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), (x, y, x + w, y + h))
        self.assertEqual(len({o.label for o in self.res.objects}), len(self.res.objects))

    def test_pixel_inside_image(self):
        for o in self.found:
            u, v = o.pixel
            self.assertTrue(0 <= u < W and 0 <= v < H)


class RejectTests(unittest.TestCase):
    def test_too_small(self):
        res = fo.find_objects(render([(C[0], C[1], 10, 10, 10)]), K, T_CAM)
        self.assertFalse(any(o.ok for o in res.objects))

    def test_too_low_not_found(self):
        res = fo.find_objects(render([(C[0], C[1], 40, 40, 3)]), K, T_CAM)
        self.assertEqual([o for o in res.objects if o.ok], [])

    def test_touching_image_edge(self):
        e = ground(5, 512)                                                 # 화면 왼쪽 끝 작업대 점
        res = fo.find_objects(render([(e[0], e[1], 40, 40, 30)]), K, T_CAM)
        self.assertFalse(any(o.ok for o in res.objects))
        self.assertTrue(any("가장자리" in r for o in res.objects for r in o.reasons))

    def test_noise_and_holes(self):
        res = fo.find_objects(render(BOXES, noise=0.3, holes=0.05), K, T_CAM)
        found = [o for o in res.objects if o.ok]
        self.assertEqual(len(found), 3, [o.reasons for o in res.objects])
        for box in BOXES:
            np.testing.assert_allclose(match(found, box).center[:2], box[:2], atol=2.5)

    def test_no_depth(self):
        with self.assertRaises(ValueError):
            fo.find_objects(np.full((H, W), np.nan, np.float32), K, T_CAM)


if __name__ == "__main__":
    unittest.main()
