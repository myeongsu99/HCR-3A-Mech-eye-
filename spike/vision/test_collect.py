"""집는 통 안 사진 모으기: 통 바닥 영역(화면) 계산."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import collect  # noqa: E402

K = np.array([[1000.0, 0, 320.0], [0, 1000.0, 240.0], [0, 0, 1]])
T_DOWN = np.array([[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, 500.0], [0, 0, 0, 1]])   # 500mm 위에서 수직으로 내려봄


class BinFloorRoiTests(unittest.TestCase):
    def sb(self, deg=0.0):
        return {"x": 0.0, "y": 0.0, "deg": deg, "w": 200.0, "l": 200.0, "h": 60.0}

    def test_inside_floor_minus_wall_clearance(self):
        roi = collect.bin_floor_roi((480, 640), K, T_DOWN, self.sb(), 0.0)    # 반폭 100 − 5 = 95mm → 190화소
        self.assertTrue(roi[240, 320])
        self.assertTrue(roi[240, 320 + 185])
        self.assertFalse(roi[240, 320 + 195])
        self.assertFalse(roi[0, 0])

    def test_follows_bin_angle(self):
        roi = collect.bin_floor_roi((480, 640), K, T_DOWN, self.sb(45.0), 0.0)
        self.assertTrue(roi[240, 320 + 185])              # 45° 돌린 통: x축 방향 끝은 95√2 = 134mm
        self.assertFalse(roi[240 + 140, 320 + 140])       # 대각선 140화소 = 99mm > 95mm(변까지)


def bin_depth(obj=True):
    """T_DOWN 카메라로 본 통: 바닥 z 0(안쪽 ±100), 벽 z 60(두께 3), 바깥 작업대 z −2.4, 가운데 물건 z 30."""
    v, u = np.mgrid[0:480, 0:640].astype(float)
    x, y = (u - 320.0) * 0.5, -(v - 240.0) * 0.5              # z 0에서 1화소 = 0.5mm
    z = np.full(x.shape, -2.4)
    inside = (np.abs(x) < 103) & (np.abs(y) < 103)
    z[inside] = 60.0
    z[(np.abs(x) < 100) & (np.abs(y) < 100)] = 0.0
    if obj:
        z[(np.abs(x) < 30) & (np.abs(y) < 10)] = 30.0
    return (500.0 - z).astype(np.float32)


class FloorRoiFromDepthTests(unittest.TestCase):
    def sb(self, dx=0.0):
        return {"x": dx, "y": 0.0, "deg": 0.0, "w": 200.0, "l": 200.0, "h": 60.0}

    def test_floor_only_and_objects_filled(self):
        roi = collect.floor_roi_from_depth(bin_depth(), K, T_DOWN, self.sb(), -2.4)
        self.assertTrue(roi[240, 320])                     # 물건 자리도 바닥 영역(통 안)
        self.assertTrue(roi[240, 320 + 180])               # 90mm
        self.assertFalse(roi[240, 320 + 196])              # 98mm: 벽에서 5mm 안쪽보다 바깥
        self.assertFalse(roi[240, 320 + 202])              # 벽 위

    def test_setup_offset_does_not_shift_roi(self):
        """설정의 통 위치가 1cm 어긋나도 뎁스로 찾은 바닥은 실제 통을 따른다."""
        roi = collect.floor_roi_from_depth(bin_depth(), K, T_DOWN, self.sb(dx=10.0), -2.4)
        self.assertFalse(roi[240, 320 + 196])
        self.assertTrue(roi[240, 320 - 180])


if __name__ == "__main__":
    unittest.main()
