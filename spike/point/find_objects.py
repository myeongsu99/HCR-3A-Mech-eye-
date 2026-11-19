"""이름 없이 물건 찾기: 뎁스 맵에서 작업대 평면을 맞추고, 그 위로 튀어나온 덩어리를 물건으로 본다.

1. 뎁스 → 카메라 3D → 베이스 좌표 (T_base_cam = 찍을 때의 손 자세 · X)
2. 거의 수평인 넓은 면들 중 가장 낮은 면 = 작업대 (RANSAC 뒤 최소제곱으로 다듬음)
3. 평면보다 min_height mm 넘게 높은 화소를 이웃끼리 묶음 (구멍 메우기 → 잡티 지우기)
4. 덩어리마다 윗면(가장 높은 곳에서 얼마 안 되는 점들)의 중심, 높이, 크기, 긴 방향 각도
5. 빼는 것: 화면 가장자리에 걸린 것(일부만 보여 중심을 모름), min_size mm보다 작은 것

로봇·카메라 없이 시험할 수 있다(test_find_objects.py).
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

MIN_HEIGHT = 5.0      # 작업대에서 이만큼 넘게 높아야 물건(mm). 뎁스 잡음(약 0.3mm)과 평면 기울기 여유
MIN_SIZE = 15.0       # 윗면 긴 쪽이 이보다 작으면 뺌(mm)
EDGE_MARGIN = 5       # 화면 가장자리에서 이 화소 안에 닿으면 일부만 보이는 것으로 봄
PLANE_TOL = 3.0       # 평면 맞추기 허용 거리(mm)
MIN_PIXELS = 50       # 이보다 작은 덩어리는 잡티로 보고 목록에도 넣지 않음


@dataclass(eq=False)   # 물건 하나하나는 값이 아니라 대상: 같은 물건인지는 객체로 비교
class Found:
    pixel: Tuple[int, int]          # 윗면 중심을 화면에 투영한 점
    bbox: Tuple[int, int, int, int]  # 화면 x, y, w, h
    center: np.ndarray              # 윗면 중심 베이스 좌표 (x, y, z = 윗면 높이)
    top: float                      # 윗면 베이스 z
    height: float                   # 작업대에서 윗면까지
    length: float                   # 윗면 긴 쪽(mm)
    width: float                    # 윗면 짧은 쪽(mm)
    angle: float                    # 긴 방향이 베이스 x축과 이루는 각(0–180°)
    pixels: int
    reasons: List[str] = field(default_factory=list)
    label: int = 0                  # Scene.labels에서 이 물건 화소의 번호(학습 라벨용 마스크)

    @property
    def ok(self) -> bool:
        return not self.reasons


@dataclass
class Scene:
    normal: np.ndarray              # 작업대 평면 법선(위쪽, 베이스 좌표)
    offset: float                   # normal·p + offset = 0
    objects: List[Found]
    heights: np.ndarray             # 화소마다 작업대에서 높이(mm, 뎁스 없으면 nan)
    labels: Optional[np.ndarray] = None   # 화소마다 덩어리 번호(0 = 작업대). 물건 마스크 = labels == Found.label

    def table_z_at(self, x: float, y: float) -> float:
        n = self.normal
        return float(-(self.offset + n[0] * x + n[1] * y) / n[2])


def depth_to_base(depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    """(H, W, 3) 베이스 좌표. 뎁스가 없는 화소는 nan."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
    return cam @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]


def fit_plane(points: np.ndarray, tol: float = PLANE_TOL, iters: int = 300, min_up: float = 0.8,
              seed: int = 0) -> Tuple[np.ndarray, float]:
    """points (N, 3)에서 가장 많은 점이 붙는 거의 수평(법선 z ≥ min_up)인 평면. 법선은 위(+z)를 향한다."""
    rng = np.random.default_rng(seed)
    best, best_count = None, -1
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        if n[2] < min_up:
            continue
        count = int(np.count_nonzero(np.abs(points @ n - n @ a) < tol))
        if count > best_count:
            best, best_count = (n, -n @ a), count
    if best is None:
        raise ValueError("수평에 가까운 작업대 평면을 찾지 못했습니다")
    n, d = best
    inl = points[np.abs(points @ n + d) < tol]
    centroid = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
    n = vt[2] if vt[2][2] > 0 else -vt[2]
    return n, float(-n @ centroid)


LAYER_GAP = 15.0      # 작업대 면이 이 안에서 층을 이루면(골판 등) 같은 작업대로 본다(mm)
LAYER_SHARE = 0.5     # 위층이 가장 낮은 면의 이 비율 이상 넓어야 작업대 층(얇고 넓은 물건과 구별)


def fit_table(points: np.ndarray, tol: float = PLANE_TOL, min_frac: float = 0.03,
              max_planes: int = 5) -> Tuple[np.ndarray, float]:
    """작업대 평면. 수평에 가까운 넓은 면(점의 min_frac 이상)을 여러 개 찾은 뒤:
    1. 가장 낮은 면을 찾고 (가장 넓은 면만 고르면 화면을 크게 덮은 상자 윗면을 잡는다, 11-18 PLC 상자)
    2. 그 위 LAYER_GAP 안의 넓은 면(가장 낮은 면의 LAYER_SHARE 이상) 중 가장 높은 면을 고른다
       (골이 진 금속판은 골 바닥이 아니라 물건이 놓이는 솟은 면, 11-18 골 깊이 약 10mm)."""
    planes, rest = [], points
    for k in range(max_planes):
        if len(rest) < max(100, min_frac * len(points)):
            break
        try:
            n, d = fit_plane(rest, tol, seed=k)
        except ValueError:
            break
        inl = np.abs(rest @ n + d) < tol
        if np.count_nonzero(inl) < min_frac * len(points):
            break
        planes.append((n, d, int(np.count_nonzero(inl))))
        rest = rest[~inl]
    if not planes:
        raise ValueError("수평에 가까운 작업대 평면을 찾지 못했습니다")
    cx, cy = points[:, 0].mean(), points[:, 1].mean()

    def z_of(p):
        return -(p[1] + p[0][0] * cx + p[0][1] * cy) / p[0][2]

    low = min(planes, key=z_of)
    layers = [p for p in planes if z_of(p) <= z_of(low) + LAYER_GAP and p[2] >= LAYER_SHARE * low[2]]
    n, d, _ = max(layers, key=z_of)
    return n, d


def find_objects(depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, min_height: float = MIN_HEIGHT,
                 min_size: float = MIN_SIZE, edge_margin: int = EDGE_MARGIN) -> Scene:
    P = depth_to_base(depth, K, T_base_cam)
    valid = np.isfinite(P[..., 2])
    if np.count_nonzero(valid) < 1000:
        raise ValueError("뎁스가 거의 없습니다(렌즈 캡, 노출, 거리 확인)")
    sample = P[valid][::7]                       # 평면 맞추기는 일부 점으로 충분
    n, d = fit_table(sample)
    heights = P @ n + d                          # nan은 nan으로 남음

    mask = np.nan_to_num(heights, nan=0.0) > min_height
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)   # 뎁스 구멍 메우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)                     # 잡티 지우기
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    h_img, w_img = depth.shape
    R_inv, t = T_base_cam[:3, :3].T, T_base_cam[:3, 3]
    objects = []
    for i in range(1, count):
        x, y, w, h, area = (int(s) for s in stats[i])
        if area < MIN_PIXELS:
            continue
        sel = (labels == i) & valid
        hs = heights[sel]
        if hs.size < 30:
            continue
        pts = P[sel]
        top_h = float(np.percentile(hs, 95))
        band = max(3.0, 0.1 * top_h)
        top_pts = pts[hs >= top_h - band]
        cx, cy = top_pts[:, :2].mean(axis=0)
        z_top = -(d + n[0] * cx + n[1] * cy) / n[2] + top_h / n[2]
        center = np.array([cx, cy, z_top])

        xy = top_pts[:, :2] - [cx, cy]
        _, _, vt = np.linalg.svd(xy, full_matrices=False)
        major = vt[0]
        proj_l, proj_w = xy @ major, xy @ vt[1]
        length = float(np.percentile(proj_l, 99.5) - np.percentile(proj_l, 0.5))
        width = float(np.percentile(proj_w, 99.5) - np.percentile(proj_w, 0.5))
        angle = math.degrees(math.atan2(major[1], major[0])) % 180.0

        pc = R_inv @ (center - t)
        pixel = (int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2])), int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2])))

        reasons = []
        if x <= edge_margin or y <= edge_margin or x + w >= w_img - edge_margin or y + h >= h_img - edge_margin:
            reasons.append("화면 가장자리에 걸림(일부만 보임)")
        if length < min_size:
            reasons.append(f"작음({length:.0f}mm < {min_size:.0f}mm)")
        objects.append(Found(pixel, (x, y, w, h), center, float(z_top), top_h, length, width, angle,
                             int(area), reasons, i))
    objects.sort(key=lambda o: -o.pixels)
    return Scene(n, d, objects, heights.astype(np.float32), labels.astype(np.int32))
