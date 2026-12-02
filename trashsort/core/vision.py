"""인식과 좌표 변환: 검출(학습 모델), 뎁스 → 베이스 좌표, 작업대 면, 카메라 자세, 잡을 자리 그림, 가리키기 자세.

- 뎁스 맵은 rgb 영상과 같은 카메라 좌표(같은 화소)여야 한다.
- 카메라 장착(mount) = (X, sign): T_base_cam = wrist_T(T_base_flange, q6, sign) · X. sign None = 플랜지에 장착.
"""
import json
import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import geometry as hm
from . import grasp_plan as gp

COLORS = {"can": (0, 200, 255), "paper_cup": (80, 255, 80), "plastic_bottle": (255, 160, 0)}
PLANE_TOL = 3.0       # 평면 맞추기 허용 거리(mm)


# ---------------- 카메라 장착 ----------------

def load_mount(path: str) -> Tuple[np.ndarray, Optional[int]]:
    """손눈 보정 결과(hand_eye.json) → (X, sign). sign None = 카메라가 플랜지에 달림(6축과 같이 돎)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return np.array(data["hand_to_camera"]["matrix"], np.float64), data.get("q6_sign")


def hand_T(T_flange: np.ndarray, q6: float, sign: Optional[int]) -> np.ndarray:
    """카메라가 붙은 손 좌표: 플랜지 장착이면 플랜지, 6축 하우징 장착이면 6축 각도만큼 되돌린 좌표."""
    return T_flange if sign is None else hm.wrist_T(T_flange, q6, sign)


def camera_T(pose_pos, pose_ori, q6: float, mount) -> np.ndarray:
    X, sign = mount
    return hand_T(hm.pose_to_T(pose_pos, pose_ori), q6, sign) @ X


# ---------------- 뎁스 → 베이스, 작업대 면 ----------------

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


# ---------------- 가리키기 ----------------


def depth_at(depth: np.ndarray, u: int, v: int, r: int = 3, min_valid: int = 5) -> Optional[float]:
    """(u, v) 둘레 (2r+1)² 창에서 유효한 뎁스의 중앙값(mm). 유효한 점이 min_valid개 미만이면 None."""
    h, w = depth.shape
    win = depth[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)]
    vals = win[np.isfinite(win) & (win > 0)]
    return float(np.median(vals)) if vals.size >= min_valid else None


def pixel_to_cam(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


# 그리퍼 끝(두 손가락 가운데)이 플랜지 축에서 벗어난 정도(플랜지 좌표 x, y mm).
# 11-17 관찰: 홈 rz −110.65°에서 보정판 코너 여러 곳 모두 플랜지를 화면 오른쪽(베이스 −Y)으로 5mm 더 보내야 맞았다
# = 끝이 축보다 베이스 +Y로 5mm → 플랜지 좌표로 바꾼 값. 원인이 그리퍼가 아니라 카메라 쪽이면 rz를 돌렸을 때 틀려진다.
# 그리퍼 끝(두 손가락 가운데)이 플랜지 축에서 벗어난 정도(플랜지 좌표 x, y mm). 데모 현장 실측: 홈 rz −110.65°에서 베이스 +Y 5mm.
TIP_OFFSET = tuple(float(v) for v in np.round((hm.euler_to_R(180.0, 0.0, -110.65).T @ [0.0, 5.0, 0.0])[:2], 2))


def pointing_pose(target: Sequence[float], hover: float, rz: float,
                  offset: Sequence[float] = (0.0, 0.0)) -> Tuple[List[float], List[float]]:
    """플랜지가 똑바로 아래를 보고, 그리퍼 끝(플랜지 좌표 offset)이 목표 바로 위에 오는 플랜지 자세."""
    ori = [180.0, 0.0, float(rz)]
    shift = hm.euler_to_R(*ori) @ [offset[0], offset[1], 0.0]
    pos = [float(target[0] - shift[0]), float(target[1] - shift[1]), float(target[2]) + hover]
    return pos, ori


def check_pointing(pos: Sequence[float], z_floor: float, min_reach: float, max_reach: float,
                   home: Sequence[float], max_travel: float) -> List[str]:
    problems = []
    r = math.hypot(pos[0], pos[1])
    if r < min_reach:
        problems.append(f"베이스에서 {r:.0f}mm < {min_reach:.0f}mm (특이점)")
    if r > max_reach:
        problems.append(f"베이스에서 {r:.0f}mm > {max_reach:.0f}mm (특이점)")
    if pos[2] < z_floor:
        problems.append(f"플랜지 높이 {pos[2]:.0f}mm < 하한 {z_floor:.0f}mm")
    travel = math.dist(pos, home)
    if travel > max_travel:
        problems.append(f"홈에서 {travel:.0f}mm > {max_travel:.0f}mm")
    return problems


# ---------------- 검출·그림 ----------------

SPECK_MM2 = 100.0        # 이보다 작은(실제 면적) 높은 덩어리는 뎁스 잡티(반짝이는 캔 뚜껑 반사 등)


def depth_specks(depth: np.ndarray, P: np.ndarray, K: np.ndarray, z_min: float,
                 min_area_mm2: float = SPECK_MM2) -> np.ndarray:
    """z_min보다 높은 점들의 연결 덩어리 중 실제 면적이 min_area_mm2보다 작은 것 → bool 화면.
    화소 하나의 면적 = (뎁스/fx)·(뎁스/fy). 큰 높은 물체(모르는 물건·손)는 남는다."""
    hi = np.isfinite(P[..., 2]) & (P[..., 2] > z_min)
    out = np.zeros(hi.shape, bool)
    if not hi.any():
        return out
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hi.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        m = lab == i
        d = float(np.nanmean(depth[m]))
        if stats[i, cv2.CC_STAT_AREA] * (d / K[0, 0]) * (d / K[1, 1]) < min_area_mm2:
            out |= m
    return out


def project(p, K, T_cam):
    pc = T_cam[:3, :3].T @ (np.asarray(p, float) - T_cam[:3, 3])
    return float(K[0, 0] * pc[0] / pc[2] + K[0, 2]), float(K[1, 1] * pc[1] / pc[2] + K[1, 2])


def finger_polygons_px(g, K, T_cam, spec):
    """두 손가락 발자국(잡는 높이)을 화면 다각형 2개 (4, 2)로. 기울여 잡기는 손가락 끝면."""
    if getattr(g, "tilt", 0.0):
        out = []
        for c, axes, half in gp.gripper_boxes(g, spec)[:2]:
            face = [c + axes.T @ (half * [du, dv, 1.0]) for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            out.append(np.array([project(p, K, T_cam) for p in face]))
        return out
    t = math.radians(g.yaw)
    c = np.array([math.cos(t), math.sin(t)])
    a = np.array([-c[1], c[0]])
    out = []
    for side in (1.0, -1.0):
        fc = g.center[:2] + c * side * (g.open_w / 2 + spec.finger_thick / 2)
        corners = [fc + c * du * spec.finger_thick / 2 + a * dv * spec.finger_width / 2
                   for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        out.append(np.array([project([x, y, g.center[2]], K, T_cam) for x, y in corners]))
    return out


def draw_grasps(img, dets, grasps, rejected, K, T_cam, spec):
    vis = img.copy()
    for d in dets:
        color = COLORS.get(d.cls, (200, 200, 200))
        over = vis.copy()
        over[d.mask] = color
        vis = cv2.addWeighted(over, 0.25, vis, 0.75, 0)
    for n, g in enumerate(grasps, 1):
        color = (0, 255, 0) if g.state == "clear" else (0, 165, 255)
        for p in finger_polygons_px(g, K, T_cam, spec):
            cv2.polylines(vis, [p.astype(np.int32)], True, color, 4)
        cu, cv_ = project(g.center, K, T_cam)
        cv2.circle(vis, (int(cu), int(cv_)), 7, color, -1)
        cv2.putText(vis, f"{n} {g.cls} {g.state}" + (f" tilt {g.tilt:+.0f}" if getattr(g, "tilt", 0.0) else ""), (int(cu) + 12, int(cv_) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    for i, _ in rejected:
        v, u = np.nonzero(dets[i].mask)
        cv2.putText(vis, "x", (int(u.mean()) - 10, int(v.mean()) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    return vis


_MODELS = {}


def detect(img, model_path, conf):
    """찍을 때마다 부르므로 모델은 한 번만 불러 둔다(첫 추론은 GPU 준비로 약 20초)."""
    if model_path not in _MODELS:
        from ultralytics import YOLO
        _MODELS[model_path] = YOLO(model_path)
    model = _MODELS[model_path]
    r = model.predict(img, conf=conf, retina_masks=True, verbose=False, device=0)[0]
    dets = []
    if r.masks is None:
        return dets
    masks = r.masks.data.cpu().numpy() > 0.5
    for m, c, k in zip(masks, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        if m.shape != img.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0])) > 0
        dets.append(gp.Detection(r.names[int(k)], float(c), m))
    return gp.drop_duplicates(dets)
