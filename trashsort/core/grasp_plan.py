"""잡을 자리 계산(1단계: 한 층으로 눕힌 물건). 카메라·로봇 없이 시험 가능.

평행 2손가락 그리퍼 가정.
1. 바닥 모양: 마스크 화소 광선 ∩ (작업대 + 종류별 반지름) 평면 → 위에서 본 모양(베이스 mm). 뎁스 없어도 됨
2. 후보(A, 계산): 긴 방향에 직각으로 닫기 + 각도 ±15·30°, 긴 방향 위치 ±10·20mm
3. 걸림 확인: 두 손가락 발자국(두께 × 너비)에 손가락 끝보다 높은 점이 있으면 걸림.
   걸린 점이 모두 다른 검출 물건이고 그 물건 바깥쪽이 비어 있으면 "wedge"(밀어 넣기, 굴러 비킴), 아니면 거절
4. 점수: clear > wedge, 그다음 주변 여유, 중심 가까움, 직각에 가까움, 신뢰도
"""
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class GripperSpec:
    max_open: float = 100.0      # 최대 벌림(mm). 실측 캔 지름 65 + 양쪽 여유 → 80은 빠듯해서 100으로 가정(11-20)
    finger_thick: float = 6.0    # 손가락 끝 두께(닫히는 방향)
    finger_width: float = 15.0   # 손가락 너비(물건 긴 방향)
    finger_len: float = 45.0     # 손가락 길이
    margin: float = 5.0          # 물건 양쪽 여유(벌릴 때)
    body_width: float = 50.0     # 몸통(MS3008 + 기구) 너비(물건 긴 방향). 닫는 방향 반폭은 벌림/2 + 손가락 두께
    body_len: float = 85.0       # 손바닥 → 플랜지(= 도구 길이 130 − 손가락 45)


@dataclass
class Shape:
    radius: float                # 눕힌 단면 반지름(mm) → 잡는 높이 = 받침(작업대 또는 아래 물건) + 반지름
    grasp_frac: float            # 긴 방향 잡는 곳(좁은 끝에서의 비율)
    narrow_end_bottom: bool = False   # 종이컵: 좁은 쪽이 바닥, 그쪽에서 grasp_frac
    taper: float = 0.0           # 긴 방향 1mm당 폭 변화(좁은 끝 → 넓은 끝). 가려짐 판정에 씀
    min_width: float = 0.0       # 잡는 곳 실제 폭의 하한(mm). 몸 전체가 가려져 제 폭을 모를 때 기준
    length: float = 0.0          # 보통 길이(mm). 한쪽 끝이 사진 밖이면 보이는 끝 + 길이/2 = 가운데. 0이면 사진 끝에 걸리면 안 잡음
    lying_h: float = 0.0         # 누웠을 때 가장 높은 곳까지 높이(mm, 가장 굵은 지름). 쌓인 물건 받침 높이 = 윗면 − 이것


SHAPES: Dict[str, Shape] = {
    "can": Shape(32.5, 0.5, min_width=53.0, length=120.0, lying_h=65.0),       # 실측(11-20): 지름 65, 길이 120mm. 11-24: 240·250mL 가는 캔은 지름 53 × 길이 약 140
    "paper_cup": Shape(29.5, 0.35, True, (73 - 50) / 76, min_width=52.0, lying_h=73.0),          # 실측: 윗지름 73, 아랫지름 50, 높이 76 → 잡는 곳 지름 약 58. 입구는 약해서 바닥 쪽
    "plastic_bottle": Shape(31.5, 0.4, min_width=58.0, length=200.0, lying_h=66.0),   # 500mL 원형: 지름 60~66(가운데 63), 높이 약 195. 좁은 끝 = 마개 → 0.4는 몸통
}
ANGLES = (0.0, -15.0, 15.0, -30.0, 30.0)
OFFSETS = (0.0, -10.0, 10.0, -20.0, 20.0)
CUT_MIN_VIS = 0.6        # 사진 끝에 걸린 물건: 보통 길이의 이만큼은 보여야 잡음
CUT_END = 0.3            # 사진 끝에 닿은 화소가 모두 긴 축 한쪽 끝 이 비율 안에 있어야(끝 하나만 잘림)
CUT_CLEAR = 30.0         # 잡는 곳은 잘린 끝(안 보이는 곳)에서 이만큼 떨어져야(손가락 반폭 + 못 본 곳 여유)
WALL_THICK = 20.0        # 집는 통 벽: 안쪽 바닥 끝(설정에서 찍은 모서리)에서 바깥으로 이 두께까지 장애물(벽 기울기 + 두께)
WALL_STEP = (4.0, 5.0, 6.0)   # 벽 점 간격: 벽 따라, 두께 방향(손가락 두께 6보다 작게), 높이
R_RANGE = {"can": (26.5, 33.5), "plastic_bottle": (29.0, 33.5)}   # 사진에서 잰 반지름 범위(mm)
STACK_MIN = 10.0         # 받침이 작업대보다 이만큼 넘게 높아야 쌓인 것으로 침(뎁스 잡음)
TOP_PCT = 90             # 물건 윗면 = 마스크 점 높이의 이 백분위(튀는 점에 강하게)
MIN_TOP_PX = 50          # 뎁스 있는 마스크 화소가 이보다 적으면(투명 병 등) 작업대에 누운 것으로 침
MIN_MASK = 2000          # 이보다 작은 마스크(화소)는 건너뜀
EDGE = 5                 # 화면 가장자리에 닿으면 일부만 보여 중심을 모름
TIP_BELOW = 5.0          # 손가락 끝 = 잡는 높이 − 5mm (작업대 + 3mm 아래로는 안 감)
OBST_TOL = 2.0           # 손가락 끝보다 이만큼 넘게 높은 점이 걸림(뎁스 잡음)
LOCAL_R = 150.0          # 걸림 확인할 점: 물건 중심에서 이 반경 안(mm). 손가락·밀어 낼 자리는 이 안에 있음
PUSH_ROOM_Z = 5.0        # 밀어 낼 물건 바깥쪽: 작업대보다 이만큼 높은 점이 있으면 막힘
# 기울여 잡기(11-23): 벽 옆 물건. 물건 긴 축 둘레로 기울여 벽 쪽 손가락이 위에서 비스듬히 들어간다.
# 캔(벌림 75) 계산: 벽 쪽 틈이 0°는 11mm, 20°는 8, 30°는 5, 35°는 3, 40°는 0 필요. 45°는 아래 손가락이 바닥에 닿음
TILTS = (20.0, -20.0, 30.0, -30.0, 35.0, -35.0, 40.0, -40.0)
TILT_TIP_AHEAD = 0.0     # 기울이면 손가락 끝은 잡는 선에서 멈춤(5mm 더 가면 35°부터 바닥에 닿음)
FLOOR_GAP = 3.0          # 손가락·몸통 어느 곳도 작업대(바닥) + 3mm 아래로 안 감
TILT_SCORE = 80.0        # 점수 −|기울기|/80: 수직 clear > 기울임(40°: −0.5) > 밀어 넣기


@dataclass
class Detection:
    cls: str
    conf: float
    mask: np.ndarray             # bool (H, W)


@dataclass
class Grasp:
    det: int
    cls: str
    center: np.ndarray           # 잡을 점(두 손가락 가운데) 베이스 xyz
    yaw: float                   # 손가락이 닫히는 방향, 베이스 XY 각도(도), [0, 180)
    open_w: float                # 벌릴 폭
    axis_off: float = 0.0        # 기본 위치에서 긴 방향으로 옮긴 거리
    ang_off: float = 0.0         # 직각에서 돌린 각도
    state: str = ""              # "clear" | "wedge"
    clearance: float = 0.0       # 손가락 바깥쪽으로 더 비어 있는 거리(mm, 최대 10)
    score: float = 0.0
    conf: float = 0.0
    source: str = "A"
    reason: str = ""
    tilt: float = 0.0            # 물건 긴 축 둘레 기울기(도). +면 +닫는 방향(yaw) 손가락이 위, 몸통은 반대쪽으로 기움
    alts: List["Grasp"] = field(default_factory=list)   # 잡기에 실패하면 다시 시도할 차선(점수 순, 서로 다름)


MAX_ALTS = 6            # 차선 후보 수
ALT_ANGLE = 15.0        # 차선끼리 닫는 방향이 이만큼 다르거나
ALT_OFFSET = 10.0       # 긴 방향 위치가 이만큼 다르거나, 기울기가 다르면 다른 후보


def distinct(a: Grasp, b: Grasp) -> bool:
    """다시 시도할 만큼 다른 잡기인가: 닫는 방향(180° 주기) 15° 이상, 기울기 다름, 긴 방향 위치 10mm 이상."""
    d = abs(a.yaw - b.yaw) % 180.0
    return min(d, 180.0 - d) >= ALT_ANGLE - 1e-6 or a.tilt != b.tilt or abs(a.axis_off - b.axis_off) >= ALT_OFFSET - 1e-6


def wall_points(source_bin, table_z: float) -> np.ndarray:
    """집는 통 네 벽을 채운 점 (N, 3). 벽 바깥쪽은 카메라에서 벽에 가려 뎁스가 없어서, 없는 점을 빈 곳으로 보지 않게 넣는다.
    source_bin = 현장 설정 workspace.source_bin(안쪽 바닥 중심·각도·가로 w·세로 l·높이 h)."""
    sb = source_bin
    a = math.radians(float(sb["deg"]))
    ex, ey = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    hw, hl, h = float(sb["w"]) / 2, float(sb["l"]) / 2, float(sb["h"])
    s_al, s_th, s_z = WALL_STEP
    zs = np.arange(table_z + 3.0, table_z + h + 1e-6, s_z)
    out = []
    for n, t, half_n, half_t in ((ex, ey, hw, hl), (-ex, ey, hw, hl), (ey, ex, hl, hw), (-ey, ex, hl, hw)):
        al = np.arange(-half_t - WALL_THICK, half_t + WALL_THICK + 1e-6, s_al)
        th = np.arange(0.0, WALL_THICK + 1e-6, s_th) + half_n
        A, D, Z = np.meshgrid(al, th, zs, indexing="ij")
        P = np.stack([sb["x"] + n[0] * D + t[0] * A, sb["y"] + n[1] * D + t[1] * A, Z], -1)
        out.append(P.reshape(-1, 3))
    return np.concatenate(out)


def measured_radius(xy: np.ndarray, cls: str) -> float:
    """눕힌 원통 반지름 = 발자국(xy)의 긴 축에 직각인 폭/2, R_RANGE 안으로(가는 캔 53 ~ 보통 캔·병 67).
    R_RANGE에 없는 종류(종이컵: 모양이 고정)는 SHAPES 반지름."""
    if cls not in R_RANGE or len(xy) < 3:
        return SHAPES[cls].radius if cls in SHAPES else 30.0
    _, b = _axes(xy)
    t = xy @ b
    lo, hi = np.percentile(t, [2, 98])                 # 튀는 화소에 강하게, 고른 분포면 범위의 96%
    lo_r, hi_r = R_RANGE[cls]
    return float(min(max((hi - lo) / 0.96 / 2.0, lo_r), hi_r))


def rest_z(zs: np.ndarray, table_z: float, cls: str, radius: Optional[float] = None) -> float:
    """물건이 놓인 받침 높이: 작업대, 또는 다른 물건 위에 쌓였으면 (뎁스로 본 윗면 − 누운 높이). zs = 마스크 점 베이스 z.
    radius(잰 반지름)가 있으면 누운 높이 = 지름(캔·병), 없으면 종류의 lying_h."""
    zs = zs[np.isfinite(zs)]
    if len(zs) < MIN_TOP_PX or cls not in SHAPES:
        return table_z
    lying = 2.0 * radius if radius is not None and cls in R_RANGE else SHAPES[cls].lying_h
    base = float(np.percentile(zs, TOP_PCT)) - lying
    return base if base > table_z + STACK_MIN else table_z


def object_rest(mask: np.ndarray, P: np.ndarray, K: np.ndarray, T_cam: np.ndarray, table, cls: str):
    """마스크 하나 → (발자국 xy (N, 2), 받침 높이, 잰 반지름). 발자국은 물건 가운데 높이(받침 + 반지름)에 투영.
    잡기 계획·가상 물건·물건 자리가 같은 값을 쓴다."""
    tz0 = table_z_at(table, *footprint_xy(mask, K, T_cam, 0.0).mean(axis=0))
    r0 = SHAPES[cls].radius if cls in SHAPES else 30.0
    foot = footprint_xy(mask, K, T_cam, tz0 + r0)
    r = measured_radius(foot, cls)
    tz = rest_z(P[mask][:, 2], tz0, cls, radius=r)
    if tz != tz0 or r != r0:
        foot = footprint_xy(mask, K, T_cam, tz + r)
    return foot, tz, r


def table_z_at(table, x, y) -> float:
    n, d = table
    return float(-(d + n[0] * x + n[1] * y) / n[2])


def footprint_xy(mask: np.ndarray, K: np.ndarray, T_cam: np.ndarray, z: float) -> np.ndarray:
    """마스크 화소 광선이 높이 z 평면과 만나는 점들 (N, 2)."""
    v, u = np.nonzero(mask)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ T_cam[:3, :3].T
    o = T_cam[:3, 3]
    s = (z - o[2]) / rays[:, 2]
    return (o[None, :2] + s[:, None] * rays[:, :2])


def _axes(xy: np.ndarray):
    c = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - c, full_matrices=False)
    a = vt[0] if vt[0][0] >= 0 else -vt[0]
    return a, np.array([-a[1], a[0]])


def _extent(vals: np.ndarray):
    return float(np.percentile(vals, 1)), float(np.percentile(vals, 99))


def width_at(xy: np.ndarray, center: np.ndarray, closing: np.ndarray, along: np.ndarray, band: float) -> float:
    """center를 지나는 닫는 선 근처(긴 방향 ±band/2) 점들의 닫는 방향 폭."""
    rel = xy - center
    sel = np.abs(rel @ along) <= band / 2
    if np.count_nonzero(sel) < 10:
        return float("nan")
    lo, hi = _extent(rel[sel] @ closing)
    return hi - lo


OCCLUDE_TOL = 3.0    # 손가락 여유 5 − 2. 제 폭보다 이만큼 넘게 좁게 보이면 가려진 쪽 손가락이 물건 가장자리 2mm 안(11-24)
OCCLUDE_LEVEL = 50   # 제 폭 = 몸 길이 방향 폭의 중앙값. 85%로 했더니 마스크가 끝에서 번진 캔(11-24 펩시 63)을 가려짐으로 봄.
                     # 절반 넘게 가려지면 중앙값도 좁아지므로 종류별 min_width로 받친다
PROFILE_STEP = 5.0


def hidden_slices(s: np.ndarray, w: np.ndarray, slope: float = 0.0, tol: float = OCCLUDE_TOL):
    """긴 방향 위치 s의 폭 w → (가려진 자리 bool, 제 폭 함수). 누운 원통의 폭은 일정(캔)하거나
    모양대로 고르게 변한다(컵 slope). 기울기를 뺀 폭의 중앙값을 제 폭으로 보고, 그보다 tol 넘게
    좁은 자리를 가려짐으로 본다(절반 미만이 가려지거나 번져도 안 끌려감)."""
    s, w = np.asarray(s, float), np.asarray(w, float)
    ok = np.isfinite(w)
    if ok.sum() < 3:
        return np.zeros(len(w), bool), None
    level = float(np.percentile(w[ok] - slope * s[ok], OCCLUDE_LEVEL))
    expect = lambda v: level + slope * v  # noqa: E731
    return np.where(ok, w < expect(s) - tol, False), expect


def width_trend(xy: np.ndarray, a: np.ndarray, b: np.ndarray, a0: float, a1: float, mid_b: float,
                slope: float = 0.0):
    """긴 방향 PROFILE_STEP마다 폭(양 끝 10mm 뺌, 둥근 모서리) → 제 폭 함수(위치 → mm) 또는 None."""
    s = np.arange(a0 + 10.0, a1 - 10.0 + 1e-6, PROFILE_STEP)
    w = np.array([width_at(xy, a * v + b * mid_b, b, a, PROFILE_STEP) for v in s])
    return hidden_slices(s, w, slope)[1]


def analytic_candidates(det: int, cls: str, xy: np.ndarray, table_z: float, spec: GripperSpec,
                        conf: float = 1.0, cut: int = 0, radius: Optional[float] = None) -> List[Grasp]:
    """cut: 사진 끝에 잘린 긴 축 끝(+1 = a1 쪽, −1 = a0 쪽, 0 = 다 보임). radius: 잰 반지름(없으면 종류 기본)."""
    shape = SHAPES[cls]
    a, b = _axes(xy)
    pa, pb = xy @ a, xy @ b
    (a0, a1), (b0, b1) = _extent(pa), _extent(pb)
    length = a1 - a0
    slope = 0.0
    if shape.narrow_end_bottom:            # 좁은 끝 = 바닥: 양 끝 15% 지점 폭 비교
        mid_b = (b0 + b1) / 2
        w_lo = width_at(xy, a * (a0 + 0.15 * length) + b * mid_b, b, a, 10.0)
        w_hi = width_at(xy, a * (a0 + 0.85 * length) + b * mid_b, b, a, 10.0)
        s = a0 + shape.grasp_frac * length if w_lo <= w_hi else a1 - shape.grasp_frac * length
        slope = shape.taper if w_lo <= w_hi else -shape.taper
    elif cut:                              # 보이는 끝 + 보통 길이/2 = 실제 가운데, 잘린 끝에서 CUT_CLEAR 안쪽
        s = a0 + shape.length / 2 if cut > 0 else a1 - shape.length / 2
        s = min(s, a1 - CUT_CLEAR) if cut > 0 else max(s, a0 + CUT_CLEAR)
    else:
        s = a0 + shape.grasp_frac * length
    trend = width_trend(xy, a, b, a0, a1, (b0 + b1) / 2, slope)
    z = table_z + (radius if radius is not None else shape.radius)
    out = []
    for off in OFFSETS:
        p_axis = s + off
        if not (a0 + spec.finger_width / 2 <= p_axis <= a1 - spec.finger_width / 2):
            continue
        if (cut > 0 and p_axis > a1 - CUT_CLEAR) or (cut < 0 and p_axis < a0 + CUT_CLEAR):
            continue
        cross = (b0 + b1) / 2
        for ang in ANGLES:
            t = math.radians(ang)
            closing = b * math.cos(t) + a * math.sin(t)
            along = np.array([closing[1], -closing[0]])
            ctr = a * p_axis + b * cross
            w = width_at(xy, ctr, closing, along, spec.finger_width)
            if not np.isfinite(w):
                continue
            # 비스듬히 닫으면 원통 폭이 1/cos만큼 넓게 보인다 → 직각 폭으로 바꿔 추세와 비교
            expect = max(trend(p_axis) if trend else 0.0, shape.min_width)
            hidden = w * math.cos(t) < expect - OCCLUDE_TOL
            rel = xy - ctr                 # 닫는 선 위 물건 가운데로 중심을 맞춤
            sel = np.abs(rel @ along) <= spec.finger_width / 2
            lo, hi = _extent(rel[sel] @ closing)
            ctr = ctr + closing * (lo + hi) / 2
            yaw = math.degrees(math.atan2(closing[1], closing[0])) % 180.0
            g = Grasp(det, cls, np.array([ctr[0], ctr[1], z]), yaw, w + 2 * spec.margin,
                      axis_off=off, ang_off=ang, conf=conf)
            if hidden:                   # 보이는 폭이 실제보다 좁다 → 손가락이 물건 위에 부딪힘
                out.append(replace(g, reason=f"가려짐(보이는 폭 {w * math.cos(t):.0f} < 제 폭 {expect:.0f}mm)"))
                continue
            out.append(g)
            if ang == 0.0:               # 누운 원통 단면은 원 → 축 둘레로 기울여도 폭은 같다
                out += [replace(g, center=g.center.copy(), tilt=t) for t in TILTS]
    return out


def tool_axes(yaw: float, tilt: float):
    """→ (c3 닫는 방향, a3 손가락이 가리키는 방향, along 물건 긴 방향). 기울기 0이면 a3 = 아래."""
    y, t = math.radians(yaw), math.radians(tilt)
    ch = np.array([math.cos(y), math.sin(y), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    c3 = math.cos(t) * ch + math.sin(t) * z
    a3 = math.sin(t) * ch - math.cos(t) * z
    return c3, a3, np.array([-math.sin(y), math.cos(y), 0.0])


def gripper_boxes(g: Grasp, spec: GripperSpec):
    """손가락 2개 + 몸통 상자: (가운데, 축 3개(행: c3, along, a3), 반폭 3개)."""
    c3, a3, along = tool_axes(g.yaw, g.tilt)
    axes = np.stack([c3, along, a3])
    ahead = TIP_BELOW if g.tilt == 0.0 else TILT_TIP_AHEAD
    base = np.asarray(g.center, float) + a3 * ahead           # 두 손가락 끝 가운데
    out = []
    for side in (1.0, -1.0):
        tip = base + side * c3 * (g.open_w / 2 + spec.finger_thick / 2)
        out.append((tip - a3 * spec.finger_len / 2, axes,
                    np.array([spec.finger_thick / 2, spec.finger_width / 2, spec.finger_len / 2])))
    palm = base - a3 * spec.finger_len
    out.append((palm - a3 * spec.body_len / 2, axes,
                np.array([g.open_w / 2 + spec.finger_thick, spec.body_width / 2, spec.body_len / 2])))
    return out


def box_corners(box) -> np.ndarray:
    c, axes, half = box
    return np.array([c + (axes.T @ (half * s)) for s in
                     np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)])


def in_box(pts: np.ndarray, box) -> np.ndarray:
    c, axes, half = box
    return np.all(np.abs((pts - c) @ axes.T) <= half, axis=1)


def check_tilted(g: Grasp, pts: np.ndarray, owner: np.ndarray, spec: GripperSpec, table_z: float) -> Grasp:
    """기울인 후보: 손가락·몸통 상자가 바닥 + 3 위이고, 상자 안에 다른 것(벽·물건)의 점이 없어야 함. 밀어 넣기 없음."""
    if g.open_w > spec.max_open:
        return replace(g, reason=f"벌림 폭 초과({g.open_w:.0f} > {spec.max_open:.0f}mm)")
    boxes = gripper_boxes(g, spec)
    if min(box_corners(b)[:, 2].min() for b in boxes) < table_z + FLOOR_GAP:
        return replace(g, reason="기울이면 아래 손가락이 바닥에 닿음")
    other = pts[(owner != g.det) & (pts[:, 2] > table_z + FLOOR_GAP)]
    if any(np.any(in_box(other, b)) for b in boxes[:2]):
        return replace(g, reason="기울여도 손가락 자리에 벽/물체")
    if np.any(in_box(other, boxes[2])):
        return replace(g, reason="기울이면 그리퍼 몸통이 걸림")
    score = 2.0 - abs(g.tilt) / TILT_SCORE - abs(g.axis_off) / 40.0 + 0.2 * g.conf
    return replace(g, state="clear", clearance=0.0, score=score)


def _box_select(pts_xy: np.ndarray, center: np.ndarray, u: np.ndarray, half_u: float, half_v: float) -> np.ndarray:
    v = np.array([-u[1], u[0]])
    rel = pts_xy - center
    return (np.abs(rel @ u) <= half_u) & (np.abs(rel @ v) <= half_v)


def check(g: Grasp, pts: np.ndarray, owner: np.ndarray, footprints: Dict[int, np.ndarray],
          spec: GripperSpec, table_z: float) -> Grasp:
    """pts (N,3) 뎁스 점, owner (N,) 검출 번호 또는 -1. 등급을 매긴 복사본(state 비면 reason에 이유)."""
    if g.tilt != 0.0:
        return check_tilted(g, pts, owner, spec, table_z)
    if g.open_w > spec.max_open:
        return replace(g, reason=f"벌림 폭 초과({g.open_w:.0f} > {spec.max_open:.0f}mm)")
    t = math.radians(g.yaw)
    c = np.array([math.cos(t), math.sin(t)])
    tip_z = max(table_z + 3.0, g.center[2] - TIP_BELOW)
    high = pts[:, 2] > tip_z + OBST_TOL
    body = (pts[:, 2] > tip_z + spec.finger_len) & (owner != g.det) & _box_select(
        pts[:, :2], g.center[:2], c, g.open_w / 2 + spec.finger_thick, spec.body_width / 2)
    if np.any(body):                         # 손바닥(손가락 끝 + 손가락 길이) 위 몸통 자리에 높은 물체
        return replace(g, reason="몸통 자리에 벽/물체")
    sides = []
    for side in (1.0, -1.0):
        s = c * side
        fc = g.center[:2] + s * (g.open_w / 2 + spec.finger_thick / 2)
        hit = high & (owner != g.det) & _box_select(pts[:, :2], fc, s, spec.finger_thick / 2, spec.finger_width / 2)
        sides.append((s, fc, hit))
    clearance, wedges = 10.0, 0
    for k, (s, fc, hit) in enumerate(sides):
        if not np.any(hit):
            for extra in (2.0, 4.0, 6.0, 8.0, 10.0):   # 바깥으로 얼마나 더 비었나
                fc2 = fc + s * extra / 2
                if np.any(high & (owner != g.det) & _box_select(
                        pts[:, :2], fc2, s, spec.finger_thick / 2 + extra / 2, spec.finger_width / 2)):
                    clearance = min(clearance, extra - 2.0)
                    break
            continue
        others = set(owner[hit].tolist())
        if -1 in others:
            return replace(g, reason="손가락 자리에 벽/모르는 물체")
        neighbours_move = True                 # 밀어 낼 물건들 바깥쪽이 비었나
        for j in others:
            far = float(np.max((footprints[j] - g.center[:2]) @ s))
            room_c = g.center[:2] + s * (far + (spec.finger_thick + spec.margin) / 2)
            if np.any((pts[:, 2] > table_z + PUSH_ROOM_Z) & (owner != j) & _box_select(
                    pts[:, :2], room_c, s, (spec.finger_thick + spec.margin) / 2, spec.finger_width / 2)):
                neighbours_move = False
        target_moves = not np.any(sides[1 - k][2])   # 반대쪽이 비면 잡을 물건이 그쪽으로 비킴
        if not (neighbours_move or target_moves):
            return replace(g, reason="옆 물건도 잡을 물건도 비킬 자리 없음")
        wedges += 1
        clearance = 0.0
    state = "clear" if wedges == 0 else "wedge"
    score = 2.0 - 0.6 * wedges + clearance / 20.0 - abs(g.axis_off) / 40.0 \
        - abs(g.ang_off) / 60.0 + 0.2 * g.conf
    return replace(g, state=state, clearance=clearance, score=score)


def edge_cut(mask: np.ndarray, xy: np.ndarray, cls: str) -> int:
    """사진 끝에 긴 축 한쪽 끝만 잘렸고 보통 길이의 CUT_MIN_VIS 이상 보이면 잘린 쪽(+1 = a1, −1 = a0), 아니면 0.
    xy = footprint_xy(mask, ...)(화소 순서 같음). 종이컵은 넓은 쪽을 몰라서 0."""
    shape = SHAPES.get(cls)
    if shape is None or not shape.length or shape.narrow_end_bottom:
        return 0
    v, u = np.nonzero(mask)
    h, w = mask.shape
    edge = (v < EDGE) | (v >= h - EDGE) | (u < EDGE) | (u >= w - EDGE)
    a, _ = _axes(xy)
    p = xy @ a
    a0, a1 = _extent(p)
    if a1 - a0 < CUT_MIN_VIS * shape.length or not edge.any():
        return 0
    pe = p[edge]
    if np.all(pe >= a1 - CUT_END * (a1 - a0)):
        return 1
    if np.all(pe <= a0 + CUT_END * (a1 - a0)):
        return -1
    return 0


def _touches_edge(mask: np.ndarray) -> bool:
    return bool(mask[:EDGE].any() or mask[-EDGE:].any() or mask[:, :EDGE].any() or mask[:, -EDGE:].any())


def keep_largest_part(dets: Sequence[Detection]) -> List[Detection]:
    """마스크마다 가장 큰 덩어리만 남긴다. 통 바닥 구석·그림자로 번져 떨어진 얼룩(12-01 새 집는 통의 페트병)이
    폭·중심 계산을 망치지 않게."""
    import cv2
    out = []
    for d in dets:
        n, lab, st, _ = cv2.connectedComponentsWithStats(d.mask.astype(np.uint8), connectivity=8)
        if n > 2:
            d = replace(d, mask=lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
        out.append(d)
    return out


DUP_INSIDE = 0.5     # 마스크가 다른(더 큰) 마스크 안에 이만큼 넘게 들어 있으면 같은 물건을 한 번 더 찾은 것


def drop_duplicates(dets: Sequence[Detection], inside: float = DUP_INSIDE) -> List[Detection]:
    """한 물건의 일부를 따로 찾은 검출(예: 11-24 종이컵 입구)을 버린다. 큰 마스크를 남긴다.
    모델의 상자 NMS는 작은 상자가 큰 상자 안에 있으면 IoU가 낮아 둘 다 남긴다."""
    area = [int(d.mask.sum()) for d in dets]
    order = sorted(range(len(dets)), key=lambda i: -area[i])
    kept: List[int] = []
    for i in order:
        if area[i] == 0 or any(np.count_nonzero(dets[i].mask & dets[k].mask) > inside * area[i] for k in kept):
            continue
        kept.append(i)
    return [dets[i] for i in sorted(kept)]


def plan(dets: Sequence[Detection], depth: np.ndarray, K: np.ndarray, T_cam: np.ndarray, table,
         spec: GripperSpec, candidates=None, walls: Optional[np.ndarray] = None) -> Tuple[List[Grasp], List[Tuple[int, str]]]:
    """검출마다 가장 좋은 잡기 하나, 점수 높은 순. candidates(det, cls, xy, table_z, spec, conf) 바꿔 끼우기 가능.
    walls: 뎁스에 없는 장애물 점 (N, 3)(집는 통 벽, wall_points) — 주인 없는 점(−1)으로 더한다."""
    from . import vision as fo
    gen = candidates or analytic_candidates
    P_full = P = fo.depth_to_base(depth, K, T_cam)
    owner_img = np.full(depth.shape, -1, np.int32)
    for i, d in enumerate(dets):
        owner_img[d.mask & (owner_img < 0)] = i
    P, sub_owner = P[::2, ::2], owner_img[::2, ::2]     # 2칸마다 1점: 손가락 자리 하나에 약 250점, 판단엔 충분
    valid = np.isfinite(P[..., 2])
    pts, owner = P[valid], sub_owner[valid]
    if walls is not None and len(walls):
        pts = np.concatenate([pts, np.asarray(walls, float)])
        owner = np.concatenate([owner, np.full(len(walls), -1, owner.dtype)])

    footprints, centers_z, radii, rejected, grasps = {}, {}, {}, [], []
    for i, d in enumerate(dets):
        if d.cls not in SHAPES:
            continue
        v, u = np.nonzero(d.mask)
        if len(u) == 0:
            continue
        footprints[i], centers_z[i], radii[i] = object_rest(d.mask, P_full, K, T_cam, table, d.cls)   # 쌓였으면 아래 물건 위
    for i, d in enumerate(dets):
        if i not in footprints:
            rejected.append((i, f"모르는 종류 {d.cls}"))
            continue
        if d.mask.sum() < MIN_MASK:
            rejected.append((i, f"마스크가 작음({int(d.mask.sum())}화소)"))
            continue
        cut = edge_cut(d.mask, footprints[i], d.cls) if _touches_edge(d.mask) else 0
        if _touches_edge(d.mask) and not cut:
            rejected.append((i, "화면 가장자리에 걸림"))
            continue
        # 걸림 확인에는 작업대보다 높은 점만, 물건 주변(LOCAL_R)만 필요하다(11-19: 전체 점이면 6개에 37초)
        near = (pts[:, 2] > centers_z[i] + 3.0) & (
            np.linalg.norm(pts[:, :2] - footprints[i].mean(axis=0), axis=1) < LOCAL_R)
        graded = [g if g.reason else check(g, pts[near], owner[near], footprints, spec, centers_z[i])
                  for g in gen(i, d.cls, footprints[i], centers_z[i], spec, d.conf, cut=cut, radius=radii[i])]
        ok = [g for g in graded if g.state]
        if ok:
            ranked = sorted(ok, key=lambda g: -g.score)
            chosen = [ranked[0]]
            for g in ranked[1:]:
                if len(chosen) > MAX_ALTS:
                    break
                if all(distinct(g, c) for c in chosen):
                    chosen.append(g)
            grasps.append(replace(chosen[0], alts=chosen[1:]))
        else:
            hid = [g.reason for g in graded if g.reason.startswith("가려짐")]   # 다른 걸 먼저 집으면 풀림 → 먼저 알림
            why = Counter(g.reason for g in graded).most_common(1)
            rejected.append((i, hid[0] if hid else why[0][0] if why else "후보 없음"))
    grasps.sort(key=lambda g: -g.score)
    return grasps, rejected


def yaw_to_rz(yaw: float, home_rz: float) -> float:
    """손가락 닫는 방향(플랜지 x축과 같다고 가정) → 플랜지 rz. 180° 대칭이므로 홈 rz에서 ±90° 안을 고름."""
    rz = yaw
    while rz - home_rz > 90.0:
        rz -= 180.0
    while rz - home_rz < -90.0:
        rz += 180.0
    return rz
