"""가상 건드려 잡기: 집는 통 벽에 붙어 잡을 수 없는 물건을 손가락을 닫은 채 벽 반대쪽으로 끌어 떼어 놓고, 옮긴 자리에서 잡는다.

가상 그리퍼 운전에서만 쓴다(실물 로봇은 플랜지가 비어 물건이 안 움직이고, 사진도 그대로). 옮김은 기하 근사다(물리 아님).
좌표는 로봇 베이스 mm, z 위. 물건은 virtual_grip.VObject(x = 긴 축, 원점 = 가운데), 벽은 현장 설정 source_bin(안쪽 바닥).
"""
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import grasp_plan as gp

NUDGE_MM = 40.0          # 벽 반대쪽으로 끄는 거리
PRESS = 3.0              # 물건 윗면보다 이만큼 눌러 댐
CONTACT_IN = 0.5         # 누르는 점: 물건 중심에서 벽 쪽으로 반지름의 이 비율(윗면 벽 쪽 절반)
NEAR_WALL = 15.0         # 물건 표면과 벽(안쪽 바닥 끝) 틈이 이보다 작으면 대상
HAS_GRASP_R = 40.0       # 잡기 후보 중심이 이 거리 안에 있으면 잡을 수 있는 물건(대상 아님)
PUSH_Z = 5.0             # 끌려 갈 자리: 작업대보다 이만큼 높은 다른 물건 점이 있으면 막힘
OBST_TOL = 2.0           # 손가락 끝보다 이만큼 넘게 높은 점이 손가락 자리에 있으면 닿음
ALONG_MAX = 0.75         # 긴 축과 벽 법선의 |cos|가 이 이하인 벽(물건과 나란한 옆 벽)만 — 누운 원통은 옆으로 굴려 뗀다


@dataclass
class Nudge:
    target: int              # 장면 물건 번호
    contact: np.ndarray      # 닫은 손가락 끝 가운데가 누르는 점 (x, y, z)
    direction: np.ndarray    # 끄는 방향(수평 단위 벡터, 벽 안쪽 법선)
    dist: float              # 끄는 거리
    grasp: gp.Grasp          # 옮긴 물건을 잡는 수직 잡기(det = target)


def _walls(sb) -> List[Tuple[np.ndarray, float]]:
    """네 벽: (안쪽 법선, 중심에서 벽까지 거리). 법선은 통 안쪽(중심 쪽)을 향함."""
    a = math.radians(float(sb["deg"]))
    ex, ey = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    hw, hl = float(sb["w"]) / 2, float(sb["l"]) / 2
    return [(-ex, hw), (ex, hw), (-ey, hl), (ey, hl)]   # +x 벽의 안쪽 법선은 −ex …


def nearest_wall(o, sb) -> Tuple[np.ndarray, float]:
    """→ (안쪽 법선 n, 물건 표면과 벽 틈 mm). 틈 = 벽까지 거리 − 벽 쪽(−n)으로 물건이 가장 나간 거리.
    물건과 나란한 옆 벽만 본다(끝 벽 쪽으로 긴 축을 따라 밀지 않음 — 통보다 긴 병은 늘 끝 벽에 걸침)."""
    c = np.array([float(sb["x"]), float(sb["y"])])
    ax = o.T[:2, 0]
    across = np.array([-ax[1], ax[0]])
    best = None
    for n, half in _walls(sb):
        if abs(float(ax @ n)) > ALONG_MAX:
            continue
        reach = float((o.T[:2, 3] - c) @ -n) + abs(float(ax @ n)) * o.length / 2 + abs(float(across @ n)) * max(o.r, o.r2)
        gap = half - reach
        if best is None or gap < best[1]:
            best = (n, gap)
    return best


def _box(pts_xy: np.ndarray, ctr: np.ndarray, u: np.ndarray, half_u: float, half_v: float) -> np.ndarray:
    rel = pts_xy - ctr
    v = np.array([-u[1], u[0]])
    return (np.abs(rel @ u) <= half_u) & (np.abs(rel @ v) <= half_v)


def candidates(scene, sb, grasp_xy: Sequence[Sequence[float]]) -> List[int]:
    """작업대 위 물건 중 잡기 후보가 없고 벽에 붙은 것(벽 틈 작은 순)."""
    out = []
    for k, o in enumerate(scene.objects):
        if o.state != "table" or any(math.dist(o.T[:2, 3], xy) <= HAS_GRASP_R for xy in grasp_xy):
            continue
        _, gap = nearest_wall(o, sb)
        if gap <= NEAR_WALL:
            out.append((gap, k))
    return [k for _, k in sorted(out)]


def plan(k: int, scene, sb, spec: gp.GripperSpec) -> Tuple[Optional[Nudge], str]:
    """→ (건드리기, "") 또는 (None, 못 하는 이유)."""
    o = scene.objects[k]
    n, gap = nearest_wall(o, sb)
    if gap > NEAR_WALL:
        return None, f"벽에서 {gap:.0f}mm 떨어져 있음"
    pts, owner = scene.points, scene.owner
    other = owner != k
    tz = scene.table_z
    ctr, cz = o.T[:2, 3].copy(), float(o.T[2, 3])
    ax = o.T[:2, 0]
    across = np.array([-ax[1], ax[0]])
    r = o.radius_at(0.0)                                       # 가상 물건 반지름(사진에서 잰 값, 종이컵은 가운데)
    # 끌려 갈 자리(옮긴 물건이 새로 차지하는 곳)에 다른 물건
    half_n = float(np.max(np.abs(np.vstack([ax * o.length / 2, across * max(o.r, o.r2)]) @ n)))
    half_t = float(np.max(np.abs(np.vstack([ax * o.length / 2, across * max(o.r, o.r2)]) @ np.array([-n[1], n[0]]))))
    swept_c = ctr + n * (half_n + NUDGE_MM / 2)
    if np.any(other & (owner >= 0) & (pts[:, 2] > tz + PUSH_Z)
              & _box(pts[:, :2], swept_c, n, NUDGE_MM / 2, half_t)):
        return None, "끌려 갈 자리에 다른 물건"
    # 누르는 점(윗면 벽 쪽 절반)과 닫은 손가락이 지나는 자리
    off = CONTACT_IN * r
    contact = np.array([*(ctr - n * off), cz + math.sqrt(max(r * r - off * off, 0.0)) - PRESS])
    fw = 2 * spec.finger_thick
    path_c = contact[:2] + n * NUDGE_MM / 2
    if np.any(other & (pts[:, 2] > contact[2] + OBST_TOL)
              & _box(pts[:, :2], path_c, n, NUDGE_MM / 2 + spec.finger_thick, spec.finger_width / 2 + fw / 2)):
        return None, "끄는 길에 벽/다른 물건"
    # 옮긴 자리에서 수직 잡기
    s = 0.0
    shape = gp.SHAPES.get(o.cls)
    if shape is not None and shape.narrow_end_bottom:
        s = (shape.grasp_frac - 0.5) * o.length                # 좁은 쪽(x−)에서 grasp_frac
    rad = o.radius_at(s) if shape is None or shape.narrow_end_bottom else r
    center = np.array([*(ctr + n * NUDGE_MM + ax * s), cz])
    open_w = 2 * rad + 2 * spec.margin
    if open_w > spec.max_open:
        return None, "옮겨도 벌림 폭 초과"
    tip = cz - gp.TIP_BELOW
    high = other & (pts[:, 2] > tip + OBST_TOL)
    for side in (1.0, -1.0):
        fc = center[:2] + across * side * (open_w / 2 + spec.finger_thick / 2)
        if np.any(high & _box(pts[:, :2], fc, across, spec.finger_thick / 2, spec.finger_width / 2)):
            return None, "옮긴 자리에서도 손가락 자리에 벽/다른 물건"
    yaw = math.degrees(math.atan2(across[1], across[0])) % 180.0
    g = gp.Grasp(k, o.cls, center, yaw, open_w, state="clear", score=1.0, source="N")
    return Nudge(k, contact, n.copy(), NUDGE_MM, g), ""
