"""실물 여유 검사: 플랜지에 아무것도 달지 않은 실물 로봇이 잡는 높이까지 내려갈 때 닿을 수 있는 것은
플랜지 끝면(6축 끝, 반지름 FLANGE_R)과 카메라(6축 하우징 장착, 케이블 포함)뿐이다.
이동 자세마다 둘의 가장 낮은 점이 발자국 안의 장면(홈 사진 점구름)·집는 통 벽·담는 통 테두리·작업대보다
REAL_CLEAR 넘게 위인지 본다. 좌표는 로봇 베이스 mm.
"""
import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import vision

FLANGE_R = 40.0         # HCR-3A 6축 끝(툴 I/O 부품) 최대 반경 38.3mm(models/hcr3a/link6.stl)을 올림
REAL_CLEAR = 30.0       # 가장 낮은 점 ≥ 장애물 + 이만큼
FOOT_MARGIN = 20.0      # 발자국을 이만큼 넓혀서 본다
CELL = 10.0             # 점구름 높이 지도 칸(mm)
RIM_N = 16              # 플랜지 끝면 둘레 점 수
SOURCE_WALL = 2.4       # 집는 통 벽 두께(spike/bins/make_bins.py)
TARGET_WALL = 2.0       # 담는 통 벽 두께


def load_stl_points(path: str, max_points: int = 400) -> np.ndarray:
    """이진 STL 꼭짓점(겹친 점 하나로), max_points 넘으면 고르게 솎음. (N, 3) mm."""
    with open(path, "rb") as f:
        b = f.read()
    n = struct.unpack("<I", b[80:84])[0]
    tri = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    v = np.unique(np.round(tri["v"].reshape(-1, 3).astype(float), 1), axis=0)
    if len(v) > max_points:
        v = v[np.linspace(0, len(v) - 1, max_points).astype(int)]
    return v


@dataclass
class Box:
    """통 테두리 띠: 가운데 (cx, cy), 각도 deg, 안쪽 반폭 hw·hl, 벽 두께 t, 윗면 top."""
    cx: float
    cy: float
    deg: float
    hw: float
    hl: float
    t: float
    top: float
    name: str

    def hits(self, xy: np.ndarray, margin: float) -> bool:
        """발자국 점들(xy, margin만큼 넓힘)이 벽 띠에 걸치는가."""
        a = math.radians(self.deg)
        d = xy - [self.cx, self.cy]
        u = np.abs(d @ [math.cos(a), math.sin(a)])
        v = np.abs(d @ [-math.sin(a), math.cos(a)])
        outer = (u <= self.hw + self.t + margin) & (v <= self.hl + self.t + margin)
        inner = (u < self.hw - margin) & (v < self.hl - margin)
        return bool(np.any(outer & ~inner))


@dataclass
class Obstacles:
    points: np.ndarray
    table_z: float
    boxes: List[Box] = field(default_factory=list)
    _grid: Optional[np.ndarray] = None
    _origin: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def __post_init__(self):
        if len(self.points):
            self._origin = self.points[:, :2].min(axis=0) - CELL
            idx = np.floor((self.points[:, :2] - self._origin) / CELL).astype(int)
            shape = idx.max(axis=0) + 2
            self._grid = np.full(shape, -np.inf)
            np.maximum.at(self._grid, (idx[:, 0], idx[:, 1]), self.points[:, 2])

    def max_height(self, xy: np.ndarray, margin: float) -> float:
        """발자국 점들 주변(margin) 칸의 점구름 최고 높이. 점이 없으면 −inf."""
        if self._grid is None:
            return -math.inf
        k = int(math.ceil(margin / CELL))
        idx = np.floor((xy - self._origin) / CELL).astype(int)
        off = np.array([(i, j) for i in range(-k, k + 1) for j in range(-k, k + 1)])
        cells = np.unique((idx[:, None, :] + off[None, :, :]).reshape(-1, 2), axis=0)
        ok = (cells[:, 0] >= 0) & (cells[:, 1] >= 0) & (cells[:, 0] < self._grid.shape[0]) & \
             (cells[:, 1] < self._grid.shape[1])
        cells = cells[ok]
        return float(self._grid[cells[:, 0], cells[:, 1]].max()) if len(cells) else -math.inf


def obstacles_from(workspace: dict, bins: Dict[str, object], c, points: np.ndarray) -> Obstacles:
    """현장 설정(작업대·집는 통)과 담는 통, 홈 사진 점구름 → 장애물."""
    table_z = float(workspace.get("table", {}).get("z", 0.0))
    boxes = []
    sb = workspace.get("source_bin")
    if sb:
        boxes.append(Box(float(sb["x"]), float(sb["y"]), float(sb.get("deg", 0.0)), float(sb["w"]) / 2.0,
                         float(sb["l"]) / 2.0, SOURCE_WALL, table_z + float(sb.get("h", 0.0)), "집는 통 벽"))
    for b in bins.values():
        boxes.append(Box(float(b.point[0]), float(b.point[1]), 0.0, c.bin_half, c.bin_half, TARGET_WALL,
                         c.bin_top, "담는 통"))
    return Obstacles(np.asarray(points, float).reshape(-1, 3), table_z, boxes)


def _flange_points(T: np.ndarray) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * math.pi, RIM_N, endpoint=False)
    local = np.c_[FLANGE_R * np.cos(a), FLANGE_R * np.sin(a), np.zeros(RIM_N), np.ones(RIM_N)]
    local = np.vstack([local, [0.0, 0.0, 0.0, 1.0]])
    return (T @ local.T).T[:, :3]


def _body_problem(pts: np.ndarray, obs: Obstacles) -> Optional[tuple]:
    low = float(pts[:, 2].min())
    xy = pts[:, :2]
    if low < obs.table_z + REAL_CLEAR:
        return "작업대", low - obs.table_z
    top = obs.max_height(xy, FOOT_MARGIN)
    if low < top + REAL_CLEAR:
        return "물건", low - top
    for b in obs.boxes:
        if low < b.top + REAL_CLEAR and b.hits(xy, FOOT_MARGIN):
            return b.name, low - b.top
    return None


def clearance_problems(poses: Sequence[np.ndarray], joints: Sequence[Sequence[float]], obs: Obstacles, mount,
                       cam_pts: np.ndarray, labels: Optional[Sequence[str]] = None) -> List[str]:
    """자세마다 플랜지 끝면·카메라 검사. 첫 문제 하나(앞에서부터). joints[k][5] = 6축 각도(카메라 위치)."""
    X, sign = mount
    cam_h = np.c_[cam_pts, np.ones(len(cam_pts))].T
    for k, T in enumerate(poses):
        label = labels[k] if labels is not None else f"{k + 1}번째 자세"
        bodies = [("플랜지", _flange_points(T))]
        if len(cam_pts):
            bodies.append(("카메라", (vision.hand_T(T, float(joints[k][5]), sign) @ X @ cam_h).T[:, :3]))
        for name, pts in bodies:
            p = _body_problem(pts, obs)
            if p is not None:
                what, gap = p
                return [f"실물 여유 부족 — {label}에서 {name}가 {what}보다 {gap:.0f}mm 위"]
    return []
