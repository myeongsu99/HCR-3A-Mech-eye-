"""가상 그리퍼 운전: 홈 사진으로 만든 가상 장면(물건·점구름), 닫기 순간의 잡기 판정, 놓기.

실물 로봇에는 그리퍼가 없고(플랜지 비움), 3D 화면의 같은 자세에 평행 그리퍼(GripperSpec)를 단 것으로 친다.
판정은 기하 계산이다(물리 시뮬레이션 아님): 벌림, 잡는 위치, 손가락·몸통이 다른 점에 닿는지.
좌표는 로봇 베이스 mm, z 위. 플랜지 좌표: x = 닫는 방향, z = 손가락 방향(cell.tool_T와 같음).
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import grasp_plan as gp

FIND_R = 30.0           # 손가락 가운데에서 이 수평 거리 안의 물건만 대상
WIDTH_MARGIN = 2.0      # 벌릴 때 물건 양쪽에 있어야 할 틈
HEIGHT_MARGIN = 2.0     # 손가락 끝이 물건 가운데(가장 넓은 선)보다 이만큼 아래. 수직 잡기는 5mm 아래로 가므로(TIP_BELOW) 3mm 여유
HIT_POINTS = 5          # 손가락·몸통 안에 이보다 많은 점이 있으면 닿음(얇은 벽 윗면도 잡히게, 점은 3화소마다)
TILT_MIN = 5.0          # 손가락 방향이 수직에서 이보다 기울면 기울여 잡기
TILT_HEIGHT_TOL = 6.0   # 기울여 잡기: 손가락 끝(닫는 선)이 물건 가운데 높이에서 이만큼 안
FLOOR_GAP = 3.0         # 손가락 끝이 작업대 + 이만큼보다 아래면 닿음
R_RANGE = gp.R_RANGE    # 사진에서 잰 반지름 범위(가는 캔 53 ~ 보통 캔·병 67)
CUP_R = (25.0, 36.5)    # 종이컵 좁은 쪽·넓은 쪽 반지름(아랫지름 50, 윗지름 73)
MIN_DEPTH_PX = 50       # 뎁스 있는 마스크 화소가 이보다 적으면 가상 물건을 만들지 않음
SKIP_R = 40.0           # 치운 자리(가상 모드)에서 이 거리 안의 검출은 만들지 않음
WALL_RGB = 150          # 설정에서 넣은 집는 통 벽 점의 3D 화면 색(회색)
NAMES = {"can": "캔", "paper_cup": "종이컵", "plastic_bottle": "페트병"}


@dataclass
class VObject:
    cls: str
    T: np.ndarray            # 4×4, x = 긴 축(종이컵은 x+ 쪽이 넓음), 원점 = 가운데
    length: float
    r: float                 # 반지름(종이컵은 x− 좁은 쪽)
    r2: float                # 종이컵 x+ 넓은 쪽 반지름, 원통은 r와 같음
    state: str = "table"     # "table" | "held" | "bin:<cls>"

    def radius_at(self, s: float) -> float:
        """긴 축 위치 s(가운데 0)의 반지름."""
        f = min(max(s / self.length + 0.5, 0.0), 1.0)
        return self.r + (self.r2 - self.r) * f


@dataclass
class Scene:
    objects: List[VObject]
    points: np.ndarray       # (N, 3) 홈 사진 점구름(솎음)
    owner: np.ndarray        # (N,) 점이 속한 물건 번호, −1 = 물건 아님(통·작업대 등)
    colors: np.ndarray       # (N, 3) uint8 RGB
    table_z: float


@dataclass
class Judgement:
    ok: bool
    reason: str
    target: Optional[int]
    point: np.ndarray = field(default_factory=lambda: np.zeros(3))   # 손가락 가운데(판정 표시 자리)


# ---------------- 장면 ----------------

def _object_from(det, P, valid, K, T_cam, table) -> Optional[VObject]:
    m = det.mask & valid
    if np.count_nonzero(m) < MIN_DEPTH_PX or not det.mask.any():
        return None
    foot, tz, r = gp.object_rest(det.mask, P, K, T_cam, table, det.cls)   # 잡기 계획과 같은 받침·반지름
    cup = det.cls == "paper_cup"
    ctr = foot.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((foot - ctr).T))
    axis = v[:, int(np.argmax(w))]
    s = (foot - ctr) @ axis
    lo, hi = np.percentile(s, [2, 98])                 # 튀는 화소에 강하게, 고른 분포면 범위의 96%
    length = float(hi - lo) / 0.96
    mid = ctr + axis * (lo + hi) / 2.0
    r1, r2 = (CUP_R if cup else (r, r))
    if cup:                                            # 좁은 쪽을 x−로: 양 끝 20% 구간의 폭 비교
        t = np.abs((foot - ctr) @ np.array([-axis[1], axis[0]]))
        q = (s - lo) / max(length, 1e-6)
        if np.any(q < 0.2) and np.any(q > 0.8) and np.median(t[q < 0.2]) > np.median(t[q > 0.8]):
            axis = -axis
    T = np.eye(4)
    T[:3, 0] = [axis[0], axis[1], 0.0]
    T[:3, 2] = [0.0, 0.0, 1.0]
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    T[:3, 3] = [mid[0], mid[1], tz + (r1 + r2) / 2.0]
    return VObject(det.cls, T, length, r1, r2)


def build_scene(dets, P, valid, img, K, T_cam, table, keep: Sequence[VObject] = (), skip_xy=(),
                step: int = 3, walls: Optional[np.ndarray] = None) -> Scene:
    """홈 사진 한 장 → 장면. keep(잡힌·통 안 물건)은 그대로, skip_xy 근처 검출은 만들지 않는다.
    walls: 집는 통 벽 점(gp.wall_points) — 벽 바깥쪽은 뎁스에 없어서 '통 벽' 점(−1)으로 더한다."""
    objects = list(keep)
    owner_img = np.full(valid.shape, -1, int)
    gone = np.zeros(valid.shape, bool)                 # 치운 물건(가상 모드: 사진은 그대로)의 화소는 점구름에서 뺀다
    for d in dets:
        o = _object_from(d, P, valid, K, T_cam, table)
        if o is not None and any(math.dist(o.T[:2, 3], xy) <= SKIP_R for xy in skip_xy):
            gone |= d.mask
            continue
        if o is None:
            continue
        owner_img[d.mask] = len(objects)
        objects.append(o)
    sel = np.zeros(valid.shape, bool)
    sel[::step, ::step] = True
    sel &= valid & ~gone
    seed = np.array([0.0, 0.0])
    if np.any(valid):
        seed = np.nanmean(P[valid][:, :2], axis=0)
    pts, own, col = P[sel].astype(float), owner_img[sel], img[sel][:, ::-1].astype(np.uint8)
    if walls is not None and len(walls):
        pts = np.concatenate([pts, np.asarray(walls, float)])
        own = np.concatenate([own, np.full(len(walls), -1, own.dtype)])
        col = np.concatenate([col, np.full((len(walls), 3), WALL_RGB, np.uint8)])
    return Scene(objects, pts, own, col, gp.table_z_at(table, *seed))


# ---------------- 판정 ----------------

def _boxes(open_w: float, spec: gp.GripperSpec, c):
    """플랜지 좌표의 상자들 (가운데, 반폭) — 손가락 두 개와 몸통."""
    ox, oy = c.tip_offset
    zf = c.tool_len - spec.finger_len / 2.0
    hx = spec.finger_thick / 2.0
    fingers = [(np.array([ox + sgn * (open_w / 2.0 + hx), oy, zf]),
                np.array([hx, spec.finger_width / 2.0, spec.finger_len / 2.0])) for sgn in (-1, 1)]
    body_h = (c.tool_len - spec.finger_len) / 2.0
    body = (np.array([ox, oy, body_h]), np.array([open_w / 2.0 + spec.finger_thick, spec.body_width / 2.0, body_h]))
    return fingers, body


def _inside(pts_f: np.ndarray, ctr: np.ndarray, half: np.ndarray) -> np.ndarray:
    return np.all(np.abs(pts_f - ctr) <= half, axis=1)


def judge_grasp(T_flange: np.ndarray, open_w: float, scene: Scene, spec: gp.GripperSpec, c,
                allow_push: bool = False) -> Judgement:
    """닫기 순간의 실제 플랜지 자세로 잡기 판정(설계: 대상 → 벌림 → 잡는 위치 → 충돌).
    allow_push: 끼워 잡기(잡기 계획이 옆 물건을 밀며 들어간다고 판단) — 손가락이 작업대 위 다른 물건에 닿는 것은 허용
    (통 벽·몸통 충돌은 그대로 실패)."""
    R, t = T_flange[:3, :3], T_flange[:3, 3]
    tip = T_flange @ np.array([c.tip_offset[0], c.tip_offset[1], c.tool_len, 1.0])
    tip = tip[:3]
    close_dir = R[:, 0]
    # 1. 대상
    best, best_d = None, FIND_R
    for i, o in enumerate(scene.objects):
        if o.state != "table":
            continue
        ax = o.T[:3, 0]
        rel = tip[:2] - o.T[:2, 3]
        s = float(rel @ ax[:2])
        half = o.length / 2.0
        s_c = min(max(s, -half), half)
        d = float(np.linalg.norm(rel - ax[:2] * s_c))
        if d <= best_d:
            best, best_d = i, d
    if best is None:
        return Judgement(False, "손가락 사이에 물건 없음", None, tip)
    o = scene.objects[best]
    ax = o.T[:3, 0]
    perp = np.array([-ax[1], ax[0], 0.0])
    rel = tip - o.T[:3, 3]
    s = float(rel[:2] @ ax[:2])
    # 2. 벌림: 닫는 방향으로 잰 폭
    ch = close_dir.copy()
    ch[2] = 0.0
    n = np.linalg.norm(ch)
    cos_t = abs(float(ch @ perp) / n) if n > 1e-9 else 1.0
    width = 2.0 * o.radius_at(s) / max(cos_t, 0.2)
    if width > open_w - 2.0 * WIDTH_MARGIN:
        return Judgement(False, f"벌림 부족(폭 {width:.0f} / 벌림 {open_w:.0f})", best, tip)
    # 3. 잡는 위치
    d = float(rel[:2] @ (ch[:2] / n)) if n > 1e-9 else 0.0
    if abs(d) > (open_w - width) / 2.0:
        return Judgement(False, f"손가락이 물건에 걸림({abs(d):.0f}mm 어긋남)", best, tip)
    if abs(s) > o.length / 2.0 - spec.finger_width / 2.0:
        return Judgement(False, "물건 끝을 잡음", best, tip)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
    if tilt > TILT_MIN:                                 # 기울여 잡기: 끝은 잡는 선(가운데)에서 멈추고 닫는 선이 가운데를 지남
        need = tip[2] - (o.T[2, 3] + TILT_HEIGHT_TOL)
    else:                                               # 수직: 가장 넓은 선 아래까지 감쌈
        need = tip[2] - (o.T[2, 3] - HEIGHT_MARGIN)
    if need > 0:
        return Judgement(False, f"잡는 높이 부족({need:.0f}mm)", best, tip)
    # 4. 충돌
    if tip[2] < scene.table_z + FLOOR_GAP:
        return Judgement(False, "손가락이 작업대에 닿음", best, tip)
    if len(scene.points):
        mask = scene.owner != best
        pts = scene.points[mask]
        own = scene.owner[mask]
        pf = (pts - t) @ R                              # 플랜지 좌표
        fingers, body = _boxes(open_w, spec, c)
        loose = np.array([k >= 0 and scene.objects[k].state == "table" for k in own], bool) if len(own) else             np.zeros(0, bool)
        pushed = set()
        for part, (ctr, half) in [("손가락이", f) for f in fingers] + [("그리퍼 몸통이", body)]:
            hit = _inside(pf, ctr, half)
            if allow_push and part == "손가락이":
                if np.count_nonzero(hit & loose) > HIT_POINTS:
                    pushed |= set(int(k) for k in np.unique(own[hit & loose]))
                hit = hit & ~loose
            if np.count_nonzero(hit) > HIT_POINTS:
                ids, counts = np.unique(own[hit], return_counts=True)
                k = int(ids[int(np.argmax(counts))])
                name = NAMES.get(scene.objects[k].cls, scene.objects[k].cls) if k >= 0 else "통 벽"
                return Judgement(False, f"{part} {name}에 닿음", best, tip)
        if pushed:
            names = "·".join(sorted({NAMES.get(scene.objects[k].cls, scene.objects[k].cls) for k in pushed}))
            return Judgement(True, f"성공 — {names}을 밀며 끼워 잡음", best, tip)
    return Judgement(True, "성공", best, tip)


# ---------------- 놓기 ----------------

def release(obj: VObject, bins: Dict[str, object], c, table_z: float) -> VObject:
    """잡고 있던 물건(T = 놓는 순간 자세)을 바로 아래로: 담는 통 안쪽이면 통 바닥, 아니면 작업대."""
    x, y = obj.T[0, 3], obj.T[1, 3]
    T = obj.T.copy()
    ax = T[:3, 0].copy()
    ax[2] = 0.0
    ax = ax / (np.linalg.norm(ax) or 1.0)
    T[:3, 0], T[:3, 2] = ax, [0.0, 0.0, 1.0]
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    r = (obj.r + obj.r2) / 2.0
    for name, b in bins.items():
        if abs(x - b.point[0]) <= c.bin_half and abs(y - b.point[1]) <= c.bin_half:
            T[2, 3] = c.bin_floor + r
            return VObject(obj.cls, T, obj.length, obj.r, obj.r2, state=f"bin:{name}")
    T[2, 3] = table_z + r
    return VObject(obj.cls, T, obj.length, obj.r, obj.r2, state="table")


# ---------------- 가상 그리퍼(드라이버) ----------------

class VirtualGripper:
    """실물 그리퍼 드라이버(inner, 예: PLC 램프 IoGripper)를 감싼다: 명령을 먼저 inner에 보내고(확인 실패는 그대로 올림),
    그다음 같은 명령을 가상 그리퍼에 — 닫기는 로봇이 보고한 실제 플랜지 자세로 잡기 판정, 놓기는 잡은 물건을 내려놓음."""
    real = False
    virtual = True

    def __init__(self, inner, robot, spec: gp.GripperSpec, c, bins: Dict[str, object]):
        self.inner, self.robot, self.spec, self.c, self.bins = inner, robot, spec, c, bins
        self.io = getattr(inner, "io", None)
        self.scene: Optional[Scene] = None
        self.width = spec.max_open
        self._hold: Optional[tuple] = None         # (물건 번호, 플랜지 기준 자세) — 화면 스레드가 같이 읽으므로 한 번에 바꾼다
        self.last: Optional[Judgement] = None
        self.placed: Optional[tuple] = None        # 마지막 놓기에서 내려놓은 물건 (cls, state), 없으면 None
        self.tries = 0
        self.ok = 0
        self.allow_push = False                    # 이번 잡기가 끼워 잡기(옆 물건을 밀며 들어감)면 러너가 켠다

    @property
    def held(self) -> Optional[int]:
        h = self._hold
        return h[0] if h else None

    @property
    def rel(self) -> Optional[np.ndarray]:
        h = self._hold
        return h[1] if h else None

    # 장면
    def set_scene(self, scene: Scene) -> None:
        h = self._hold
        if h is not None and self.scene is not None:              # 들고 있는 물건은 새 장면에서도 같은 것
            held = self.scene.objects[h[0]]
            if held not in scene.objects:
                scene.objects.insert(0, held)
            self._hold = (scene.objects.index(held), h[1])
        self.scene = scene

    def kept(self) -> List[VObject]:
        """새 홈 사진에서도 유지할 물건(잡힌 것, 통 안에 있는 것)."""
        return [o for o in (self.scene.objects if self.scene else []) if o.state != "table"]

    def _flange_T(self) -> np.ndarray:
        from . import geometry as hm
        s = self.robot.state()
        return hm.pose_to_T(s.position, s.orientation)

    # 명령
    def open(self, width_mm: float) -> None:
        self.inner.open(width_mm)
        self.placed = None
        h = self._hold
        if h is not None and self.scene is not None:
            o = self.scene.objects[h[0]]
            moved = VObject(o.cls, self._flange_T() @ h[1], o.length, o.r, o.r2, "held")
            out = release(moved, self.bins, self.c, self.scene.table_z)
            self.scene.objects[h[0]] = out
            self.placed = (out.cls, out.state)
            self._hold = None
        self.width = float(width_mm)

    def close(self, force: str) -> bool:
        result = self.inner.close(force)
        if self.scene is None:
            return result
        T = self._flange_T()
        j = judge_grasp(T, self.width, self.scene, self.spec, self.c, allow_push=self.allow_push)
        self.tries += 1
        self.last = j
        if j.ok:
            self.ok += 1
            if self._hold is None:
                o = self.scene.objects[j.target]
                o.state = "held"
                self._hold = (j.target, np.linalg.inv(T) @ o.T)
        return result

    def close_empty(self, force: str) -> bool:
        """건드리기(nudge): 손가락만 닫음 — 실물 명령(램프)은 보내고, 잡기 판정·시도 횟수는 없음."""
        result = self.inner.close(force)
        self.width = 0.0
        return result

    def shift(self, k: int, dx: float, dy: float) -> None:
        """건드려 끈 만큼 가상 물건을 수평으로 옮긴다(실물 사진은 그대로)."""
        if self.scene is None:
            return
        o = self.scene.objects[k]
        T = o.T.copy()
        T[0, 3] += dx
        T[1, 3] += dy
        o.T = T

    def state(self):
        return self.inner.state() if hasattr(self.inner, "state") else None

    def disconnect(self) -> None:
        if hasattr(self.inner, "disconnect"):
            self.inner.disconnect()

    # 화면
    def snapshot(self) -> dict:
        T = self._flange_T()
        h = self._hold                                   # 한 번만 읽음(사이클 스레드가 바꿔도 같은 값으로)
        objs = []
        for i, o in enumerate(list(self.scene.objects) if self.scene else []):
            To = T @ h[1] if h is not None and i == h[0] else o.T
            objs.append({"cls": o.cls, "T": np.asarray(To, float).flatten().tolist(), "length": o.length,
                         "r": o.r, "r2": o.r2, "state": o.state})
        mark = None
        if self.last is not None:
            mark = {"p": np.asarray(self.last.point, float).tolist(), "ok": self.last.ok, "reason": self.last.reason,
                    "n": self.tries}
        return {"width": self.width, "flange_T": T.flatten().tolist(), "tip": [float(v) for v in self.c.tip_offset],
                "objects": objs, "mark": mark,
                "tries": self.tries, "ok": self.ok}
