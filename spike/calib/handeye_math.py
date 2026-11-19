"""핸드-아이 캘리브레이션 계산 (로봇·카메라 없이 시험 가능한 부분).

- 회전: HCR-3A의 rx, ry, rz [deg]는 R = Rz·Ry·Rx (2026-11-12 실측).
- 위치: API 상태와 move_linear 모두 플랜지 기준 (이전 프로젝트 설계 5번, 실물에서 다시 확인할 것).
- 자세 계획: 플랜지 Z축 위, 보정판 깊이(D)에 있는 점을 회전 중심으로 돌린다. 이 점은 플랜지 좌표로
  고정이므로 카메라를 어떻게 달았든 화면의 같은 자리에 남는다 → 보정판이 계속 보인다.
- 풀이: AX=XB (eye-in-hand), Park·Andreff 방식. OpenCV 5.0 파이썬 패키지에는 calibrateHandEye가 없다. 결과 X = 손 좌표로 본 카메라 자세 (T_base_cam = T_hand · X).
- 카메라는 6축 하우징에 달려 6축과 같이 돌지 않는다(2026-11-17): 손 좌표 = wrist_T(플랜지, q6, sign).
"""
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_to_R(rx: float, ry: float, rz: float) -> np.ndarray:
    return _rz(math.radians(rz)) @ _ry(math.radians(ry)) @ _rx(math.radians(rx))


def R_to_euler(R: np.ndarray) -> List[float]:
    ry = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    rx = math.atan2(R[2, 1], R[2, 2])
    rz = math.atan2(R[1, 0], R[0, 0])
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def pose_to_T(position: Sequence[float], orientation: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = euler_to_R(*orientation)
    T[:3, 3] = position
    return T


def T_to_pose(T: np.ndarray) -> Tuple[List[float], List[float]]:
    return [float(v) for v in T[:3, 3]], R_to_euler(T[:3, :3])


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _axis_angle(axis, angle_rad) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(axis, np.float64).reshape(3) * angle_rad)
    return R


def _trans(v) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = v
    return T


@dataclass(frozen=True)
class View:
    direction: float  # 기울이는 축의 방향 (플랜지 XY 평면에서, deg)
    tilt: float       # 기울기 (deg)
    spin: float       # 플랜지 Z축 회전 (deg)
    dz: float         # 보정판 쪽으로 다가가는 거리 (mm, +면 가까워짐)


def default_views() -> List[View]:
    """원을 따라 도는 순서로 16개. 기울기 8–28°, 거리 0–80mm 가까이.
    화면 회전(spin)은 쓰지 않는다: 플랜지 Z축 회전은 6축만 돌리고, 카메라는 6축 하우징에 달려 있어 그대로다."""
    ring = [View(d, 20.0, 0.0, 0.0 if i % 2 == 0 else 40.0) for i, d in enumerate(range(0, 360, 45))]
    wide = [View(22.5 + 90 * k, 28.0, 0.0, 20.0) for k in range(4)]
    extra = [View(90.0, 8.0, 0.0, 80.0), View(200.0, 15.0, 0.0, 30.0),
             View(135.0, 12.0, 0.0, 60.0), View(315.0, 12.0, 0.0, 60.0)]
    return ring + wide + extra


def view_pose(start: np.ndarray, depth: float, view: View) -> np.ndarray:
    axis = [math.cos(math.radians(view.direction)), math.sin(math.radians(view.direction)), 0.0]
    R = np.eye(4)
    R[:3, :3] = _axis_angle(axis, math.radians(view.tilt)) @ _rz(math.radians(view.spin))
    p = _trans([0, 0, depth])
    return start @ p @ R @ np.linalg.inv(p) @ _trans([0, 0, view.dz])


def _step_ok(a: np.ndarray, b: np.ndarray, max_mm: float, max_deg: float) -> bool:
    if np.linalg.norm(b[:3, 3] - a[:3, 3]) > max_mm:
        return False
    ea, eb = R_to_euler(a[:3, :3]), R_to_euler(b[:3, :3])
    return max(angle_diff(x, y) for x, y in zip(ea, eb)) <= max_deg


def interpolate(a: np.ndarray, b: np.ndarray, depth: float, max_mm: float, max_deg: float) -> List[np.ndarray]:
    """a에서 b까지 회전 중심(플랜지 Z, depth)을 기준으로 나눈 중간 자세들. a는 빼고 b는 넣는다."""
    p = _trans([0, 0, depth])
    M = np.linalg.inv(p) @ np.linalg.inv(a) @ b @ p
    rvec, _ = cv2.Rodrigues(M[:3, :3])
    t = M[:3, 3]
    if np.linalg.norm(rvec) < 1e-12 and np.linalg.norm(t) < 1e-9:
        return []
    n = 1
    while n <= 1000:
        steps = []
        for i in range(1, n + 1):
            s = i / n
            Ms = np.eye(4)
            Ms[:3, :3], _ = cv2.Rodrigues(rvec * s)
            Ms[:3, 3] = t * s
            steps.append(b.copy() if i == n else a @ p @ Ms @ np.linalg.inv(p))
        if all(_step_ok(x, y, max_mm, max_deg) for x, y in zip([a] + steps, steps)):
            return steps
        n += 1
    raise ValueError("나눠도 제한을 맞출 수 없습니다")


def check_targets(targets: Sequence[np.ndarray], z_floor: float, max_reach: float,
                  min_reach: float = 0.0) -> List[Tuple[int, str]]:
    """min_reach: 베이스 축에 너무 가까우면 컨트롤러가 특이점으로 거부한다(11-17 실물, 151mm 거부)."""
    problems = []
    for i, T in enumerate(targets):
        x, y, z = T[:3, 3]
        r = math.hypot(x, y)
        if z < z_floor:
            problems.append((i, f"플랜지 높이 {z:.0f}mm < 하한 {z_floor:.0f}mm"))
        elif r > max_reach:
            problems.append((i, f"수평 거리 {r:.0f}mm > {max_reach:.0f}mm"))
        elif r < min_reach:
            problems.append((i, f"수평 거리 {r:.0f}mm < {min_reach:.0f}mm (베이스 가까이 특이점)"))
    return problems


@dataclass
class Planned:
    wanted: View                 # 원래 계획한 자세
    view: Optional[View]         # 범위에 맞춰 기울기를 줄인 자세 (못 맞추면 None)
    T: Optional[np.ndarray]      # 플랜지 목표 자세
    note: str = ""


def plan_views(start: np.ndarray, depth: float, views: Sequence[View], z_floor: float, max_reach: float,
               min_reach: float, min_tilt: float = 8.0, tilt_step: float = 2.0) -> List[Planned]:
    """자세마다 범위(높이 하한, 수평 거리 min~max)를 벗어나면 기울기를 tilt_step씩 줄여 맞춘다.
    11-17 실물: 이 높이에서 수평 반경 약 200–470mm 밖은 컨트롤러가 특이점으로 거부했다."""
    out = []
    for view in views:
        tilt, last = view.tilt, None
        while True:
            v = replace(view, tilt=tilt)
            T = view_pose(start, depth, v)
            problems = check_targets([T], z_floor, max_reach, min_reach)
            if not problems:
                note = "" if tilt == view.tilt else f"기울기 {view.tilt:g}→{tilt:g}°"
                out.append(Planned(view, v, T, note))
                break
            last = problems[0][1]
            if tilt <= min_tilt or tilt <= 0:
                out.append(Planned(view, None, None, last))
                break
            tilt = max(min_tilt, tilt - tilt_step)
    return out


def route(a: np.ndarray, b: np.ndarray, via: np.ndarray, depth: float, ok: Callable[[np.ndarray], bool],
          max_mm: float, max_deg: float) -> Optional[List[np.ndarray]]:
    """a→b 중간 자세가 모두 ok면 바로, 아니면 via를 거쳐서. 둘 다 안 되면 None."""
    direct = interpolate(a, b, depth, max_mm, max_deg)
    if all(ok(s) for s in direct):
        return direct
    detour = interpolate(a, via, depth, max_mm, max_deg) + interpolate(via, b, depth, max_mm, max_deg)
    if all(ok(s) for s in detour):
        return detour
    return None


def _to_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def _motions(samples):
    """AX = XB 꼴의 상대 운동 쌍. T_bf_i·X·T_cb_i가 일정하므로 A = T_bf_j⁻¹·T_bf_i, B = T_cb_j·T_cb_i⁻¹."""
    pairs = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            A = np.linalg.inv(samples[j][0]) @ samples[i][0]
            B = samples[j][1] @ np.linalg.inv(samples[i][1])
            if np.linalg.norm(cv2.Rodrigues(A[:3, :3])[0]) > math.radians(2):  # 회전이 거의 없는 쌍은 정보가 적다
                pairs.append((A, B))
    if len(pairs) < 2:
        raise ValueError("회전이 서로 다른 자세가 부족합니다")
    return pairs


def _translation(pairs, R) -> np.ndarray:
    C = np.vstack([A[:3, :3] - np.eye(3) for A, _ in pairs])
    d = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in pairs])
    return np.linalg.lstsq(C, d, rcond=None)[0]


def _park(pairs) -> np.ndarray:
    """Park & Martin 1994: 회전 벡터 alpha = R·beta 를 최소제곱(Procrustes)으로."""
    H = sum(np.outer(cv2.Rodrigues(B[:3, :3])[0].ravel(), cv2.Rodrigues(A[:3, :3])[0].ravel()) for A, B in pairs)
    U, _, Vt = np.linalg.svd(H)
    return Vt.T @ np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)]) @ U.T


def _andreff(pairs) -> np.ndarray:
    """Andreff 2001: (I⊗RA − RBᵀ⊗I)·vec(R) = 0 의 영공간."""
    K = np.vstack([np.kron(np.eye(3), A[:3, :3]) - np.kron(B[:3, :3].T, np.eye(3)) for A, B in pairs])
    v = np.linalg.svd(K)[2][-1]
    M = v.reshape(3, 3, order="F")
    if np.linalg.det(M) < 0:
        M = -M
    return _to_so3(M)


METHODS = {"park": _park, "andreff": _andreff}


def board_in_base(samples, X) -> List[np.ndarray]:
    return [T_bf @ X @ T_cb for T_bf, T_cb in samples]


def spread(boards: Sequence[np.ndarray]) -> Tuple[float, float]:
    """보정판 위치의 RMS 흩어짐(mm)과 평균 회전에서의 최대 벗어남(deg)."""
    pts = np.array([B[:3, 3] for B in boards])
    rms = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))
    U, _, Vt = np.linalg.svd(sum(B[:3, :3] for B in boards))
    Rm = U @ Vt
    worst = 0.0
    for B in boards:
        c = (np.trace(Rm.T @ B[:3, :3]) - 1) / 2
        worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return rms, worst


def solve(samples: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Dict:
    """samples: (T_base_flange, T_cam_board) 목록. 방법마다 X와 흩어짐을 구하고 가장 작은 것을 best로."""
    if len(samples) < 3:
        raise ValueError("자세가 3개 이상 필요합니다")
    pairs = _motions(samples)
    methods = {}
    for name, rotation in METHODS.items():
        R = rotation(pairs)
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = R, _translation(pairs, R)
        if not np.all(np.isfinite(X)):
            continue
        mm, deg = spread(board_in_base(samples, X))
        methods[name] = {"X": X, "spread_mm": mm, "spread_deg": deg}
    if not methods:
        raise ValueError("모든 방법이 실패했습니다")
    return {"methods": methods, "best": min(methods, key=lambda k: methods[k]["spread_mm"])}


# ---------------- 카메라가 6축 하우징에 달린 경우 ----------------

def rotz_T(deg: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rz(math.radians(deg))
    return T


def wrist_T(T_flange: np.ndarray, q6_deg: float, sign: int) -> np.ndarray:
    """6축 하우징(카메라 브래킷)에 고정된 좌표. 6축 회전축이 플랜지 Z축이므로 6축 각도만큼 되돌린다.
    sign: 플랜지를 자기 Z축으로 +θ 돌릴 때 6축 각도가 +θ면 1, −θ면 −1."""
    return T_flange @ rotz_T(-sign * q6_deg)


MOUNTS = {"flange": None, "wrist+": 1, "wrist-": -1}


def hand_samples(records, mount: str):
    """records: (T_base_flange, q6_deg, T_cam_board) → solve()에 넣을 (T_base_hand, T_cam_board)."""
    sign = MOUNTS[mount]
    return [(T_bf if sign is None else wrist_T(T_bf, q6, sign), T_cb) for T_bf, q6, T_cb in records]


def solve_mount(records, mounts: Sequence[str] = tuple(MOUNTS)) -> Dict:
    """장착 방식마다 풀고 흩어짐이 가장 작은 것을 고른다. 실패한 방식은 results에서 빠진다."""
    results = {}
    for mount in mounts:
        try:
            results[mount] = solve(hand_samples(records, mount))
        except ValueError:
            pass
    if not results:
        raise ValueError("모든 장착 방식에서 풀지 못했습니다")

    def spread_of(m):
        r = results[m]
        return r["methods"][r["best"]]["spread_mm"]
    return {"mount": min(results, key=spread_of), "results": results}
