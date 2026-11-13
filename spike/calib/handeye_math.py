"""핸드-아이 캘리브레이션 계산 (로봇·카메라 없이 시험 가능한 부분).

- 회전: HCR-3A의 rx, ry, rz [deg]는 R = Rz·Ry·Rx (2026-11-12 실측).
- 위치: API 상태와 move_linear 모두 플랜지 기준 (이전 프로젝트 설계 5번, 실물에서 다시 확인할 것).
- 자세 계획: 플랜지 Z축 위, 보정판 깊이(D)에 있는 점을 회전 중심으로 돌린다. 이 점은 플랜지 좌표로
  고정이므로 카메라를 어떻게 달았든 화면의 같은 자리에 남는다 → 보정판이 계속 보인다.
- 풀이: AX=XB (eye-in-hand), Park·Andreff 방식. OpenCV 5.0 파이썬 패키지에는 calibrateHandEye가 없다. 결과 X = 플랜지 좌표로 본 카메라 자세 (T_base_cam = T_base_flange · X).
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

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
    """원을 따라 도는 순서로 16개. 기울기 8–28°, 화면 회전 ±30°, 거리 0–80mm 가까이."""
    ring = [View(d, 20.0, 20.0 if i % 2 == 0 else -20.0, 0.0 if i % 2 == 0 else 40.0)
            for i, d in enumerate(range(0, 360, 45))]
    wide = [View(22.5 + 90 * k, 28.0, -10.0 if k % 2 == 0 else 10.0, 20.0) for k in range(4)]
    spins = [View(0.0, 0.0, 30.0, 60.0), View(0.0, 0.0, -30.0, 60.0),
             View(90.0, 8.0, 0.0, 80.0), View(200.0, 15.0, 30.0, 30.0)]
    return ring + wide + spins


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


def check_targets(targets: Sequence[np.ndarray], z_floor: float, max_reach: float) -> List[Tuple[int, str]]:
    problems = []
    for i, T in enumerate(targets):
        x, y, z = T[:3, 3]
        if z < z_floor:
            problems.append((i, f"플랜지 높이 {z:.0f}mm < 하한 {z_floor:.0f}mm"))
        elif math.hypot(x, y) > max_reach:
            problems.append((i, f"수평 거리 {math.hypot(x, y):.0f}mm > {max_reach:.0f}mm"))
    return problems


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
