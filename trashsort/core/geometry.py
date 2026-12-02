"""자세·회전 계산. 회전은 R = Rz·Ry·Rx(deg), 위치 mm. 자세는 플랜지 기준.

카메라가 6축 하우징에 달린 경우 손 좌표 = wrist_T(플랜지, q6, sign).
"""
import math
from typing import List, Sequence, Tuple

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


def rotz_T(deg: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rz(math.radians(deg))
    return T


def wrist_T(T_flange: np.ndarray, q6_deg: float, sign: int) -> np.ndarray:
    """6축 하우징에 고정된 좌표. 6축 회전축이 플랜지 Z축이므로 6축 각도만큼 되돌린다.
    sign: 플랜지를 자기 Z축으로 +θ 돌릴 때 6축 각도가 +θ면 1, −θ면 −1."""
    return T_flange @ rotz_T(-sign * q6_deg)


MOUNTS = {"flange": None, "wrist+": 1, "wrist-": -1}
