"""HCR-3A 순·역기구학과 경로 검사(로봇 연결 없음).

치수: CAD(Body HCR3A R00 3D.stp, 2019 PTC) 조립품 관절 위치 → UR형 DH. d6만 실물로 맞춤.
검증(11-25): 실물 6자세 + 손눈 보정 56쌍(기울기 최대 28°) 플랜지 위치 0.5mm 안, 관절 원점 0.
컨트롤러가 'singular points'로 거부한 자세 4개는 모두 역기구학 해가 없었다 → 움직이기 전에 검사.
"""
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

# (a, alpha, d) mm·rad, 표준 DH
DH = ((0.0, math.pi / 2, 139.6), (-201.0, 0.0, 0.0), (-281.5, 0.0, 0.0),
      (0.0, math.pi / 2, 148.6), (0.0, -math.pi / 2, 147.5), (0.0, 0.0, 152.5))
HOME_JOINT = [6.7873, -62.0631, -63.1912, -144.7374, 89.9983, 27.4338]
ELBOW_MARGIN = 5.0          # |3축| 이 안이면 팔 펴짐(특이점). 11-25: −9.5°까지 감
J3_LIMIT = 160.0            # 사양서: J3 ±160°
MAX_JOINT_STEP = 30.0       # safety.py 관절 이동(move_joint) 한 번 제한
LINEAR_JOINT_STEP = 90.0    # 직선 경로 한 걸음(≤80mm) 사이 관절 변화 한계: 해가 뒤집히는 것(약 180°)을 잡는다.
                            # 11-25 실물: 병 통 수평 이동 65mm 한 걸음에 3축 36° 바뀌어도 문제없이 감
ROT_WEIGHT = 100.0          # 역기구학 오차에서 회전 1 rad = 100 mm로 침


def _dh(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def link_frames(q_deg: Sequence[float]) -> List[np.ndarray]:
    """베이스(단위행렬)와 1…6축 뒤 좌표계 7개. 마지막 = 플랜지."""
    T = np.eye(4)
    out = [T.copy()]
    for (a, alpha, d), q in zip(DH, q_deg):
        T = T @ _dh(a, alpha, d, math.radians(q))
        out.append(T.copy())
    return out


def fk(q_deg: Sequence[float]) -> np.ndarray:
    return link_frames(q_deg)[-1]


def _error(T: np.ndarray, q: np.ndarray) -> np.ndarray:
    A = fk(q)
    E = A[:3, :3].T @ T[:3, :3]
    w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2.0
    return np.concatenate([A[:3, 3] - T[:3, 3], A[:3, :3] @ w * -ROT_WEIGHT])


def ik(T: np.ndarray, q_near: Sequence[float], tol_mm: float = 0.5) -> Optional[np.ndarray]:
    """q_near에서 시작하는 감쇠 최소제곱 수치 풀이. 위치 tol_mm·회전 0.5° 안에 못 들면 None(닿지 않음)."""
    q = np.array(q_near, float)
    lam = 0.5
    for _ in range(200):
        r = _error(T, q)
        J = np.empty((6, 6))
        for k in range(6):
            qp = q.copy()
            qp[k] += 1e-4
            J[:, k] = (_error(T, qp) - r) / 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), -r)
        dq = np.clip(dq, -5.0, 5.0)
        q += dq
        if np.linalg.norm(dq) < 1e-7:
            break
    A = fk(q)
    R = A[:3, :3].T @ T[:3, :3]
    rot = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    if np.linalg.norm(A[:3, 3] - T[:3, 3]) > tol_mm or rot > 0.5:
        return None
    return q


def check_poses(poses: Sequence[np.ndarray], q_start: Sequence[float],
                max_step: float = MAX_JOINT_STEP) -> Tuple[List[str], List[np.ndarray]]:
    """자세마다 이전 해에서 이어 풀어 문제를 모은다. 반환 (문제 문구, 풀린 관절 해).
    max_step: 이웃 자세 사이 관절 변화 한계(관절 이동은 MAX_JOINT_STEP, 직선 경로는 LINEAR_JOINT_STEP)."""
    problems, sols = [], []
    q_prev = np.array(q_start, float)
    for k, T in enumerate(poses, 1):
        q = ik(T, q_prev)
        if q is None:
            p = T[:3, 3]
            problems.append(f"{k}번째 자세 ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}): 닿지 않음")
            continue
        if abs(q[2]) < ELBOW_MARGIN:
            problems.append(f"{k}번째 자세: 팔꿈치 펴짐(3축 {q[2]:.1f}°)")
        if abs(q[2]) > J3_LIMIT:
            problems.append(f"{k}번째 자세: 3축 범위 밖({q[2]:.1f}°)")
        jump = np.abs(q - q_prev)
        j = int(np.argmax(jump))
        if jump[j] > max_step:
            problems.append(f"{k}번째 자세: 관절 {j + 1}축 {jump[j]:.0f}° 한 번에 움직임")
        sols.append(q)
        q_prev = q
    return problems, sols
