"""사이클 시간 모델: 이동 한 번 = A + B·거리 + C·회전. 상수는 HCR-3A 실측(속도 20%) 기록에 맞춘 값
(python -m trashsort.tools.fit_motion_time spike/robot/logs 출력)."""
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..core import geometry as hm

A_SEC = 1.2865           # 명령마다(도착 확인·흔들림 가라앉음 포함)
B_SEC_PER_MM = 0.086232
C_SEC_PER_DEG = 0.0        # 회전은 시간에 영향 없음(실측)
STOP_SEC = 0.73          # 한 사이클의 이동 외 정지 시간(실측 평균, 그리퍼는 가짜 그리퍼 기다림 = 가정값)
ERROR_PCT = 7            # 실측 사이클 9개와 비교한 가장 큰 오차(%)
ANALYSIS_SEC = 15.0      # 홈 사진 분석(이 PC 실측 13–22초)


def pose_gap(T0: np.ndarray, T1: np.ndarray) -> Tuple[float, float]:
    """두 플랜지 자세 사이 거리(mm)와 회전각(°)."""
    mm = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    c = (np.trace(T0[:3, :3].T @ T1[:3, :3]) - 1) / 2
    return mm, math.degrees(math.acos(max(-1.0, min(1.0, c))))


def move_time(T0: np.ndarray, T1: np.ndarray) -> float:
    mm, deg = pose_gap(T0, T1)
    return A_SEC + B_SEC_PER_MM * mm + C_SEC_PER_DEG * deg


def targets_time(targets: Sequence[Tuple[Sequence[float], Sequence[float]]], start_T: np.ndarray) -> float:
    """(위치, 방향) 목표들을 차례로 보낼 때 이동 시간 합."""
    total, prev = 0.0, start_T
    for pos, ori in targets:
        T = hm.pose_to_T(pos, ori)
        total += move_time(prev, T)
        prev = T
    return total


def route_time(steps, start_T: np.ndarray) -> float:
    """운영 사이클 단계(Step)들의 이동 시간 합. 자세 하나 = move_linear 하나."""
    total, prev = 0.0, start_T
    for st in steps:
        if st.kind != "move":
            continue
        for T in st.poses:
            total += move_time(prev, T)
            prev = T
    return total


def estimate(routes: Dict[str, list], home_T: np.ndarray) -> dict:
    per_move = {cls: route_time(steps, home_T) for cls, steps in routes.items()}
    per_bin = {cls: m + STOP_SEC + ANALYSIS_SEC for cls, m in per_move.items()}
    mean_move = sum(per_move.values()) / len(per_move) if per_move else 0.0
    mean = mean_move + STOP_SEC + ANALYSIS_SEC
    return {"per_bin": per_bin, "mean": mean, "per_hour": round(3600 / mean) if mean > 0 else 0,
            "move": mean_move, "stop": STOP_SEC, "analysis": ANALYSIS_SEC, "error_pct": ERROR_PCT}
