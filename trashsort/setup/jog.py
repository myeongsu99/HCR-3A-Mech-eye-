"""조그 한 번: 누를 때마다 정해진 간격만큼의 목표와, 보내기 전 검사(로봇 없이 계산)."""
import math
from typing import List

import numpy as np

from ..core import geometry as hm
from ..core import kin
from ..core.cell import MIN_REACH, Z_FLOOR

LINEAR_STEPS = (1.0, 10.0, 50.0)     # mm
ROT_STEPS = (1.0, 5.0)               # deg (Rz)
JOINT_STEPS = (1.0, 5.0)             # deg
AXES = ("x", "y", "z", "rz")


def step_ok(kind: str, axis, step: float) -> bool:
    try:
        step = abs(float(step))
    except (TypeError, ValueError):
        return False
    if kind == "linear" and axis in ("x", "y", "z"):
        return step in LINEAR_STEPS
    if kind == "linear" and axis == "rz":
        return step in ROT_STEPS
    if kind == "joint" and isinstance(axis, int) and 0 <= axis <= 5:
        return step in JOINT_STEPS
    return False


def linear_target(state, axis: str, step: float) -> np.ndarray:
    """x·y·z: 베이스 좌표로 평행 이동. rz: 플랜지 자리에서 베이스 수직축 둘레로 회전(도구가 아래를 보면 도구 축 회전)."""
    T = hm.pose_to_T(state.position, state.orientation)
    if axis == "rz":
        T[:3, :3] = hm.rotz_T(step)[:3, :3] @ T[:3, :3]
    else:
        T[AXES.index(axis), 3] += step
    return T


def joint_target(state, joint: int, step: float) -> List[float]:
    q = [float(v) for v in state.joint]
    q[joint] += step
    return q


def linear_problems(model, state, T) -> List[str]:
    x, y, z = T[:3, 3]
    problems = []
    if z < Z_FLOOR:
        problems.append(f"바닥 높이 제한 {Z_FLOOR:.0f}mm 아래로 갑니다(플랜지 {z:.0f}mm)")
    r = math.hypot(x, y)
    if r < MIN_REACH:
        problems.append(f"베이스 축에서 반경 {r:.0f}mm < {MIN_REACH:.0f}mm (특이점)")
    kin_problems, _ = kin.check_poses(model, [T], state.joint, kin.LINEAR_JOINT_STEP)
    return problems + [p.split(": ", 1)[-1] for p in kin_problems]


def joint_problems(model, q) -> List[str]:
    problems = []
    z = kin.fk(model, q)[2, 3]
    if z < Z_FLOOR:
        problems.append(f"바닥 높이 제한 {Z_FLOOR:.0f}mm 아래로 갑니다(플랜지 {z:.0f}mm)")
    if abs(q[2]) > model.j3_limit:
        problems.append(f"3축 {q[2]:.0f}°가 범위 ±{model.j3_limit:.0f}° 밖입니다")
    return problems
