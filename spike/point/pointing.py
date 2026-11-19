"""클릭하면 가리키기: 픽셀 → 카메라 3D → 베이스 좌표 → 플랜지 목표 (로봇·카메라 없이 시험 가능한 부분).

- 뎁스 맵은 2D 영상과 같은 카메라 좌표다(NANO-GL: depth와 texture 내부 파라미터가 같고 depth_to_texture가 단위 행렬, 11-17 확인).
- 카메라는 6축 하우징에 달려 있다: T_base_cam = T_base_flange · Rz(−sign·q6) · X (spike/calib/hand_eye_result.json).
- 가리키기: 플랜지가 똑바로 아래(rx 180, ry 0)를 보고, 플랜지 중심축이 목표점을 지나도록 목표 위 hover mm에 선다.
"""
import json
import math
import os
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib"))
import handeye_math as hm  # noqa: E402


def load_hand_eye(path: str) -> Tuple[np.ndarray, Optional[int]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return np.array(data["hand_to_camera"]["matrix"], np.float64), data.get("q6_sign")


def depth_at(depth: np.ndarray, u: int, v: int, r: int = 3, min_valid: int = 5) -> Optional[float]:
    """(u, v) 둘레 (2r+1)² 창에서 유효한 뎁스의 중앙값(mm). 유효한 점이 min_valid개 미만이면 None."""
    h, w = depth.shape
    win = depth[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)]
    vals = win[np.isfinite(win) & (win > 0)]
    return float(np.median(vals)) if vals.size >= min_valid else None


def pixel_to_cam(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


def cam_to_base(p_cam: Sequence[float], T_flange: np.ndarray, q6: float, X: np.ndarray,
                sign: Optional[int]) -> np.ndarray:
    hand = T_flange if sign is None else hm.wrist_T(T_flange, q6, sign)
    return (hand @ X @ np.append(np.asarray(p_cam, np.float64), 1.0))[:3]


MIN_CLEARANCE = 20.0   # 그리퍼 끝과 목표 사이 최소 간격(mm). 뎁스·캘리브레이션 오차(약 1–2mm)와 처짐 여유


def flange_hover(tip: float, clearance: float) -> float:
    """플랜지 끝면을 목표 위 몇 mm에 둘지 = 그리퍼 길이(플랜지 끝면 → 손가락 끝) + 끝과 목표 사이 간격."""
    if tip < 0:
        raise ValueError("그리퍼 길이는 0 이상이어야 합니다")
    if clearance < MIN_CLEARANCE:
        raise ValueError(f"그리퍼 끝 간격은 {MIN_CLEARANCE:g}mm 이상이어야 합니다")
    return tip + clearance


# 그리퍼 끝(두 손가락 가운데)이 플랜지 축에서 벗어난 정도(플랜지 좌표 x, y mm).
# 11-17 관찰: 홈 rz −110.65°에서 보정판 코너 여러 곳 모두 플랜지를 화면 오른쪽(베이스 −Y)으로 5mm 더 보내야 맞았다
# = 끝이 축보다 베이스 +Y로 5mm → 플랜지 좌표로 바꾼 값. 원인이 그리퍼가 아니라 카메라 쪽이면 rz를 돌렸을 때 틀려진다.
TIP_OFFSET = tuple(float(v) for v in np.round((hm.euler_to_R(180.0, 0.0, -110.65).T @ [0.0, 5.0, 0.0])[:2], 2))


def pointing_pose(target: Sequence[float], hover: float, rz: float,
                  offset: Sequence[float] = (0.0, 0.0)) -> Tuple[List[float], List[float]]:
    """플랜지가 똑바로 아래를 보고, 그리퍼 끝(플랜지 좌표 offset)이 목표 바로 위에 오는 플랜지 자세."""
    ori = [180.0, 0.0, float(rz)]
    shift = hm.euler_to_R(*ori) @ [offset[0], offset[1], 0.0]
    pos = [float(target[0] - shift[0]), float(target[1] - shift[1]), float(target[2]) + hover]
    return pos, ori


def check_pointing(pos: Sequence[float], z_floor: float, min_reach: float, max_reach: float,
                   home: Sequence[float], max_travel: float) -> List[str]:
    problems = []
    r = math.hypot(pos[0], pos[1])
    if r < min_reach:
        problems.append(f"베이스에서 {r:.0f}mm < {min_reach:.0f}mm (특이점)")
    if r > max_reach:
        problems.append(f"베이스에서 {r:.0f}mm > {max_reach:.0f}mm (특이점)")
    if pos[2] < z_floor:
        problems.append(f"플랜지 높이 {pos[2]:.0f}mm < 하한 {z_floor:.0f}mm")
    travel = math.dist(pos, home)
    if travel > max_travel:
        problems.append(f"홈에서 {travel:.0f}mm > {max_travel:.0f}mm")
    return problems
