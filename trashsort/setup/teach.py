"""가르치기 계산(로봇 없이): 도구 끝 ↔ 플랜지, 홈 검사, 담는 통 경로 검사, 집는 통 네 모서리, 작업대 높이."""
import math
from typing import Dict, List, Sequence

import numpy as np

from ..core import cell, vision
from ..core import geometry as hm
from ..core import grasp_plan as gp

CAMERA_TILT_MAX = 30.0       # 홈: 카메라 광축이 수직 아래에서 이 각도 안
CORNER_DEPTH_TOL = 15.0      # 클릭한 모서리의 뎁스 점이 작업대 면에서 이보다 멀면(벽·물건) 평면 교점을 쓴다


def tool_tip(pos, ori, c: cell.PickConfig) -> np.ndarray:
    """플랜지 자세 → 도구 끝(두 손가락 가운데). vision.pointing_pose의 반대(도구가 아래를 볼 때)."""
    shift = hm.euler_to_R(*ori) @ [c.tip_offset[0], c.tip_offset[1], 0.0]
    return np.array([pos[0] + shift[0], pos[1] + shift[1], pos[2] - c.tool_len])


def home_problems(model, state, mount) -> List[str]:
    if mount is None:
        return ["손눈 보정을 먼저 저장하세요"]
    x, y, z = state.position
    problems = []
    r = math.hypot(x, y)
    if not cell.MIN_REACH <= r <= cell.SAFE_MAX_REACH:
        problems.append(f"베이스에서 반경 {r:.0f}mm — {cell.MIN_REACH:.0f}–{cell.SAFE_MAX_REACH:.0f}mm 안에 두세요")
    if z < cell.Z_FLOOR:
        problems.append(f"플랜지 높이 {z:.0f}mm < 하한 {cell.Z_FLOOR:.0f}mm")
    T_cam = vision.camera_T(state.position, state.orientation, state.joint[5], mount)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -T_cam[2, 2]))))
    if tilt > CAMERA_TILT_MAX:
        problems.append(f"카메라가 수직에서 {tilt:.0f}° 기울어 있습니다({CAMERA_TILT_MAX:.0f}° 안으로)")
    return problems


def bin_problems(model, home, home_joint, cls: str, b: cell.Bin, c: cell.PickConfig, mount) -> List[str]:
    """홈 아래 가상 물건을 이 통에 넣는 사이클(운영과 같은 경로: 먼 통 규칙·확인 자세 포함)의 경로 검사."""
    home_T = hm.pose_to_T(*home)
    g = gp.Grasp(det=-1, cls=cls, center=np.array([home[0][0], home[0][1], 20.0]), yaw=0.0, open_w=60.0)
    _, problems = cell.pick_sequence(g, home_T, {cls: b}, c, 40.0, mount, home_joint[5], model, q_start=home_joint)
    return problems


def _corner_point(u, v, depth, K, T_cam, z_plane):
    d = vision.depth_at(depth, int(round(u)), int(round(v)))
    if d is not None:
        p = T_cam[:3, :3] @ vision.pixel_to_cam(u, v, d, K) + T_cam[:3, 3]
        if abs(p[2] - z_plane) <= CORNER_DEPTH_TOL:
            return p
    ray = T_cam[:3, :3] @ vision.pixel_to_cam(u, v, 1.0, K)
    t = (z_plane - T_cam[2, 3]) / ray[2]
    return T_cam[:3, 3] + ray * t


def source_bin_from_corners(px: Sequence[Sequence[float]], depth, K, T_cam, table_z: float) -> Dict[str, float]:
    """사진에서 클릭한 집는 통 안쪽 바닥 네 모서리(순서대로) → 중심·각도·가로(변 01·23)·세로(변 12·30)."""
    if len(px) != 4:
        raise ValueError("모서리 네 개를 순서대로 클릭하세요")
    P = [_corner_point(u, v, depth, np.asarray(K, float), T_cam, table_z)[:2] for u, v in px]
    w = (np.linalg.norm(P[1] - P[0]) + np.linalg.norm(P[2] - P[3])) / 2
    l = (np.linalg.norm(P[2] - P[1]) + np.linalg.norm(P[3] - P[0])) / 2
    e = (P[1] - P[0]) + (P[2] - P[3])
    deg = math.degrees(math.atan2(e[1], e[0]))
    if deg > 90:
        deg -= 180
    elif deg < -90:
        deg += 180
    cx, cy = np.mean(P, axis=0)
    return {"x": round(float(cx), 1), "y": round(float(cy), 1), "deg": round(deg, 1),
            "w": round(float(w), 1), "l": round(float(l), 1)}


def table_z(depth, K, T_cam) -> float:
    """사진 가운데 둘레의 작업대 높이(베이스 z, mm)."""
    P = vision.depth_to_base(depth, np.asarray(K, float), T_cam)
    pts = P[np.isfinite(P[..., 2])][::7]
    n, d = vision.fit_table(pts)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    return float(-(d + n[0] * cx + n[1] * cy) / n[2])


def photo_outline(K, size, T_cam, z: float) -> List[List[float]]:
    """사진 네 모서리가 작업대 면(z)에 닿는 점(3D 그림용)."""
    w, h = size
    out = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        ray = T_cam[:3, :3] @ vision.pixel_to_cam(u, v, 1.0, np.asarray(K, float))
        if ray[2] >= -1e-6:
            return []
        out.append((T_cam[:3, 3] + ray * (z - T_cam[2, 3]) / ray[2]).tolist())
    return out
