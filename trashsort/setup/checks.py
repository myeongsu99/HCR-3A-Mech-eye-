"""6단계 확인 계산(로봇 없이): a 홈 사진 겹쳐 그리기, b 보정판 모서리 가리키기, c 담는 통 공중 돌기."""
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core import cell, vision
from ..core import geometry as hm
from ..core import grasp_plan as gp
from . import board

POINT_HOVER = 50.0       # 확인 b: 도구 끝이 보정판 모서리 위 이만큼
POINT_PASS_MM = 3.0      # 확인 b 합격: 자로 잰 어긋남
VISIT_AIR = 100.0        # 확인 c: 운영 경로를 이만큼 위로(공중 연습)


def source_corners(sb: dict, z: float) -> List[np.ndarray]:
    a = math.radians(sb["deg"])
    ex, ey = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array([sb["x"], sb["y"]])
    pts = [c - ex * sb["w"] / 2 - ey * sb["l"] / 2, c + ex * sb["w"] / 2 - ey * sb["l"] / 2,
           c + ex * sb["w"] / 2 + ey * sb["l"] / 2, c - ex * sb["w"] / 2 + ey * sb["l"] / 2]
    return [np.array([p[0], p[1], z]) for p in pts]


def overlay(shot, K, T_cam, workspace: dict) -> Tuple[np.ndarray, Dict[str, int]]:
    """확인 a: 홈 사진(검출·잡을 자리가 그려진 것) 위에 집는 통 테두리. 요약 = 종류별 찾은 개수 + 잡을 자리 수."""
    img = shot.view.copy()
    sb, table = workspace.get("source_bin"), workspace.get("table", {})
    if sb:
        px = [vision.project(p, K, T_cam) for p in source_corners(sb, table.get("z", -13.0))]
        cv2.polylines(img, [np.round(px).astype(np.int32)], True, (0, 140, 255), 3)
    counts: Dict[str, int] = {}
    for cls, _ in shot.objects:
        counts[cls] = counts.get(cls, 0) + 1
    counts["잡을 자리"] = len(shot.grasps)
    return img, counts


def board_origin(frame, spec, K, T_cam, dist=None) -> Optional[np.ndarray]:
    """확인 b 목표점: 사진에서 찾은 보정판 원점 모서리의 베이스 좌표. 못 찾으면 None."""
    d = board.detect(frame.rgb, spec, K, dist)
    if "T_cam_board" not in d:
        return None
    return (T_cam @ d["T_cam_board"])[:3, 3]


def point_pose(origin, home_ori, c: cell.PickConfig):
    """도구 끝이 origin 바로 위 POINT_HOVER에 오는 플랜지 자세(도구 수직, rz = 홈)."""
    return vision.pointing_pose(origin, c.tool_len + POINT_HOVER, home_ori[2], c.tip_offset)


def visit_steps(cls: str, bins: Dict[str, cell.Bin], source_bin: dict, table_z: float, home, c: cell.PickConfig,
                mount, home_joint, model):
    """확인 c 한 통: 집는 통 가운데의 가상 물건을 그 통에 넣는 운영 경로(공중 연습 높이, 확인 자세 없음)의 이동만.
    → (Step 목록, 경로 문제)."""
    cv = cell.PickConfig(**{**c.__dict__, "air": VISIT_AIR, "check_drop": False})
    g = gp.Grasp(det=-1, cls=cls, center=np.array([source_bin["x"], source_bin["y"], table_z + 30.0]), yaw=0.0,
                 open_w=60.0)
    steps, problems = cell.pick_sequence(g, hm.pose_to_T(*home), bins, cv, table_z + 60.0, mount, home_joint[5],
                                         model, q_start=home_joint)
    return [s for s in steps if s.kind == "move"], problems

