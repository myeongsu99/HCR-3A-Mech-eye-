"""집어서 종류별 통에 넣는 한 사이클: 경로(단계), 통, 확인 자세, 촬영 결과, 치움 판정, 셀 동작 묶음.

한 사이클: 홈에서 찍기 → 잡을 자리 → 접근 높이 → 벌리기 → 하강 → 닫기 → 이동 높이로 상승
→ 종류별 통 위 → 내려가 벌리기 → 통 위로 → 확인 자세(카메라가 통 바로 위) 찍기 → 홈.
공중 연습(air > 0): 홈 말고 모든 자세를 air mm 위에서 같은 경로로. 잡는 높이까지 내려가는 실제 모드는 진짜 그리퍼가 있을 때만.
"""
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from ..drivers.base import RobotModel
from ..drivers.hcr3a import HCR3A_MODEL
from . import geometry as hm
from . import grasp_plan as gp
from . import kin, motion, vision

Z_FLOOR = 80.0          # 플랜지 높이 하한(mm, 베이스 좌표)
MAX_TRAVEL = 400.0      # 홈에서 목표까지 최대 거리(mm)
AT_HOME_MM = 2.0
MIN_REACH = 200.0       # 플랜지 수평 거리(베이스 축에서) 하한: 이보다 가까우면 특이점
SAFE_MAX_REACH = 440.0  # 이보다 먼 통은 놓는 높이에서 수평으로 들어간다

HOME_Q6 = 27.43                      # 홈(11-19)에서 6축 각도. 실행 중에는 홈에서 읽은 값을 쓴다
J1_LATERAL = 148.7                   # 도구가 아래를 볼 때 플랜지가 1축 방향선에서 옆으로 비켜 있는 거리(mm).
                                     # 손눈 보정 기록의 수직 자세 3개에서 반경·sin(1축 − 방위각) = 148.6–148.8


@dataclass
class PickConfig:
    tool_len: float = 130.0          # 플랜지 끝면 → 손가락 끝(가정: MS3008 + 기구 + 손가락 45mm)
    approach: float = 80.0           # 잡을 점 위 접근 높이(손가락 끝)
    transit_clear: float = 70.0      # 이동할 때 손가락 끝이 통 윗면·가장 높은 물건보다 이만큼 위
                                     # (잡은 물건이 손가락 끝 아래로 반지름만큼 약 30mm 매달림 + 여유 40)
    bin_top: float = 90.0            # 담는 통 윗면 베이스 z(작업대 −13 + 프린트한 통 높이 100 = 87)
    open_extra: float = 10.0         # 내려가기 전 벌림 = 계산한 벌림 + 이만큼
    air: float = 0.0                 # 공중 연습: 홈 말고 모든 손가락 끝 높이에 더함
    tip_offset: Sequence[float] = (0.0, 0.0)   # 손가락 가운데가 플랜지 축에서 벗어난 정도(플랜지 좌표)
    check_drop: bool = True          # 놓은 뒤 확인 자세에서 한 장 찍어 통 안을 본다
    check_height: float = 500.0      # 확인 자세: 카메라 → 담는 통 바닥(플랜지 z 약 387). 11-25 실물: 560(플랜지 z 447)은
                                     # 캔 통 (152, −326)에서 거부, z 390은 세 방향 모두 감. 바닥은 다 보이고 테두리 귀퉁이는 조금 잘림
    bin_floor: float = -10.0         # 담는 통 안쪽 바닥 베이스 z(작업대 −12 + 바닥 2)
    bin_half: float = 80.0           # 담는 통 안쪽 반폭(160 × 160, 베이스 x·y에 나란히 놓음)


@dataclass
class Bin:
    point: np.ndarray                # 손가락 끝을 벌릴 점(베이스 xyz)
    rz: float


FORCE = {"can": "strong", "plastic_bottle": "strong", "paper_cup": "gentle"}
AROUND_MARGIN = 40.0                 # 이동 경로는 베이스에서 MIN_REACH + 이만큼 밖으로(직선이 가까우면 둘레로)
# 11-25 실측(reach_test.py, 도구 수직): 플랜지 z 365에서 반경 약 460, z 265에서 560까지 감(570 거부, 3축 −10°).
# 닿는지는 CAD 치수 역기구학(spike/gui/kin.py)으로 판단. 먼 통(반경 SAFE_MAX_REACH 밖)은 경로 모양만 정한다:
# 플랜지 z FAR_Z_MAX 이하로, 안쪽 NEAR_R에서 내려간 뒤 수평으로.
FAR_Z_MAX = 265.0
NEAR_R = 420.0


def path_problems(poses, home, q_start=None, labels=None, model: RobotModel = HCR3A_MODEL) -> List[str]:
    """최소 반경·높이 하한·홈에서 거리(click_point와 같은 규칙) + 역기구학(닿는지·팔 펴짐·관절 점프).
    poses는 한 사이클의 이동 자세를 순서대로(관절 해를 이어서 푼다). labels가 있으면 문구 앞에 붙인다."""
    labels = labels or [""] * len(poses)
    problems = []
    for T, lab in zip(poses, labels):
        for p in vision.check_pointing(T[:3, 3], Z_FLOOR, MIN_REACH, math.inf, home, MAX_TRAVEL):
            problems.append(f"{lab}: {p}" if lab else p)
            break
    q_start = model.home_joint if q_start is None else q_start
    kin_problems, _ = kin.check_poses(model, poses, q_start, kin.LINEAR_JOINT_STEP)
    for p in kin_problems:
        k = int(p.split("번째", 1)[0]) - 1
        problems.append(f"{labels[k]}: {p}" if labels[k] else p)
    return problems


def outside_bins(grasps, bins: Dict[str, "Bin"], half: float):
    """잡을 점이 담는 통 자리(가운데 ± half, 베이스 xy) 안이면 뺀다. 홈 사진에 걸린 통 안 물건을 또 집지 않게."""
    return [g for g in grasps
            if not any(abs(g.center[0] - b.point[0]) <= half and abs(g.center[1] - b.point[1]) <= half
                       for b in bins.values())]


@dataclass
class Step:
    kind: str                        # "move" | "open" | "close"
    poses: List[np.ndarray]
    arg: object = None
    label: str = ""


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def estimate_j1(T: np.ndarray) -> float:
    """도구가 아래를 볼 때 1축 각도 ≈ 플랜지 방위각 + asin(J1_LATERAL / 반경). 팔이 베이스 축에서 옆으로 비켜 있어서."""
    x, y = T[0, 3], T[1, 3]
    return math.degrees(math.atan2(y, x) + math.asin(min(1.0, J1_LATERAL / math.hypot(x, y))))


def estimate_q6(T: np.ndarray, home_T: np.ndarray, q6_home: float, sign: int) -> float:
    """역기구학 없이 6축 각도 추정. 실측: rz + q6 − 1축 ≈ −90°(±4°)로 일정 = 6축 하우징(카메라) 방향은 1축만 따라감
    → Δq6 = sign·(Δ1축 − Δrz)."""
    def rz(M):
        return math.degrees(math.atan2(M[1, 0], M[0, 0]))
    return q6_home + sign * (_wrap(estimate_j1(T) - estimate_j1(home_T)) - _wrap(rz(T) - rz(home_T)))


def check_pose(b: Bin, home_T: np.ndarray, c: PickConfig, mount=None, q6_home: float = HOME_Q6,
               r_max: float = None) -> np.ndarray:
    """확인 자세(플랜지 T): 카메라 광축이 통 바닥 가운데를 지나고 카메라가 통 바닥에서 check_height 위.
    카메라는 플랜지 축에서 약 100mm 옆이라 플랜지를 그만큼 비켜 둔다. 방향은 홈과 같다.
    베이스에 너무 가깝거나 멀면 반경을 범위 안으로 잘라 둔다(가운데에서 조금 벗어나도 통은 화면 안)."""
    if mount is None:
        raise ValueError("확인 자세에는 카메라 장착(손눈 보정 결과)이 필요")
    X, sign = mount
    target = np.asarray(b.point[:2], float)
    cam_z = c.bin_floor + c.check_height
    T = home_T.copy()
    T[:3, 3] = [target[0], target[1], cam_z - 100.0]
    for _ in range(30):
        C = vision.hand_T(T, estimate_q6(T, home_T, q6_home, sign or 1), sign) @ X
        hit = C[:3, 3] + (c.bin_floor - C[2, 3]) / C[2, 2] * C[:3, 2]
        T[:2, 3] += target - hit[:2]
        T[2, 3] += cam_z - C[2, 3]
    r = float(np.hypot(*T[:2, 3]))
    r_ok = min(max(r, MIN_REACH + AROUND_MARGIN), SAFE_MAX_REACH - 10.0 if r_max is None else r_max)
    T[:2, 3] *= r_ok / r
    return T


def bin_contents(items, b: Bin, half: float) -> Dict[str, int]:
    """items: (종류, 베이스 xyz) → 통 안쪽(가운데 ± half) 종류별 개수."""
    out: Dict[str, int] = {}
    for cls, p in items:
        if abs(p[0] - b.point[0]) <= half and abs(p[1] - b.point[1]) <= half:
            out[cls] = out.get(cls, 0) + 1
    return out


def drop_verdict(cls: str, counts: Dict[str, int], before) -> str:
    """in: 그 종류가 늘었음(처음 보는 통이면 하나라도 있음). unchanged: 그대로(안 들어갔거나 가려짐). missing: 없음."""
    n = counts.get(cls, 0)
    if n == 0:
        return "missing"
    return "in" if before is None or n > before else "unchanged"


def check_mode(real: bool, gripper, virtual: bool = False) -> None:
    """잡는 높이까지 내려가는 것은 진짜 그리퍼, 또는 가상 그리퍼 운전(플랜지 비움 + 실물 여유 검사)일 때만."""
    if real and not virtual and not getattr(gripper, "real", False):
        raise ValueError("실제 모드(잡는 높이까지 하강)는 진짜 그리퍼가 있을 때만: 지금은 가짜 그리퍼")


def tool_T(p, rz: float, yaw: float, tilt: float, c: PickConfig) -> np.ndarray:
    """손가락 끝 가운데 p(베이스, +air)에 기울인 도구를 두는 플랜지 T. 플랜지 x = 닫는 방향(rz 쪽), z = 손가락 방향.
    rz가 yaw에서 180° 뒤집혔으면 플랜지 기준 기울기 부호도 뒤집는다(손가락 방향 a3는 그대로)."""
    t = tilt if math.cos(math.radians(rz - yaw)) > 0 else -tilt
    x, a3, _ = gp.tool_axes(rz, t)
    R = np.column_stack([x, np.cross(a3, x), a3])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p, float) + [0.0, 0.0, c.air] - R @ [c.tip_offset[0], c.tip_offset[1], c.tool_len]
    return T


def pick_sequence(g: gp.Grasp, home_T: np.ndarray, bins: Dict[str, Bin], c: PickConfig, object_top: float,
                  mount=None, q6_home: float = HOME_Q6, model: RobotModel = HCR3A_MODEL, q_start=None):
    """→ (단계들, 범위 문제). object_top = 장면에서 가장 높은 물건 윗면(베이스 z)."""
    home_pos, home_ori = hm.T_to_pose(home_T)
    rz_g = gp.yaw_to_rz(g.yaw, round(home_ori[2], 6))
    b = bins[g.cls]
    transit = max(c.bin_top, object_top) + c.transit_clear
    transit = max(transit, g.center[2] + c.approach)

    def tip(x, y, z, rz):
        pos, ori = vision.pointing_pose([x, y, z + c.air], c.tool_len, rz, c.tip_offset)
        return hm.pose_to_T(pos, ori)

    x, y, z = g.center
    tilt = getattr(g, "tilt", 0.0)
    if tilt == 0.0:
        # 수직: 손가락 끝은 잡는 높이보다 TIP_BELOW 아래(잡기 계획이 그 높이까지 걸림을 확인함, 가장 넓은 선 아래를 감쌈)
        pre, down, lift = (tip(x, y, z + c.approach, rz_g), tip(x, y, z - gp.TIP_BELOW, rz_g),
                           tip(x, y, transit, rz_g))
    else:                                # 기울여 잡기: 손가락 방향으로 들어가 잡고, 같은 기울기로 위로
        _, a3, _ = gp.tool_axes(g.yaw, tilt)
        p = np.array([x, y, z])
        pre, down = tool_T(p - a3 * c.approach, rz_g, g.yaw, tilt, c), tool_T(p, rz_g, g.yaw, tilt, c)
        lift = tool_T(np.array([x, y, transit]), rz_g, g.yaw, tilt, c)
    above, drop = tip(b.point[0], b.point[1], transit, b.rz), tip(*b.point, b.rz)
    far = float(np.hypot(*drop[:2, 3])) > SAFE_MAX_REACH
    if far:                              # 먼 통: 위(공중)로는 못 감 → 안쪽에서 놓는 높이로 내려간 뒤 수평으로
        drop[2, 3] = min(drop[2, 3], FAR_Z_MAX)          # 공중 연습이어도 여기선 놓는 높이(80mm 막대면 끝이 50mm 더 위)
        scale = NEAR_R / float(np.hypot(*drop[:2, 3]))
        above[:2, 3] = drop[:2, 3] * scale
        near = drop.copy()
        near[:2, 3] = above[:2, 3]
    open_w = g.open_w + (c.open_extra if tilt == 0.0 else 0.0)   # 기울이면 더 벌리면 벽 쪽 손가락이 벽에 닿음

    def go(a, t, label):
        return Step("move", hm.interpolate(a, t, 0.0, motion.STEP_MM, motion.STEP_DEG) or [t], label=label)

    def around(a, t, label):
        """직선이 베이스 옆(반경 MIN_REACH + 여유 안)을 지나면 베이스 둘레 호를 따라 간다."""
        direct = go(a, t, label)
        if min(float(np.hypot(*T[:2, 3])) for T in direct.poses) >= MIN_REACH + AROUND_MARGIN:
            return direct
        (xa, ya, za), (xt, yt, zt) = a[:3, 3], t[:3, 3]
        ta, tt = math.atan2(ya, xa), math.atan2(yt, xt)
        dt = (tt - ta + math.pi) % (2 * math.pi) - math.pi          # 짧은 쪽으로 돈다
        n = max(2, int(math.ceil(abs(dt) / math.radians(15.0))))
        ra, rt = math.hypot(xa, ya), math.hypot(xt, yt)
        poses, prev = [], a
        for k in range(1, n + 1):
            s = k / n
            w = t.copy()
            if k < n:
                r = max(ra + (rt - ra) * s, MIN_REACH + AROUND_MARGIN)
                w[:3, 3] = [r * math.cos(ta + dt * s), r * math.sin(ta + dt * s), za + (zt - za) * s]
            poses += go(prev, w, label).poses
            prev = w
        return Step("move", poses, label=label)

    def via(a, m, t, label):
        return Step("move", go(a, m, label).poses + go(m, t, label).poses, label=label)

    into = via(above, near, drop, "통 안으로") if far else go(above, drop, "통 안으로")
    out = via(drop, near, above, "통 위로") if far else go(drop, above, "통 위로")
    steps = [go(home_T, pre, "접근"), Step("open", [], open_w, "벌리기"),
             go(pre, down, "하강"), Step("close", [], FORCE.get(g.cls, "strong"), "닫기"),
             go(down, lift, "상승"), around(lift, above, f"{g.cls} 통 위로"), into,
             Step("open", [], gp.GripperSpec().max_open, "놓기"), out]
    if c.check_drop:
        if far:                          # 먼 통: 플랜지는 반경 NEAR_R 안(카메라가 바깥쪽이라 통 바닥은 보임)
            chk = check_pose(b, home_T, c, mount, q6_home, r_max=NEAR_R)
        else:
            chk = check_pose(b, home_T, c, mount, q6_home)
        # 통 위(반경이 크면 팔이 거의 펴짐)에서 비스듬히 오르면 범위 밖을 지남(11-25 캔 통) → 같은 높이로 안쪽 먼저, 그다음 수직
        level = chk.copy()
        level[2, 3] = min(chk[2, 3], above[2, 3])
        to_chk = Step("move", around(above, level, "확인 자세로").poses + go(level, chk, "확인 자세로").poses,
                      label="확인 자세로")
        steps += [to_chk,Step("check", [], g.cls, "확인"), around(chk, home_T, "홈으로")]
    else:
        steps.append(around(above, home_T, "홈으로"))
    poses = [T for s in steps if s.kind == "move" for T in s.poses]
    labels = [s.label for s in steps if s.kind == "move" for _ in s.poses]
    return steps, path_problems(poses, list(home_pos), q_start=q_start, labels=labels, model=model)


def _step_end(steps: List[Step], label: str) -> np.ndarray:
    return [s for s in steps if s.label == label][0].poses[-1]


def _approach_end(steps: List[Step]) -> np.ndarray:
    """하강 바로 앞 이동의 끝(처음 계획은 "접근", 재시도 계획은 "다른 자리로")."""
    k = [s.label for s in steps].index("하강")
    return [s for s in steps[:k] if s.kind == "move"][-1].poses[-1]


def _line(a: np.ndarray, t: np.ndarray, label: str) -> Step:
    return Step("move", hm.interpolate(a, t, 0.0, motion.STEP_MM, motion.STEP_DEG) or [t], label=label)


def retry_steps(cur: List[Step], new: List[Step]) -> List[Step]:
    """잡기 실패 뒤 다른 후보로: 벌리기 → 접근 높이로 상승 → 새 후보의 접근 자세로 → 새 후보의 하강부터 끝까지.
    cur = 닫기까지 실행한 계획, new = 차선 후보의 pick_sequence."""
    down, pre = _step_end(cur, "하강"), _approach_end(cur)
    k = [s.label for s in new].index("하강")
    width = [s for s in new if s.kind == "open"][0].arg
    return [Step("open", [], width, "벌리기"), _line(down, pre, "상승"), _line(pre, _approach_end(new), "다른 자리로"),
            *new[k:]]


def giveup_steps(cur: List[Step]) -> List[Step]:
    """끝까지 못 잡음: 벌리고 접근 높이로 상승(그다음 홈은 러너가)."""
    return [Step("open", [], gp.GripperSpec().max_open, "벌리기"),
            _line(_step_end(cur, "하강"), _approach_end(cur), "상승")]


def nudge_sequence(nd, home_T: np.ndarray, c: PickConfig, object_top: float, pick: List[Step]) -> List[Step]:
    """가상 건드려 잡기: 접근 → 손가락 닫기(판정 없음) → 누르는 점으로 하강 → 벽 반대쪽으로 끌기 → 가상 물건 옮김 →
    접근 높이로 상승 → 옮긴 물건 잡기(pick = 옮긴 자리 잡기의 pick_sequence, 그 접근 자세부터)."""
    _, home_ori = hm.T_to_pose(home_T)
    n = np.asarray(nd.direction, float)
    rz = gp.yaw_to_rz(math.degrees(math.atan2(n[1], n[0])) % 180.0, round(home_ori[2], 6))

    def tip(p):
        pos, ori = vision.pointing_pose([p[0], p[1], p[2] + c.air], c.tool_len, rz, c.tip_offset)
        return hm.pose_to_T(pos, ori)

    p0 = np.asarray(nd.contact, float)
    p1 = p0 + np.array([n[0], n[1], 0.0]) * nd.dist
    up = max(p0[2] + c.approach, object_top + c.transit_clear)
    pre, down, end, lift = tip([*p0[:2], up]), tip(p0), tip(p1), tip([*p1[:2], up])
    d = n * nd.dist
    k = [s.label for s in pick].index("벌리기")
    return [_line(home_T, pre, "건드리러 접근"), Step("close_empty", [], "strong", "손가락 닫기"),
            _line(pre, down, "건드리러 내려감"), _line(down, end, "끌기"),
            Step("shift", [], (nd.target, float(d[0]), float(d[1])), "건드림"), _line(end, lift, "건드린 뒤 상승"),
            _line(lift, _approach_end(pick), "다른 자리로"), *pick[k:]]


@dataclass
class Shot:
    """홈에서 찍은 한 장의 결과. objects = 검출된 모든 물건의 (종류, 베이스 xy), 잡기 후보가 없는 것도 포함."""
    view: np.ndarray
    grasps: List[gp.Grasp]
    top: float
    objects: List
    scene: Optional[object] = None       # 가상 그리퍼 운전: virtual_grip.Scene


REMOVED_RADIUS = 40.0
SPECK_ABOVE = 20.0         # 물건 윗면보다 이만큼 넘게 높은 작은 점 덩어리만 잡티로 봄
MARK_R = 110              # "빼 주세요" 표시 원 반지름(화소)
REMOVED_DZ = 25.0          # 같은 물건으로 보는 가운데 높이 차(쌓인 두 물건은 지름 50mm 넘게 차이)
SOURCE_MARGIN = 20.0        # 집는 통 테두리에 걸친 물건은 중심이 이만큼 밖이어도 통 안으로 침(mm)
LOOK_TABLE_STEP = 40        # look(): 작업대 면을 점 40개에 하나로 맞춤(0.3초, 7개에 하나와 0.1mm 차이, 11-26 --sim)


def removed(shot: Shot, cls: str, xy, radius: float = REMOVED_RADIUS) -> bool:
    """공중 연습·가상 그리퍼: 방금 간 물건(종류 cls, 잡을 점 xy 또는 xyz)을 사람이 치웠는지 = 같은 종류가 radius 안에 없음.
    둘 다 높이가 있으면 높이도 REMOVED_DZ 안이어야 같은 물건(위 것을 치우면 아래에 쌓였던 같은 종류가 같은 xy에 남음)."""
    q = np.asarray(xy, float)
    for c, p in shot.objects:
        p = np.asarray(p, float)
        if c != cls or float(np.hypot(*(p[:2] - q[:2]))) > radius:
            continue
        if len(p) > 2 and len(q) > 2 and abs(p[2] - q[2]) > REMOVED_DZ:
            continue
        return False
    return True


class PickCell:
    """한 사이클에 필요한 로봇·카메라 동작 묶음. 화면 표시는 하지 않는다.
    home = (position, orientation), mount = (X, sign), out_dir가 있으면 확인 사진을 저장한다."""

    def __init__(self, robot, camera, gripper, c: PickConfig, bins: Dict[str, Bin], home, mount, model_path: str,
                 conf: float, detect=None, camera_T=None, log=print, out_dir: Optional[str] = None,
                 home_joint: Optional[List[float]] = None, virtual: bool = False,
                 source_bin: Optional[dict] = None):
        self.robot, self.cam, self.gripper, self.c, self.bins = robot, camera, gripper, c, bins
        self.virtual = virtual                 # 가상 그리퍼 운전: 홈 사진마다 가상 장면(물건·점구름)을 만든다
        self.skip_xy: List = []                # 가상 모드에서 치운 자리(러너가 넣음)
        self.model_path, self.conf, self.log, self.out_dir = model_path, conf, log, out_dir
        self.detect = detect or vision.detect
        self.source_bin = source_bin           # 집는 통(x y deg w l, 베이스 mm): 이 밖의 검출은 무시. None이면 거르지 않음
        self.mount = mount
        self.camera_T = camera_T or (lambda pos, ori, q6: vision.camera_T(pos, ori, q6, self.mount))
        self.home = (list(home[0]), list(home[1]))
        self.home_T = hm.pose_to_T(*self.home)
        self.home_joint = list(home_joint) if home_joint is not None else None
        self.spec = gp.GripperSpec()
        self.last_count: Dict[str, int] = {}

    def at_home(self) -> bool:
        return math.dist(self.robot.state().position, self.home[0]) <= AT_HOME_MM

    def _capture(self):
        s = self.robot.state()
        frame = self.cam.capture()
        img, depth = frame.rgb, frame.depth
        T_cam = self.camera_T(s.position, s.orientation, s.joint[5])
        self._state = s
        P = vision.depth_to_base(depth, self.cam.K, T_cam)
        return img, depth, T_cam, P, np.isfinite(P[..., 2])

    def _save_shot(self, img, depth, view, dets, grasps, rejected) -> None:
        """홈 사진 한 장을 out_dir/shots/<시각>/에: image.png·depth.npy·K.json(--sim으로 다시 돌려 보기 형식),
        view.png(검출·잡기 표시), result.json(로봇 자세, 검출, 잡기, 못 잡은 이유). 실패해도 운전은 계속."""
        try:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            folder = os.path.join(self.out_dir, "shots", stamp)
            os.makedirs(folder, exist_ok=True)
            cv2.imwrite(os.path.join(folder, "image.png"), img)
            np.save(os.path.join(folder, "depth.npy"), depth)
            cv2.imwrite(os.path.join(folder, "view.png"), view)
            with open(os.path.join(folder, "K.json"), "w", encoding="utf-8") as f:
                json.dump({"K": np.asarray(self.cam.K, float).tolist()}, f)
            s = self._state
            result = {
                "robot": {"position": list(map(float, s.position)), "orientation": list(map(float, s.orientation)),
                          "joint": list(map(float, s.joint))},
                "detections": [{"cls": d.cls, "conf": round(float(d.conf), 3), "pixels": int(d.mask.sum())}
                               for d in dets],
                "grasps": [{"det": g.det, "cls": g.cls, "state": g.state, "score": round(float(g.score), 3),
                            "center": np.round(g.center, 1).tolist(), "yaw": round(float(g.yaw), 1),
                            "tilt": float(g.tilt)} for g in grasps],
                "rejected": [{"det": i, "cls": dets[i].cls, "reason": why} for i, why in rejected],
            }
            with open(os.path.join(folder, "result.json"), "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=1)
        except Exception as e:  # noqa: BLE001 — 진단용 저장이 운전을 막으면 안 됨
            self.log(f"  사진 저장 실패: {e}")

    def _detect(self, img, T_cam, table, quiet: bool = False):
        """검출 → 마스크마다 가장 큰 덩어리만 → 집는 통(source_bin) 밖 물건은 뺀다(홈 사진 끝에 걸린 옆 통 안 물건)."""
        dets = gp.keep_largest_part(self.detect(img, self.model_path, self.conf))
        sb = self.source_bin
        if not sb:
            return dets
        a = math.radians(float(sb["deg"]))
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        hw, hl = float(sb["w"]) / 2 + SOURCE_MARGIN, float(sb["l"]) / 2 + SOURCE_MARGIN
        kept = []
        for d in dets:
            if not d.mask.any():
                continue
            seed = gp.footprint_xy(d.mask, self.cam.K, T_cam, 0.0).mean(axis=0)
            xy = gp.footprint_xy(d.mask, self.cam.K, T_cam, gp.table_z_at(table, *seed)).mean(axis=0)
            off = xy - [float(sb["x"]), float(sb["y"])]
            if abs(off @ u) <= hw and abs(off @ v) <= hl:
                kept.append(d)
        if len(kept) < len(dets) and not quiet:
            self.log(f"  집는 통 밖 {len(dets) - len(kept)}개는 무시")
        return kept

    def shoot(self) -> Shot:
        img, depth, T_cam, P, valid = self._capture()
        table = vision.fit_table(P[valid][::7])
        dets = self._detect(img, T_cam, table)
        raw_depth = depth                                  # 저장은 찍은 그대로(다시 돌리면 같은 거르기)
        depth, P, valid = self._drop_specks(depth, P, valid, dets, table)
        sb = self.source_bin
        walls = gp.wall_points(sb, gp.table_z_at(table, float(sb["x"]), float(sb["y"]))) if sb else None
        grasps, rejected = gp.plan(dets, depth, self.cam.K, T_cam, table, self.spec, walls=walls)
        kept = outside_bins(grasps, self.bins, self.c.bin_half + 5.0)
        if len(kept) < len(grasps):
            self.log(f"  담는 통 자리 안 {len(grasps) - len(kept)}개는 집지 않음")
        grasps = kept
        top, objects = self._objects(dets, T_cam, table, P, valid)
        self.log(f"검출 {len(dets)}개, 잡기 {len(grasps)}개, 가장 높은 물건 윗면 z {top:.0f}")
        for n, g in enumerate(grasps, 1):
            tilt = f" 기울임 {g.tilt:+.0f}°" if g.tilt else ""
            self.log(f"  {n}. {g.cls:<14} {g.state:<5}{tilt} 점수 {g.score:.2f} → {g.cls} 통")
        for i, why in rejected:
            self.log(f"  x {dets[i].cls}: {why}")
        scene = None
        if self.virtual:
            from . import virtual_grip as vg
            keep = self.gripper.kept() if hasattr(self.gripper, "kept") else []
            scene = vg.build_scene(dets, P, valid, img, self.cam.K, T_cam, table, keep=keep, skip_xy=self.skip_xy,
                                   walls=walls)
        view = vision.draw_grasps(img, dets, grasps, rejected, self.cam.K, T_cam, self.spec)
        if self.out_dir:
            self._save_shot(img, raw_depth, view, dets, grasps, rejected)
        return Shot(view, grasps, top, objects, scene)

    def _drop_specks(self, depth, P, valid, dets, table):
        """모든 물건 윗면(과 집는 통 벽)보다 SPECK_ABOVE 넘게 높은 아주 작은 덩어리 = 뎁스 잡티 → 뺀 (뎁스, 점, 유효)."""
        tops = [float(np.nanpercentile(P[..., 2][d.mask & valid], 95)) for d in dets if np.any(d.mask & valid)]
        floor = float(np.nanmedian(P[..., 2][valid])) if np.any(valid) else 0.0
        sb_h = float(self.source_bin.get("h", 60.0)) if self.source_bin else 60.0
        z_min = max(tops + [floor + sb_h]) + SPECK_ABOVE
        bad = vision.depth_specks(depth, P, self.cam.K, z_min)
        if not bad.any():
            return depth, P, valid
        depth = np.where(bad, np.nan, depth).astype(depth.dtype)
        P = P.copy()
        P[bad] = np.nan
        self.log(f"  뎁스 잡티 {int(bad.sum())}화소 무시(물건보다 높은 작은 점)")
        return depth, P, valid & ~bad

    def _objects(self, dets, T_cam, table, P, valid):
        """→ (가장 높은 물건 윗면 z, [(종류, 베이스 xy)]) — 잡기 후보가 없는 물건도 포함."""
        tops = [np.nanpercentile(P[..., 2][d.mask & valid], 95) for d in dets if np.any(d.mask & valid)]
        objects = []
        for d in dets:
            if not d.mask.any():
                continue
            foot, tz, r = gp.object_rest(d.mask, P, self.cam.K, T_cam, table, d.cls)
            objects.append((d.cls, np.array([*foot.mean(axis=0), tz + r])))     # 가운데 xy + 가운데 높이
        return (float(max(tops)) if tops else -math.inf), objects

    def look(self, mark=None) -> Shot:
        """치웠는지 확인용 가벼운 촬영(약 1초): 검출과 물건 자리만, 잡기 계획(충돌 검사 약 10초)은 안 함. grasps는 빈 목록.
        mark(베이스 xyz): 뺄 물건 자리에 빨간 원과 "빼 주세요"(같은 종류가 여럿이어도 어느 것인지 보이게)."""
        img, depth, T_cam, P, valid = self._capture()
        table = vision.fit_table(P[valid][::LOOK_TABLE_STEP])
        dets = self._detect(img, T_cam, table, quiet=True)
        top, objects = self._objects(dets, T_cam, table, P, valid)
        view = vision.draw_grasps(img, dets, [], [], self.cam.K, T_cam, self.spec)
        if mark is not None:
            u, v = (int(round(a)) for a in vision.project(mark, self.cam.K, T_cam))
            cv2.circle(view, (u, v), MARK_R, (0, 0, 255), 8)
            cv2.putText(view, "REMOVE", (u - MARK_R, v - MARK_R - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4)
        return Shot(view, [], top, objects)

    def plan(self, g: gp.Grasp, top: float):
        q = list(self.robot.state().joint)
        return pick_sequence(g, self.home_T, self.bins, self.c, top, self.mount, q[5], self.robot.model, q_start=q)

    def plan_nudge(self, nd, top: float):
        """가상 건드려 잡기 계획 → (단계, 범위 문제). 옮긴 자리 잡기를 먼저 계획하고 그 앞에 건드리기를 붙인다."""
        pick, problems = self.plan(nd.grasp, top)
        if problems:
            return pick, problems
        steps = nudge_sequence(nd, self.home_T, self.c, top, pick)
        poses = [T for s in steps if s.kind == "move" for T in s.poses]
        labels = [s.label for s in steps if s.kind == "move" for _ in s.poses]
        return steps, path_problems(poses, list(self.home[0]), q_start=list(self.robot.state().joint), labels=labels,
                                    model=self.robot.model)

    def look_in_bin(self, cls: str) -> dict:
        """확인 자세에서 한 장: 통 안 종류별 개수 → 판정. 뎁스가 없는 물건은 화면 무게중심 광선을 통 바닥 + 30에 맞춤.
        반환에 그림(vis)도 넣는다(표시는 부르는 쪽)."""
        time.sleep(motion.SETTLE_SEC)
        img, depth, T_cam, P, valid = self._capture()
        c, K = self.c, self.cam.K
        dets = self.detect(img, self.model_path, self.conf)
        items = []
        for d in dets:
            m = d.mask & valid
            if np.count_nonzero(m) >= 20:
                items.append((d.cls, np.median(P[m], axis=0)))
            else:
                v, u = np.nonzero(d.mask)
                ray = T_cam[:3, :3] @ np.linalg.inv(K) @ [u.mean(), v.mean(), 1.0]
                o = T_cam[:3, 3]
                items.append((d.cls, o + (c.bin_floor + 30.0 - o[2]) / ray[2] * ray))
        b = self.bins[cls]
        counts = bin_contents(items, b, c.bin_half)
        verdict = drop_verdict(cls, counts, self.last_count.get(cls))
        self.last_count[cls] = counts.get(cls, 0)
        others = {k: v for k, v in counts.items() if k != cls}
        path = None
        if self.out_dir:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.out_dir, f"check_{cls}_{stamp}.png")
            os.makedirs(self.out_dir, exist_ok=True)
            cv2.imwrite(path, img)
        vis = vision.draw_grasps(img, dets, [], [], K, T_cam, self.spec)
        h = c.bin_half
        rim = [vision.project([b.point[0] + dx, b.point[1] + dy, c.bin_top], K, T_cam)
               for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))]
        cv2.polylines(vis, [np.int32(rim)], True, (255, 255, 255), 2)
        words = {"in": "들어감", "unchanged": "개수 그대로(가려졌거나 안 들어감)", "missing": "안 보임"}
        self.log(f"  확인: {cls} 통 안 {counts or '비어 있음'} → {words[verdict]}"
                 + (f", 다른 종류 섞임 {others}" if others else "")
                 + (" (공중 연습: 실제로 놓지 않았으니 안 보이는 게 정상)" if c.air > 0 else "")
                 + (" (가상 그리퍼: 실제로 놓지 않았으니 안 보이는 게 정상)" if self.virtual else ""))
        return {"verdict": verdict, "counts": counts, "mixed": others, "image": path,
                "camera": np.round(T_cam[:3, 3], 1).tolist(), "vis": vis}


def bins_from_config(raw: Dict[str, dict]) -> Dict[str, Bin]:
    """site.json의 bins → Bin."""
    return {k: Bin(np.array(v["point"], float), float(v["rz"])) for k, v in raw.items()}
