"""집어서 종류별 통에 넣기(1단계). 그리퍼는 만들어질 때까지 가정값, 명령은 FakeGripper(출력만).

한 사이클: 홈에서 찍기 → 잡을 자리 1번 → 접근 높이 → 벌리기 → 수직 하강 → 닫기 → 이동 높이로 수직 상승
→ 종류별 통 위 → 내려가 벌리기 → 통 위로 → 확인 자세(카메라가 통 바로 위) 찍기 → 홈 → 다시 찍기.
확인: 통 안에서 방금 놓은 종류가 늘었는지(in / unchanged / missing)와 다른 종류가 섞였는지를 기록. --no-check로 끔.

기본은 "공중 연습"(--air 100): 홈 말고 모든 자세를 100mm 위에서 같은 경로로 움직인다. 지금 달린 도구(80mm)는
가정 그리퍼(130mm)보다 짧아 실제로는 150mm 위를 지난다. 잡는 높이까지 내려가는 --real은 진짜 그리퍼가 있을 때만.
통 위치(손가락 끝을 벌릴 점)는 spike/vision/bins.json, 없으면 DEFAULT_BINS(11-19 임의, 카메라 화면 밖·로봇 범위 안).
통 위치 저장: 펜던트로 도구 끝을 통 안 벌릴 점에 두고  --teach-bin can  (paper_cup, plastic_bottle)

실행: .\\.venv\\Scripts\\python.exe spike/vision/pick_place.py [--air 100] [--speed 0.20]
         [--no-check]
키(창): Enter 1번 한 사이클, r 다시 찍기, h/Space 홈, Esc 정지/끝
비상정지 담당자가 반드시 옆에 있어야 한다. 카메라 앞면(프로젝터)을 들여다보지 말 것.
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Sequence

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "spike", "point"), os.path.join(REPO, "spike", "calib"),
                os.path.join(REPO, "spike", "gui"), REPO]
import click_point as cp  # noqa: E402
import grasp_plan as gp  # noqa: E402
import gripper as gr  # noqa: E402
import handeye_math as hm  # noqa: E402
import hand_eye_collect as hc  # noqa: E402
import kin  # noqa: E402
import pointing as pt  # noqa: E402

BINS_PATH = os.path.join(HERE, "bins.json")
HAND_EYE_PATH = os.path.join(REPO, "spike", "calib", "hand_eye_result.json")
HOME_Q6 = 27.43                      # 홈(11-19)에서 6축 각도. 실행 중에는 홈에서 읽은 값을 쓴다
J1_LATERAL = 148.7                   # 도구가 아래를 볼 때 플랜지가 1축 방향선에서 옆으로 비켜 있는 거리(mm).
                                     # 손눈 보정 기록의 수직 자세 3개에서 반경·sin(1축 − 방위각) = 148.6–148.8
WIN = "pick-place"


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


DEFAULT_BINS: Dict[str, Bin] = {    # 11-25 배치(작업대 82 × 75, 베이스가 왼쪽 12·뒤 2.5cm): 담는 통(안쪽 160 × 160,
                                     # 높이 100)의 가운데. 캔·컵은 오른쪽, 병은 집는 통 앞 반경 550(놓는 높이에서만 닿음).
                                     # 놓는 점 = 통 윗면 90 + 45(잡은 물건이 손가락 끝 아래로 약 28mm 매달림)
    "can": Bin(np.array([240.0, -360.0, 135.0]), -110.65),
    "paper_cup": Bin(np.array([80.0, -280.0, 135.0]), -110.65),
    "plastic_bottle": Bin(np.array([548.4, -41.4, 135.0]), -110.65),
}
FORCE = {"can": "strong", "plastic_bottle": "strong", "paper_cup": "gentle"}
AROUND_MARGIN = 40.0                 # 이동 경로는 베이스에서 MIN_REACH + 이만큼 밖으로(직선이 가까우면 둘레로)
# 11-25 실측(reach_test.py, 도구 수직): 플랜지 z 365에서 반경 약 460, z 265에서 560까지 감(570 거부, 3축 −10°).
# 닿는지는 CAD 치수 역기구학(spike/gui/kin.py)으로 판단. 먼 통(반경 SAFE_MAX_REACH 밖)은 경로 모양만 정한다:
# 플랜지 z FAR_Z_MAX 이하로, 안쪽 NEAR_R에서 내려간 뒤 수평으로.
FAR_Z_MAX = 265.0
NEAR_R = 420.0


def path_problems(poses, home, q_start=kin.HOME_JOINT, labels=None) -> List[str]:
    """최소 반경·높이 하한·홈에서 거리(click_point와 같은 규칙) + 역기구학(닿는지·팔 펴짐·관절 점프).
    poses는 한 사이클의 이동 자세를 순서대로(관절 해를 이어서 푼다). labels가 있으면 문구 앞에 붙인다."""
    labels = labels or [""] * len(poses)
    problems = []
    for T, lab in zip(poses, labels):
        for p in pt.check_pointing(T[:3, 3], cp.Z_FLOOR, hc.MIN_REACH, math.inf, home, cp.MAX_TRAVEL):
            problems.append(f"{lab}: {p}" if lab else p)
            break
    kin_problems, _ = kin.check_poses(poses, q_start, kin.LINEAR_JOINT_STEP)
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


def load_bins(path: str = BINS_PATH) -> Dict[str, Bin]:
    bins = dict(DEFAULT_BINS)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for k, v in json.load(f).items():
                bins[k] = Bin(np.array(v["point"], float), float(v["rz"]))
    return bins


def save_bins(path: str, bins: Dict[str, Bin]) -> None:
    old = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
    old.update({k: {"point": b.point.tolist(), "rz": b.rz} for k, b in bins.items()})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=1)


def bin_from_flange(pos, ori, c: PickConfig) -> Bin:
    """pointing_pose의 반대: 플랜지 자세 → 손가락 끝 점."""
    shift = hm.euler_to_R(*ori) @ [c.tip_offset[0], c.tip_offset[1], 0.0]
    return Bin(np.array([pos[0] + shift[0], pos[1] + shift[1], pos[2] - c.tool_len]), float(ori[2]))


def load_mount(path: str = HAND_EYE_PATH):
    """→ (X, sign): 카메라 = wrist_T(플랜지, q6, sign) @ X."""
    X, sign = pt.load_hand_eye(path)
    return X, (sign or 1)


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
    X, sign = mount or load_mount()
    target = np.asarray(b.point[:2], float)
    cam_z = c.bin_floor + c.check_height
    T = home_T.copy()
    T[:3, 3] = [target[0], target[1], cam_z - 100.0]
    for _ in range(30):
        C = hm.wrist_T(T, estimate_q6(T, home_T, q6_home, sign), sign) @ X
        hit = C[:3, 3] + (c.bin_floor - C[2, 3]) / C[2, 2] * C[:3, 2]
        T[:2, 3] += target - hit[:2]
        T[2, 3] += cam_z - C[2, 3]
    r = float(np.hypot(*T[:2, 3]))
    r_ok = min(max(r, hc.MIN_REACH + AROUND_MARGIN), hc.SAFE_MAX_REACH - 10.0 if r_max is None else r_max)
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


def check_mode(real: bool, gripper) -> None:
    if real and not getattr(gripper, "real", False):
        raise ValueError("--real(잡는 높이까지 하강)은 진짜 그리퍼가 있을 때만: 지금은 가짜 그리퍼")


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
                  mount=None, q6_home: float = HOME_Q6):
    """→ (단계들, 범위 문제). object_top = 장면에서 가장 높은 물건 윗면(베이스 z)."""
    home_pos, home_ori = hm.T_to_pose(home_T)
    rz_g = gp.yaw_to_rz(g.yaw, round(home_ori[2], 6))
    b = bins[g.cls]
    transit = max(c.bin_top, object_top) + c.transit_clear
    transit = max(transit, g.center[2] + c.approach)

    def tip(x, y, z, rz):
        pos, ori = pt.pointing_pose([x, y, z + c.air], c.tool_len, rz, c.tip_offset)
        return hm.pose_to_T(pos, ori)

    x, y, z = g.center
    tilt = getattr(g, "tilt", 0.0)
    if tilt == 0.0:
        pre, down, lift = tip(x, y, z + c.approach, rz_g), tip(x, y, z, rz_g), tip(x, y, transit, rz_g)
    else:                                # 기울여 잡기: 손가락 방향으로 들어가 잡고, 같은 기울기로 위로
        _, a3, _ = gp.tool_axes(g.yaw, tilt)
        p = np.array([x, y, z])
        pre, down = tool_T(p - a3 * c.approach, rz_g, g.yaw, tilt, c), tool_T(p, rz_g, g.yaw, tilt, c)
        lift = tool_T(np.array([x, y, transit]), rz_g, g.yaw, tilt, c)
    above, drop = tip(b.point[0], b.point[1], transit, b.rz), tip(*b.point, b.rz)
    far = float(np.hypot(*drop[:2, 3])) > hc.SAFE_MAX_REACH
    if far:                              # 먼 통: 위(공중)로는 못 감 → 안쪽에서 놓는 높이로 내려간 뒤 수평으로
        drop[2, 3] = min(drop[2, 3], FAR_Z_MAX)          # 공중 연습이어도 여기선 놓는 높이(80mm 막대면 끝이 50mm 더 위)
        scale = NEAR_R / float(np.hypot(*drop[:2, 3]))
        above[:2, 3] = drop[:2, 3] * scale
        near = drop.copy()
        near[:2, 3] = above[:2, 3]
    open_w = g.open_w + (c.open_extra if tilt == 0.0 else 0.0)   # 기울이면 더 벌리면 벽 쪽 손가락이 벽에 닿음

    def go(a, t, label):
        return Step("move", hm.interpolate(a, t, 0.0, hc.STEP_MM, hc.STEP_DEG) or [t], label=label)

    def around(a, t, label):
        """직선이 베이스 옆(반경 MIN_REACH + 여유 안)을 지나면 베이스 둘레 호를 따라 간다."""
        direct = go(a, t, label)
        if min(float(np.hypot(*T[:2, 3])) for T in direct.poses) >= hc.MIN_REACH + AROUND_MARGIN:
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
                r = max(ra + (rt - ra) * s, hc.MIN_REACH + AROUND_MARGIN)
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
    return steps, path_problems(poses, list(home_pos), labels=labels)


@dataclass
class Shot:
    """홈에서 찍은 한 장의 결과. objects = 검출된 모든 물건의 (종류, 베이스 xy), 잡기 후보가 없는 것도 포함."""
    view: np.ndarray
    grasps: List[gp.Grasp]
    top: float
    objects: List


REMOVED_RADIUS = 40.0
LOOK_TABLE_STEP = 40        # look(): 작업대 면을 점 40개에 하나로 맞춤(0.3초, 7개에 하나와 0.1mm 차이, 11-26 --sim)


def removed(shot: Shot, cls: str, xy, radius: float = REMOVED_RADIUS) -> bool:
    """공중 연습: 방금 간 물건(종류 cls, 잡을 점 xy)을 사람이 치웠는지 = 같은 종류가 radius 안에 없음."""
    return not any(c == cls and float(np.hypot(*(np.asarray(p)[:2] - np.asarray(xy)[:2]))) <= radius
                   for c, p in shot.objects)


class PickCell:
    """한 사이클에 필요한 로봇·카메라 동작 묶음(pick_place 창과 GUI가 같이 쓴다). 화면 표시는 하지 않는다."""

    def __init__(self, session, cam, gripper, c: PickConfig, bins: Dict[str, Bin], model: str, conf: float,
                 detect=None, camera_T=None, log=print):
        import grasp_view as gv
        self.session, self.cam, self.gripper, self.c, self.bins = session, cam, gripper, c, bins
        self.model, self.conf, self.log = model, conf, log
        self.detect = detect or gv.detect
        self.camera_T = camera_T or gv.camera_T
        self.home = cp.load_home(cp.HOME_PATH)
        self.home_T = hm.pose_to_T(*self.home)
        self.spec = gp.GripperSpec()
        self.mount = load_mount()
        self.last_count: Dict[str, int] = {}

    def at_home(self) -> bool:
        return math.dist(self.session.status().position, self.home[0]) <= cp.AT_HOME_MM

    def _capture(self):
        import find_objects as fo
        s = self.session.status()
        img, depth = self.cam.capture_rgbd()
        T_cam = self.camera_T(s.position, s.orientation, s.joint[5])
        P = fo.depth_to_base(depth, self.cam.K, T_cam)
        return img, depth, T_cam, P, np.isfinite(P[..., 2])

    def shoot(self) -> Shot:
        import find_objects as fo
        import grasp_view as gv
        img, depth, T_cam, P, valid = self._capture()
        table = fo.fit_table(P[valid][::7])
        dets = self.detect(img, self.model, self.conf)
        grasps, rejected = gp.plan(dets, depth, self.cam.K, T_cam, table, self.spec)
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
        return Shot(gv.draw_grasps(img, dets, grasps, rejected, self.cam.K, T_cam, self.spec), grasps, top, objects)

    def _objects(self, dets, T_cam, table, P, valid):
        """→ (가장 높은 물건 윗면 z, [(종류, 베이스 xy)]) — 잡기 후보가 없는 물건도 포함."""
        tops = [np.nanpercentile(P[..., 2][d.mask & valid], 95) for d in dets if np.any(d.mask & valid)]
        objects = []
        for d in dets:
            if not d.mask.any():
                continue
            seed = gp.footprint_xy(d.mask, self.cam.K, T_cam, 0.0).mean(axis=0)
            tz = gp.table_z_at(table, *seed)
            r = gp.SHAPES[d.cls].radius if d.cls in gp.SHAPES else 0.0
            objects.append((d.cls, gp.footprint_xy(d.mask, self.cam.K, T_cam, tz + r).mean(axis=0)))
        return (float(max(tops)) if tops else -math.inf), objects

    def look(self) -> Shot:
        """치웠는지 확인용 가벼운 촬영(약 1초): 검출과 물건 자리만, 잡기 계획(충돌 검사 약 10초)은 안 함. grasps는 빈 목록."""
        import find_objects as fo
        import grasp_view as gv
        img, depth, T_cam, P, valid = self._capture()
        table = fo.fit_table(P[valid][::LOOK_TABLE_STEP])
        dets = self.detect(img, self.model, self.conf)
        top, objects = self._objects(dets, T_cam, table, P, valid)
        return Shot(gv.draw_grasps(img, dets, [], [], self.cam.K, T_cam, self.spec), [], top, objects)

    def plan(self, g: gp.Grasp, top: float):
        return pick_sequence(g, self.home_T, self.bins, self.c, top, self.mount, self.session.status().joint[5])

    def look_in_bin(self, cls: str) -> dict:
        """확인 자세에서 한 장: 통 안 종류별 개수 → 판정. 뎁스가 없는 물건은 화면 무게중심 광선을 통 바닥 + 30에 맞춤.
        반환에 그림(vis)도 넣는다(표시는 부르는 쪽)."""
        import grasp_view as gv
        time.sleep(hc.SETTLE_SEC)
        img, depth, T_cam, P, valid = self._capture()
        c, K = self.c, self.cam.K
        dets = self.detect(img, self.model, self.conf)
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
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(HERE, "output", f"check_{cls}_{stamp}.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, img)
        vis = gv.draw_grasps(img, dets, [], [], K, T_cam, self.spec)
        h = c.bin_half
        rim = [gv.project([b.point[0] + dx, b.point[1] + dy, c.bin_top], K, T_cam)
               for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))]
        cv2.polylines(vis, [np.int32(rim)], True, (255, 255, 255), 2)
        words = {"in": "들어감", "unchanged": "개수 그대로(가려졌거나 안 들어감)", "missing": "안 보임"}
        self.log(f"  확인: {cls} 통 안 {counts or '비어 있음'} → {words[verdict]}"
                 + (f", 다른 종류 섞임 {others}" if others else "")
                 + (" (공중 연습: 실제로 놓지 않았으니 안 보이는 게 정상)" if c.air > 0 else ""))
        return {"verdict": verdict, "counts": counts, "mixed": others, "image": path,
                "camera": np.round(T_cam[:3, 3], 1).tolist(), "vis": vis}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--host", default="192.168.10.100")
    a.add_argument("--speed", type=float, default=0.20)
    a.add_argument("--air", type=float, default=100.0, help="공중 연습 높이(mm). --real이면 0")
    a.add_argument("--real", action="store_true", help="잡는 높이까지 하강(진짜 그리퍼 필요)")
    a.add_argument("--tool-len", type=float, default=PickConfig.tool_len)
    a.add_argument("--tip-offset", type=float, nargs=2, default=list(pt.TIP_OFFSET), metavar=("DX", "DY"))
    a.add_argument("--bins", default=BINS_PATH)
    a.add_argument("--teach-bin", choices=list(DEFAULT_BINS), help="지금 도구 끝 자리를 이 통의 놓는 점으로 저장")
    a.add_argument("--delay", type=float, default=1.0, help="가짜 그리퍼 동작 시간(초)")
    a.add_argument("--model", default=None)
    a.add_argument("--conf", type=float, default=0.5)
    a.add_argument("--no-check", action="store_true", help="놓은 뒤 확인 자세(통 위에서 한 장)를 건너뜀")
    args = a.parse_args()
    c = PickConfig(tool_len=args.tool_len, air=0.0 if args.real else args.air, tip_offset=tuple(args.tip_offset),
                   check_drop=not args.no_check)
    gripper = gr.FakeGripper(args.delay)
    try:
        check_mode(args.real, gripper)
    except ValueError as exc:
        raise SystemExit(str(exc))

    session = hc.connect_robot(args.host, args.speed)
    if args.teach_bin:
        try:
            s = session.status()
            b = bin_from_flange(s.position, s.orientation, c)
            save_bins(args.bins, {args.teach_bin: b})
            print(f"{args.teach_bin} 통 놓는 점 저장: {np.round(b.point, 1).tolist()}, rz {b.rz:.1f} → {args.bins}")
        finally:
            session.shutdown()
            session.close()
        return

    import grasp_view as gv
    bins = load_bins(args.bins)
    model = args.model or gv.MODEL
    log_path = os.path.join(HERE, "output", "pick_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"모드: {'실제 하강' if args.real else f'공중 연습(+{c.air:.0f}mm)'}, 도구 {c.tool_len:.0f}mm, "
          f"속도 {args.speed * 100:.0f}%, 통: " + ", ".join(f"{k} {np.round(v.point, 0).tolist()}" for k, v in bins.items()))
    cam = cp.RGBDCamera()
    cell = PickCell(session, cam, gripper, c, bins, model, args.conf)
    home, home_T = cell.home, cell.home_T
    mover = hc.Mover(session, stop_requested=hc.esc_pressed)
    cv2.namedWindow(WIN)
    at_home = cell.at_home

    def follow(poses):
        for T in poses:
            session.tick()
            if session.view().warnings:
                raise hc.Abort(session.view().warnings[0])
            mover.move(*hm.T_to_pose(T))

    def shoot():
        sh = cell.shoot()
        return sh.view, sh.grasps, sh.top

    def look_in_bin(cls):
        r = cell.look_in_bin(cls)
        cv2.imshow(WIN, cv2.resize(r.pop("vis"), None, fx=cp.SCALE, fy=cp.SCALE))
        cv2.waitKey(1)
        return r

    try:
        view, grasps, top = shoot() if at_home() else (np.zeros((1024, 1280, 3), np.uint8), [], -math.inf)
        while True:
            cv2.imshow(WIN, cv2.resize(view, None, fx=cp.SCALE, fy=cp.SCALE))
            act = cp.action_for_key(cv2.waitKeyEx(30))
            if act == "quit":
                return
            if act in ("home", "recapture"):
                if act == "home" and not at_home():
                    s = session.status()
                    steps = hm.interpolate(hm.pose_to_T(s.position, s.orientation), home_T, 0.0, hc.STEP_MM,
                                           hc.STEP_DEG)
                    problems = cp.check_path(steps, list(home[0]))
                    if problems:
                        print("홈 경로가 범위 밖:", "; ".join(problems), "→ 펜던트로 옮기세요")
                        continue
                    follow(steps)
                if at_home():
                    view, grasps, top = shoot()
                continue
            if act != "move":
                continue
            if not (at_home() and grasps):
                print("홈이 아니거나 잡을 물건이 없습니다")
                continue
            g = grasps[0]
            steps, problems = cell.plan(g, top)
            if problems:
                print("갈 수 없음:", "; ".join(problems[:3]))
                continue
            print(f"1번 {g.cls}({g.state}{f', 기울임 {g.tilt:+.0f}°' if g.tilt else ''}) 집어서 {g.cls} 통으로. Esc로 언제든 정지.")
            check = None
            for s in steps:
                print(f"  - {s.label}")
                if s.kind == "move":
                    follow(s.poses)
                elif s.kind == "open":
                    gripper.open(s.arg)
                elif s.kind == "close":
                    gripper.close(s.arg)
                else:
                    check = look_in_bin(s.arg)
            cp.write_log(log_path, {"time": datetime.now().isoformat(timespec="seconds"), "cls": g.cls,
                                    "state": g.state, "center": g.center.tolist(), "yaw": g.yaw,
                                    "tilt": g.tilt, "air": c.air, "gripper": gripper.log[-3:], "check": check})
            time.sleep(hc.SETTLE_SEC)
            view, grasps, top = shoot()
    except (hc.Abort, KeyboardInterrupt) as exc:
        session.stop()
        print("\n중단:", exc if str(exc) else "Ctrl+C")
    finally:
        session.shutdown()
        session.close()
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
