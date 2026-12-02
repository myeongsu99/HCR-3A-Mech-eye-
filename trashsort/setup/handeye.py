"""손눈 보정(eye-in-hand): 로봇이 보정판 둘레 자세를 돌며 찍고, 손 좌표 → 카메라 변환 X를 푼다.

- 회전: HCR-3A의 rx, ry, rz [deg]는 R = Rz·Ry·Rx. 위치는 플랜지 기준.
- 자세 계획: 플랜지 Z축 위, 보정판 깊이에 있는 점을 회전 중심으로 돌린다(보정판이 계속 화면에 남음).
- 풀이: AX = XB, Park·Andreff. 결과 X: T_base_cam = T_hand · X.
- 카메라를 6축 하우징에 달면 6축과 같이 돌지 않는다: 손 좌표 = 플랜지 · Rz(−sign·q6). 장착 방식은 수집 때
  6축만 돌려 확인하고(mount_check), 세 방식(flange, wrist+, wrist−) 중 흩어짐이 가장 작은 것과 비교한다.
"""
import json
import math
import os
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..core import geometry as geo
from ..core.cell import MIN_REACH, SAFE_MAX_REACH
from ..core.motion import STEP_DEG, STEP_MM, Abort, Rejected
from . import board as bd

MIN_CORNERS = 12
MAX_RMS = 1.0            # 재투영 오차(px)가 이보다 크면 그 사진은 버림
SPIN_DEG = 10.0          # 장착 확인: 6축만 돌림
UP_MM = 10.0             # 좌표 기준 확인: 위로
PASS_MM = 2.0            # 합격: 보정판 위치 흩어짐
PASS_DEG = 1.0            # 회전 흩어짐 = 가장 크게 벗어난 자세의 각도(실측 보정 0.53–0.73°)
CAM_OFFSET = -105.0      # 플랜지 면 → 카메라 광학 중심(플랜지 Z, mm). 회전 중심 깊이에만 쓴다
Z_DROP = 150.0           # 시작 높이보다 이만큼 아래로는 가지 않는다


@dataclass(frozen=True)
class View:
    direction: float  # 기울이는 축의 방향 (플랜지 XY 평면에서, deg)
    tilt: float       # 기울기 (deg)
    spin: float       # 플랜지 Z축 회전 (deg)
    dz: float         # 보정판 쪽으로 다가가는 거리 (mm, +면 가까워짐)


def default_views() -> List[View]:
    """원을 따라 도는 순서로 16개. 기울기 8–28°, 거리 0–80mm 가까이.
    화면 회전(spin)은 쓰지 않는다: 플랜지 Z축 회전은 6축만 돌리고, 카메라는 6축 하우징에 달려 있어 그대로다."""
    ring = [View(d, 20.0, 0.0, 0.0 if i % 2 == 0 else 40.0) for i, d in enumerate(range(0, 360, 45))]
    wide = [View(22.5 + 90 * k, 28.0, 0.0, 20.0) for k in range(4)]
    extra = [View(90.0, 8.0, 0.0, 80.0), View(200.0, 15.0, 0.0, 30.0),
             View(135.0, 12.0, 0.0, 60.0), View(315.0, 12.0, 0.0, 60.0)]
    return ring + wide + extra


def view_pose(start: np.ndarray, depth: float, view: View) -> np.ndarray:
    axis = [math.cos(math.radians(view.direction)), math.sin(math.radians(view.direction)), 0.0]
    R = np.eye(4)
    R[:3, :3] = geo._axis_angle(axis, math.radians(view.tilt)) @ geo._rz(math.radians(view.spin))
    p = geo._trans([0, 0, depth])
    return start @ p @ R @ np.linalg.inv(p) @ geo._trans([0, 0, view.dz])


def check_targets(targets: Sequence[np.ndarray], z_floor: float, max_reach: float,
                  min_reach: float = 0.0) -> List[Tuple[int, str]]:
    """min_reach: 베이스 축에 너무 가까우면 컨트롤러가 특이점으로 거부한다(11-17 실물, 151mm 거부)."""
    problems = []
    for i, T in enumerate(targets):
        x, y, z = T[:3, 3]
        r = math.hypot(x, y)
        if z < z_floor:
            problems.append((i, f"플랜지 높이 {z:.0f}mm < 하한 {z_floor:.0f}mm"))
        elif r > max_reach:
            problems.append((i, f"수평 거리 {r:.0f}mm > {max_reach:.0f}mm"))
        elif r < min_reach:
            problems.append((i, f"수평 거리 {r:.0f}mm < {min_reach:.0f}mm (베이스 가까이 특이점)"))
    return problems


@dataclass
class Planned:
    wanted: View                 # 원래 계획한 자세
    view: Optional[View]         # 범위에 맞춰 기울기를 줄인 자세 (못 맞추면 None)
    T: Optional[np.ndarray]      # 플랜지 목표 자세
    note: str = ""


def plan_views(start: np.ndarray, depth: float, views: Sequence[View], z_floor: float, max_reach: float,
               min_reach: float, min_tilt: float = 8.0, tilt_step: float = 2.0) -> List[Planned]:
    """자세마다 범위(높이 하한, 수평 거리 min~max)를 벗어나면 기울기를 tilt_step씩 줄여 맞춘다.
    11-17 실물: 이 높이에서 수평 반경 약 200–470mm 밖은 컨트롤러가 특이점으로 거부했다."""
    out = []
    for view in views:
        tilt, last = view.tilt, None
        while True:
            v = replace(view, tilt=tilt)
            T = view_pose(start, depth, v)
            problems = check_targets([T], z_floor, max_reach, min_reach)
            if not problems:
                note = "" if tilt == view.tilt else f"기울기 {view.tilt:g}→{tilt:g}°"
                out.append(Planned(view, v, T, note))
                break
            last = problems[0][1]
            if tilt <= min_tilt or tilt <= 0:
                out.append(Planned(view, None, None, last))
                break
            tilt = max(min_tilt, tilt - tilt_step)
    return out


def route(a: np.ndarray, b: np.ndarray, via: np.ndarray, depth: float, ok: Callable[[np.ndarray], bool],
          max_mm: float, max_deg: float) -> Optional[List[np.ndarray]]:
    """a→b 중간 자세가 모두 ok면 바로, 아니면 via를 거쳐서. 둘 다 안 되면 None."""
    direct = geo.interpolate(a, b, depth, max_mm, max_deg)
    if all(ok(s) for s in direct):
        return direct
    detour = geo.interpolate(a, via, depth, max_mm, max_deg) + geo.interpolate(via, b, depth, max_mm, max_deg)
    if all(ok(s) for s in detour):
        return detour
    return None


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


def _solve_one(samples: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Dict:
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


def hand_samples(records, mount: str):
    """records: (T_base_flange, q6_deg, T_cam_board) → solve()에 넣을 (T_base_hand, T_cam_board)."""
    sign = geo.MOUNTS[mount]
    return [(T_bf if sign is None else geo.wrist_T(T_bf, q6, sign), T_cb) for T_bf, q6, T_cb in records]


def solve_mount(records, mounts: Sequence[str] = tuple(geo.MOUNTS)) -> Dict:
    """장착 방식마다 풀고 흩어짐이 가장 작은 것을 고른다. 실패한 방식은 results에서 빠진다."""
    results = {}
    for mount in mounts:
        try:
            results[mount] = _solve_one(hand_samples(records, mount))
        except ValueError:
            pass
    if not results:
        raise ValueError("모든 장착 방식에서 풀지 못했습니다")

    def spread_of(m):
        r = results[m]
        return r["methods"][r["best"]]["spread_mm"]
    return {"mount": min(results, key=spread_of), "results": results}


def visit_all(targets, mover, current_T, arrive, depth, max_skips=3, log=print):
    """targets: [(이름, [경유 자세..., 목표 T])]. 지금 실제 자세에서 경유점을 차례로 나눠 이동하고 arrive(이름)을 부른다.
    컨트롤러가 거부한 자세는 건너뛴다(거부 = 실행 안 됨). 연속 max_skips개 거부면 중단. 반환: 건너뛴 이름."""
    skipped, streak = [], 0
    for name, waypoints in targets:
        try:
            for T in waypoints:
                for step in geo.interpolate(current_T(), T, depth, STEP_MM, STEP_DEG):
                    mover.move(*geo.T_to_pose(step))
        except Rejected as exc:
            skipped.append(name)
            streak += 1
            log(f"  {name}: 컨트롤러가 거부해 건너뜀 ({exc})")
            if streak >= max_skips:
                raise Abort(f"연속 {streak}개 자세가 거부됐습니다") from exc
            continue
        streak = 0
        arrive(name)
    return skipped


def spin_check(q6_before, q6_after, tvec_before, tvec_after, deg):
    """플랜지만 deg만큼 돌린 결과. sign: 6축 각도가 +deg면 1, −deg면 −1, 맞지 않으면 None.
    mount: 보정판이 카메라에서 그대로면 'wrist'(카메라가 6축 하우징에 있음), 움직였으면 'flange', 못 찍었으면 None."""
    dq = (q6_after - q6_before + 180.0) % 360.0 - 180.0
    sign = (1 if dq > 0 else -1) if abs(abs(dq) - deg) <= 2.0 else None
    if tvec_before is None or tvec_after is None:
        mount, moved = None, None
    else:
        moved = float(np.linalg.norm(np.subtract(tvec_after, tvec_before)))
        mount = "wrist" if moved < 3.0 else "flange"
    return {"q6_change": dq, "sign": sign, "camera_moved_mm": moved, "mount": mount}


def frame_check_error(before, after, dz):
    delta = np.subtract(after, before)
    if np.linalg.norm(delta - [0, 0, dz]) > 2.0:
        return (f"위로 {dz:g}mm 명령에 실제 이동 {np.round(delta, 1).tolist()}mm. "
                "move_linear 기준이 플랜지가 아닌 것 같습니다")
    return None


FORMULAS = {
    "flange": "T_base_cam = T_base_flange * X",
    "wrist+": "T_base_cam = T_base_flange * Rz(-q6) * X",
    "wrist-": "T_base_cam = T_base_flange * Rz(+q6) * X",
}


def recorded_mount(mount_check):
    """수집 때 장착 확인 결과 → MOUNTS 이름. 알 수 없으면 None."""
    if not mount_check:
        return None
    if mount_check.get("mount") == "flange":
        return "flange"
    if mount_check.get("mount") == "wrist" and mount_check.get("sign") in (1, -1):
        return "wrist+" if mount_check["sign"] == 1 else "wrist-"
    return None


def leave_one_out(samples, method):
    """자세 하나를 뺄 때 흩어짐이 얼마나 줄어드는지. 크게 줄면 그 자세가 의심스럽다."""
    out = []
    for k in range(len(samples)):
        rest = samples[:k] + samples[k + 1:]
        try:
            out.append(_solve_one(rest)["methods"][method]["spread_mm"])
        except (ValueError, KeyError):
            out.append(float("nan"))
    return out


# ---------------- 수집 ----------------

def plan(start_T: np.ndarray, depth: float, z_floor: float) -> List[Tuple[str, List[np.ndarray]]]:
    """→ [(이름 v01…, [경유…, 목표])]. 범위 밖 자세는 기울기를 줄이고, 못 맞추면 뺀다."""
    def ok(T):
        return not check_targets([T], z_floor, SAFE_MAX_REACH, MIN_REACH)
    out, prev = [], start_T
    for i, p in enumerate(plan_views(start_T, depth, default_views(), z_floor, SAFE_MAX_REACH, MIN_REACH)):
        steps = None if p.T is None else route(prev, p.T, start_T, depth, ok, STEP_MM, STEP_DEG)
        if steps is None:
            continue
        via = not all(ok(s) for s in geo.interpolate(prev, p.T, depth, STEP_MM, STEP_DEG))
        out.append((f"v{i + 1:02d}", [start_T, p.T] if via else [p.T]))
        prev = p.T
    return out


def _spec_dict(spec) -> dict:
    return {"cols": spec.cols, "rows": spec.rows, "square_mm": spec.square_mm, "marker_mm": spec.marker_mm,
            "dictionary": spec.dictionary}


def collect(robot, camera, spec, mover, out_dir: str, settle: float = 1.0, log=print,
            progress: Optional[Callable[[int, int], None]] = None, sleep=time.sleep) -> dict:
    """시작 자세(지금)에서 보정판을 찾고 → 좌표 기준 확인 → 장착 확인 → 계획 자세 방문 → 시작 자세로.
    사진과 samples.json을 out_dir에 남기고 그 내용을 돌려준다. 이상하면 Abort."""
    K = np.asarray(camera.K, np.float64)
    dist = getattr(camera, "dist", None)
    os.makedirs(out_dir, exist_ok=True)

    def look():
        f = camera.capture()
        return f.rgb, bd.detect(f.rgb, spec, K, dist)

    s = robot.state()
    start_T = geo.pose_to_T(s.position, s.orientation)
    img, det = look()
    if det["corners"] < MIN_CORNERS:
        raise Abort(f"보정판 코너가 {det['corners']}개뿐입니다(최소 {MIN_CORNERS}). 보정판이 화면 가운데 오게 옮기세요")
    w, h = spec.size_mm
    board_z = float((det["T_cam_board"] @ [w / 2, h / 2, 0, 1])[2])
    depth = board_z + CAM_OFFSET
    targets = plan(start_T, depth, start_T[2, 3] - Z_DROP)
    total = len(targets) + 1
    log(f"보정판 코너 {det['corners']}개, 깊이 {board_z:.0f}mm → 자세 {len(targets)}개")

    pos0, ori0 = list(s.position), list(s.orientation)
    after = mover.move([pos0[0], pos0[1], pos0[2] + UP_MM], ori0)
    err = frame_check_error(pos0, after.position, UP_MM)
    if err:
        raise Abort(err)
    mover.move(pos0, ori0)

    def board_tvec():
        sleep(settle)
        d = look()[1]
        return d["T_cam_board"][:3, 3].tolist() if d["corners"] >= MIN_CORNERS else None
    q6_before, tvec_before = robot.state().joint[5], board_tvec()
    mover.move(*geo.T_to_pose(start_T @ geo.rotz_T(SPIN_DEG)))
    tvec_after = board_tvec()
    mount_check = spin_check(q6_before, robot.state().joint[5], tvec_before, tvec_after, SPIN_DEG)
    mover.move(pos0, ori0)
    log(f"장착 확인: 6축 {mount_check['q6_change']:+.1f}°, 보정판 이동 {mount_check['camera_moved_mm']} → {mount_check['mount']}")

    pos, ori = geo.T_to_pose(start_T)
    data = {"board": _spec_dict(spec), "K": K.tolist(), "dist": None if dist is None else np.asarray(dist).tolist(),
            "start": {"position": pos, "orientation": ori}, "pivot_depth": depth, "mount_check": mount_check,
            "euler": "R = Rz*Ry*Rx (deg), position = flange (mm)", "samples": []}
    done = [0]

    def record(name):
        sleep(settle)
        st = robot.state()
        image, d = look()
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), image)
        ok = d["corners"] >= MIN_CORNERS and d.get("rms", 99.0) < MAX_RMS
        if ok:
            rvec = cv2.Rodrigues(d["T_cam_board"][:3, :3])[0].ravel().tolist()
            data["samples"].append({"name": name, "position": list(st.position), "orientation": list(st.orientation),
                                    "joint": list(st.joint), "corners": d["corners"], "rms": d["rms"], "rvec": rvec,
                                    "tvec": d["T_cam_board"][:3, 3].tolist(), "image": f"{name}.png"})
        log(f"  {name}: 코너 {d['corners']}, 재투영 {d.get('rms', float('nan')):.2f}px → {'저장' if ok else '건너뜀'}")
        with open(os.path.join(out_dir, "samples.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        done[0] += 1
        if progress:
            progress(done[0], total)

    def current_T():
        st = robot.state()
        return geo.pose_to_T(st.position, st.orientation)

    record("v00")
    skipped = visit_all(targets, mover, current_T, record, depth, log=log)
    for T in geo.interpolate(current_T(), start_T, depth, STEP_MM, STEP_DEG):
        mover.move(*geo.T_to_pose(T))
    if progress:
        progress(total, total)
    log(f"수집 끝: 자세 {len(data['samples'])}개 (건너뜀: {', '.join(skipped) or '없음'})")
    return data


# ---------------- 계산 ----------------

def _records(data):
    records, names = [], []
    for s in data["samples"]:
        T_cb = np.eye(4)
        T_cb[:3, :3], _ = cv2.Rodrigues(np.array(s["rvec"], np.float64))
        T_cb[:3, 3] = s["tvec"]
        records.append((geo.pose_to_T(s["position"], s["orientation"]), float(s["joint"][5]), T_cb))
        names.append(s["name"])
    return names, records


def solve(data: dict) -> dict:
    """samples.json 내용 → 장착 방식·풀이 방법·X·흩어짐·합격, 자세별 차이와 하나 뺀 흩어짐."""
    names, records = _records(data)
    out = solve_mount(records)
    recorded = recorded_mount(data.get("mount_check"))
    mount = recorded if recorded in out["results"] else out["mount"]
    result = out["results"][mount]
    best = result["best"]
    m = result["methods"][best]
    samples = hand_samples(records, mount)
    boards = board_in_base(samples, m["X"])
    center = np.mean([B[:3, 3] for B in boards], axis=0)
    U, _, Vt = np.linalg.svd(sum(B[:3, :3] for B in boards))
    board_T = np.eye(4)
    board_T[:3, :3], board_T[:3, 3] = U @ Vt, center
    loo = leave_one_out(samples, best) if len(samples) > 4 else [float("nan")] * len(samples)
    return {"mount": mount, "method": best, "X": m["X"], "spread_mm": float(m["spread_mm"]),
            "spread_deg": float(m["spread_deg"]),
            "passed": bool(m["spread_mm"] <= PASS_MM and m["spread_deg"] <= PASS_DEG),
            "mount_recorded": recorded, "mount_by_spread": out["mount"],
            "per_pose": [{"name": n, "mm": float(np.linalg.norm(B[:3, 3] - center)), "without": float(l)}
                         for n, B, l in zip(names, boards, loo)],
            "board_T": board_T, "samples": len(records)}


def write_hand_eye(path: str, result: dict) -> None:
    pos, ori = geo.T_to_pose(result["X"])
    out = {"mount": result["mount"], "q6_sign": geo.MOUNTS[result["mount"]], "formula": FORMULAS[result["mount"]],
           "method": result["method"],
           "hand_to_camera": {"position": pos, "orientation": ori, "matrix": np.asarray(result["X"]).tolist()},
           "spread_mm": result["spread_mm"], "spread_deg": result["spread_deg"], "passed": result["passed"],
           "samples": result["samples"], "note": "q6 = 6축 각도(deg). 회전은 R = Rz*Ry*Rx (deg), 위치 mm"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
