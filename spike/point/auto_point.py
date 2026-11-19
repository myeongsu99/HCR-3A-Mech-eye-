"""자동으로 물건 찾아 가리키기: 홈에서 찍은 뎁스로 작업대 위 물건을 찾고, Enter 한 번이면 물건마다 위로 가서 가리킨다.

순서
  1. 카메라(그룹 123)·로봇(속도 20%, 보고된 속도 확인) 연결. 홈은 click_point와 같은 spike/point/home.json.
  2. 홈에서 2D+뎁스 → 작업대 평면 → 그 위 덩어리 = 물건(find_objects.py). 창에 번호와 테두리, 터미널에 표.
  3. 창에서 Enter → 홈에서 가까운 물건부터 차례로: 그리퍼 끝이 윗면 위 --clearance mm가 되게 가서 --dwell초 멈춤.
     물건 사이는 "가장 높은 물건 윗면 + hover" 높이로 올라가서 옮겨 간다(가운데 높은 물건에 부딪히지 않게).
     다 돌면 홈으로 돌아와서 다시 찍는다(물건을 옮기고 또 Enter).
  4. r 다시 찍기, h/Space 홈, Esc 정지(이동 중) / 끝내기. 한글 입력 상태(ㅗ, ㄱ)도 받는다.

빼는 물건: 화면 가장자리에 걸린 것, 15mm보다 작은 것, 갈 수 없는 곳(반경 200–440mm 밖, 홈에서 400mm 넘게,
플랜지 높이 80mm 미만). 높이 5mm 이하는 물건으로 보지 않는다. 반짝이거나 투명하거나 아주 까만 물건은 뎁스가 비어 잘 안 잡힌다.

기록: spike/point/output/auto_<시각>.jsonl
비상정지 담당자가 반드시 옆에 있어야 한다. 카메라 앞면(프로젝터)을 들여다보지 말 것.

실행: .\.venv\Scripts\python.exe spike/point/auto_point.py [--tip 80] [--clearance 40] [--dwell 2] [--speed 0.20]
"""
import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Sequence, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "..", "calib")
sys.path.insert(0, HERE)
sys.path.insert(0, CALIB)

import click_point as cp  # noqa: E402  (홈, 촬영, 경로 검사, 키, 기록을 같이 쓴다)
import find_objects as fo  # noqa: E402
import hand_eye_collect as hc  # noqa: E402
import handeye_math as hm  # noqa: E402
import pointing as pt  # noqa: E402

WIN = "auto-point"


@dataclass
class Stop:
    number: int
    obj: fo.Found
    pos: List[float]
    ori: List[float]
    steps: List[np.ndarray]          # 직전 자리(홈 또는 앞 물건)에서 여기까지 나눈 자세들


@dataclass
class Tour:
    stops: List[Stop]
    skipped: List[Tuple[fo.Found, List[str]]]
    back: List[np.ndarray]           # 마지막 물건 → 홈
    transit_z: float


def _at_z(T: np.ndarray, z: float) -> np.ndarray:
    T = T.copy()
    T[2, 3] = z
    return T


def leg(a: np.ndarray, b: np.ndarray, transit_z: float) -> List[np.ndarray]:
    """a → b. 둘 중 transit_z보다 낮은 쪽은 그 자리에서 transit_z까지 수직으로 오르내린다."""
    points = []
    if a[2, 3] < transit_z:
        points.append(_at_z(a, transit_z))
    if b[2, 3] < transit_z:
        points.append(_at_z(b, transit_z))
    points.append(b)
    steps, prev = [], a
    for p in points:
        steps += hm.interpolate(prev, p, 0.0, hc.STEP_MM, hc.STEP_DEG)
        prev = p
    return steps


def plan_tour(objects: Sequence[fo.Found], home_T: np.ndarray, hover: float,
              offset: Sequence[float] = (0.0, 0.0)) -> Tour:
    """홈에서 가장 가까운 물건부터 차례로(매번 지금 자리에서 가장 가까운 것). 갈 수 없는 물건은 skipped."""
    home_pos = home_T[:3, 3].tolist()
    rz = round(hm.T_to_pose(home_T)[1][2], 6)       # 행렬에서 되읽은 부동소수 오차 제거
    transit_z = max((o.top for o in objects), default=-math.inf) + hover

    def path(a, b):
        steps = leg(a, b, transit_z)
        problems = cp.check_path(steps, home_pos)
        if not problems:
            return steps, []
        via = leg(a, home_T, transit_z) + leg(home_T, b, transit_z)       # 바로 못 가면 홈을 거쳐서
        return (via, []) if not cp.check_path(via, home_pos) else (None, problems)

    remaining = [o for o in objects if o.ok]
    stops, skipped, here = [], [], home_T
    while remaining:
        o = min(remaining, key=lambda c: math.hypot(c.center[0] - here[0, 3], c.center[1] - here[1, 3]))
        remaining.remove(o)
        pos, ori = pt.pointing_pose(o.center, hover, rz, offset)
        goal = hm.pose_to_T(pos, ori)
        steps, problems = path(here, goal)
        if steps is None:
            skipped.append((o, problems))
            continue
        stops.append(Stop(len(stops) + 1, o, pos, ori, steps))
        here = goal
    back = path(here, home_T)[0] or [] if stops else []
    return Tour(stops, skipped, back, transit_z)


def reach_mask(points: np.ndarray, rz: float, offset: Sequence[float] = (0.0, 0.0)) -> np.ndarray:
    """화소마다 그 점을 가리키는 플랜지 목표가 수평 반경 MIN_REACH–SAFE_MAX_REACH 안인지. 뎁스 없는 곳은 False."""
    shift = hm.euler_to_R(180.0, 0.0, rz) @ [offset[0], offset[1], 0.0]
    r = np.hypot(points[..., 0] - shift[0], points[..., 1] - shift[1])
    with np.errstate(invalid="ignore"):
        return (r >= hc.MIN_REACH) & (r <= hc.SAFE_MAX_REACH)


def draw(img: np.ndarray, scene: fo.Scene, tour: Tour, reachable: np.ndarray = None) -> np.ndarray:
    """찾은 물건: 초록 테두리 + 도는 순서 번호. 안 가는 물건: 빨간 테두리 + x. 갈 수 없는 곳은 어둡게."""
    view = img.copy()
    if reachable is not None:
        view[~reachable] = (view[~reachable] * 0.35).astype(view.dtype)
    numbers = {id(s.obj): s.number for s in tour.stops}
    for o in scene.objects:
        x, y, w, h = o.bbox
        n = numbers.get(id(o))
        color = (0, 255, 0) if n else (0, 0, 255)
        cv2.rectangle(view, (x, y), (x + w, y + h), color, 3)
        cv2.drawMarker(view, o.pixel, color, cv2.MARKER_CROSS, 30, 3)
        label = str(n) if n else "x"
        cv2.putText(view, label, (x, max(y - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4, cv2.LINE_AA)
    return view


def print_scene(scene: fo.Scene, tour: Tour):
    n = scene.normal
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    print(f"작업대 평면: 기울기 {tilt:.1f}°, 물건 후보 {len(scene.objects)}개, 갈 곳 {len(tour.stops)}개")
    for s in tour.stops:
        o = s.obj
        print(f"  {s.number}. 중심 {np.round(o.center, 1).tolist()}, 높이 {o.height:.0f}mm, "
              f"크기 {o.length:.0f}x{o.width:.0f}mm, 방향 {o.angle:.0f}° → 플랜지 {np.round(s.pos, 1).tolist()}")
    for o, problems in tour.skipped:
        print(f"  x 중심 {np.round(o.center, 1).tolist()}: 갈 수 없음 - {'; '.join(problems)}")
    for o in scene.objects:
        if not o.ok:
            print(f"  x 중심 {np.round(o.center, 1).tolist()}, 높이 {o.height:.0f}mm: {'; '.join(o.reasons)}")
    if tour.stops:
        print(f"  옮겨 다니는 높이: 플랜지 {tour.transit_z:.0f}mm. 창에서 Enter를 누르면 돕니다.")
    else:
        print("  갈 물건이 없습니다. 물건을 놓고 r로 다시 찍으세요.")


def object_record(o: fo.Found) -> dict:
    return {"pixel": list(o.pixel), "bbox": list(o.bbox), "center": o.center.tolist(), "top": o.top,
            "height": o.height, "length": o.length, "width": o.width, "angle": o.angle, "pixels": o.pixels,
            "reasons": o.reasons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--speed", type=float, default=0.20)
    ap.add_argument("--tip", type=float, default=80.0, help="플랜지 끝면 → 그리퍼 손가락 끝 길이(mm)")
    ap.add_argument("--tip-offset", type=float, nargs=2, default=list(pt.TIP_OFFSET), metavar=("DX", "DY"),
                    help="그리퍼 끝이 플랜지 축에서 벗어난 정도(플랜지 좌표 mm)")
    ap.add_argument("--clearance", type=float, default=40.0, help="그리퍼 끝과 물건 윗면 사이 간격(mm, 20 이상)")
    ap.add_argument("--dwell", type=float, default=2.0, help="물건마다 멈춰 있는 시간(초)")
    ap.add_argument("--min-height", type=float, default=fo.MIN_HEIGHT, help="작업대에서 이만큼 넘게 높아야 물건(mm)")
    ap.add_argument("--min-size", type=float, default=fo.MIN_SIZE, help="윗면 긴 쪽이 이보다 작으면 뺌(mm)")
    ap.add_argument("--result", default=os.path.join(CALIB, "hand_eye_result.json"))
    args = ap.parse_args()
    try:
        args.hover = pt.flange_hover(args.tip, args.clearance)
    except ValueError as exc:
        raise SystemExit(str(exc))

    X, sign = pt.load_hand_eye(args.result)
    cam = cp.RGBDCamera()
    session = hc.connect_robot(args.host, args.speed)
    try:
        run(args, cam, session, X, sign)
    except (hc.Abort, KeyboardInterrupt) as exc:
        session.stop()
        print("\n중단:", exc if str(exc) else "Ctrl+C")
    finally:
        session.shutdown()
        session.close()
        cam.close()
        cv2.destroyAllWindows()


def run(args, cam, session, X, sign):
    st = session.status()
    if st.moving:
        raise hc.Abort("로봇이 움직이는 중입니다. 멈춘 뒤 다시 실행하세요")
    home = cp.load_home(cp.HOME_PATH)
    if home is None:
        raise hc.Abort(f"홈이 없습니다({cp.HOME_PATH}). click_point.py --set-home으로 먼저 저장하세요")
    home_pos, home_ori = home
    home_T = hm.pose_to_T(home_pos, home_ori)
    print(f"홈: {np.round(home_pos, 1).tolist()}, 그리퍼 {args.tip:g} + 간격 {args.clearance:g} = 플랜지 "
          f"{args.hover:g}mm, 끝 오프셋 {args.tip_offset}, 멈춤 {args.dwell:g}초, 속도 {args.speed * 100:.0f}%")
    print("키(창에서): Enter 돌기, r 다시 찍기, h 또는 Space 홈, Esc 정지/끝. 한글 입력 상태여도 됩니다.")
    out_dir = os.path.join(HERE, "output")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "auto_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jsonl")
    mover = hc.Mover(session, stop_requested=hc.esc_pressed)
    cv2.namedWindow(WIN)

    def at_home():
        return math.dist(session.status().position, home_pos) <= cp.AT_HOME_MM

    def check_robot():
        session.tick()
        for line in session.drain_notices():
            print("로봇:", line)
        if session.view().warnings:
            raise hc.Abort(session.view().warnings[0])

    def detect():
        s = session.status()
        img, depth = cam.capture_rgbd()
        T_cam = (hm.pose_to_T(s.position, s.orientation) if sign is None
                 else hm.wrist_T(hm.pose_to_T(s.position, s.orientation), s.joint[5], sign)) @ X
        t0 = time.monotonic()
        try:
            scene = fo.find_objects(depth, cam.K, T_cam, args.min_height, args.min_size)
        except ValueError as exc:
            print("물건 찾기 실패:", exc)
            return img, None, None, None
        tour = plan_tour(scene.objects, home_T, args.hover, args.tip_offset)
        reachable = reach_mask(fo.depth_to_base(depth, cam.K, T_cam), home_ori[2], args.tip_offset)
        print(f"사진 찍고 찾음 ({time.monotonic() - t0:.1f}초).")
        print_scene(scene, tour)
        cp.write_log(log_path, {"time": datetime.now().isoformat(timespec="seconds"), "event": "detect",
                                "shot": {"position": list(s.position), "orientation": list(s.orientation),
                                         "joint": list(s.joint)},
                                "table_normal": scene.normal.tolist(), "table_offset": scene.offset,
                                "objects": [object_record(o) for o in scene.objects],
                                "tour": [{"number": t.number, "center": t.obj.center.tolist(), "target": t.pos}
                                         for t in tour.stops]})
        print("  창에서 어두운 곳은 로봇이 갈 수 없는 곳입니다(반경 200–440mm 밖). 물건은 밝은 곳에 두세요.")
        return img, scene, tour, reachable

    def follow(steps):
        try:
            for T in steps:
                mover.move(*hm.T_to_pose(T))
        except hc.Rejected as exc:
            raise hc.Abort(f"컨트롤러가 거부했습니다({exc}). 펜던트로 홈에 옮긴 뒤 다시 실행하세요") from exc

    def dwell(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            check_robot()
            if hc.esc_pressed():
                raise hc.Abort("Esc로 정지했습니다")
            time.sleep(0.03)

    def go_home():
        s = session.status()
        here = hm.pose_to_T(s.position, s.orientation)
        lift = max(s.position[2], tour.transit_z) if tour else s.position[2]
        steps = leg(here, home_T, lift)
        problems = cp.check_path(steps, home_pos)
        if problems:
            print("홈으로 가는 경로가 범위를 벗어나 움직이지 않습니다:", "; ".join(problems), "→ 펜던트로 옮기세요")
            return False
        print(f"홈으로 갑니다 ({len(steps)}번 나눔).")
        follow(steps)
        time.sleep(hc.SETTLE_SEC)
        return True

    img = scene = tour = reachable = None
    if at_home():
        img, scene, tour, reachable = detect()
    else:
        print(f"지금 자세가 홈이 아닙니다(홈에서 {math.dist(st.position, home_pos):.0f}mm). "
              "창에서 h 또는 Space를 누르면 홈으로 갑니다.")
    while True:
        check_robot()
        view = img if img is not None else np.zeros((1024, 1280, 3), np.uint8)
        if scene is not None:
            view = draw(view, scene, tour, reachable)
        if not at_home():
            view = view.copy()
            cv2.putText(view, "away from home: h / Space = go home", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 255, 255), 3, cv2.LINE_AA)
        cv2.imshow(WIN, cv2.resize(view, None, fx=cp.SCALE, fy=cp.SCALE))
        code = cv2.waitKeyEx(30)
        action = cp.action_for_key(code)
        if code >= 0 and action is None:
            print(f"(이 키는 쓰지 않습니다: 코드 {code:#x})")

        if action == "quit":
            print("끝냅니다.")
            return
        if action == "move":
            if not at_home():
                print("홈이 아닙니다. h(또는 Space)로 돌아간 뒤 다시 찍으세요.")
                continue
            if not (tour and tour.stops):
                print("갈 물건이 없습니다.")
                continue
            if not tour.back:
                print("마지막 물건에서 홈으로 돌아오는 경로가 범위를 벗어나 출발하지 않습니다. 물건 위치를 바꿔 보세요.")
                continue
            print(f"{len(tour.stops)}개를 돕니다. Esc로 언제든 정지.")
            for s in tour.stops:
                print(f"  {s.number}번으로 ({len(s.steps)}번 나눔)")
                follow(s.steps)
                time.sleep(hc.SETTLE_SEC)
                arrived = session.status()
                cp.write_log(log_path, {"time": datetime.now().isoformat(timespec="seconds"), "event": "arrive",
                                        "number": s.number, "center": s.obj.center.tolist(), "target": s.pos,
                                        "arrived": {"position": list(arrived.position),
                                                    "orientation": list(arrived.orientation),
                                                    "joint": list(arrived.joint)}})
                dwell(args.dwell)
            print(f"홈으로 돌아갑니다 ({len(tour.back)}번 나눔).")
            follow(tour.back)
            time.sleep(hc.SETTLE_SEC)
            img, scene, tour, reachable = detect()
        elif action == "home":
            if at_home():
                print("이미 홈입니다.")
                continue
            if go_home():
                img, scene, tour, reachable = detect()
        elif action == "recapture":
            if not at_home():
                print("홈에서만 다시 찍습니다. h(또는 Space)로 돌아가세요.")
                continue
            img, scene, tour, reachable = detect()


if __name__ == "__main__":
    main()
