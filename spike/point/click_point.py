"""클릭하면 가리키기: 카메라 화면에서 한 점을 클릭하면 그리퍼가 그 점 바로 위로 가서 아래를 가리킨다.
높이: 그리퍼 손가락 끝이 목표 위 --clearance mm(기본 40). 플랜지 높이 = --tip(그리퍼 길이, 기본 80) + clearance.
수평: 그리퍼 끝이 플랜지 축에서 --tip-offset(플랜지 좌표, 기본 11-17 관찰값)만큼 벗어난 것을 보정한다.

순서
  1. 카메라(그룹 123)·로봇(속도 20%, 보고된 속도까지 확인) 연결. 홈은 spike/point/home.json(없거나 --set-home이면
     지금 자세를 저장). 홈이면 2D+뎁스를 찍어 창에 띄우고, 아니면 h/Space로 홈으로 가게 한다.
  2. 창에서 클릭 → 뎁스로 3D 점 → 베이스 좌표 → 목표 플랜지 자세와 검사 결과를 터미널·창에 보여 준다.
  3. 창에서 Enter → 80mm/20° 이하로 나눠 이동. (검사에 걸리면 움직이지 않는다)
  4. h 또는 Space → 홈으로 돌아가서 다시 찍는다. r → 홈에서 다시 찍기. Esc → 정지(이동 중) / 끝내기.
     한글 입력 상태(ㅗ, ㄱ)도 받는다.
  클릭과 Enter는 홈에서만 받는다(사진 찍을 때의 6축 각도로 계산하기 때문).

기록: spike/point/output/points_<시각>.jsonl (클릭마다 픽셀, 뎁스, 카메라·베이스 좌표, 목표, 결과)
비상정지 담당자가 반드시 옆에 있어야 한다. 카메라 앞면(프로젝터)을 들여다보지 말 것.

실행: .\.venv\Scripts\python.exe spike/point/click_point.py [--tip 80] [--clearance 40] [--speed 0.20]
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "..", "calib")
sys.path.insert(0, HERE)
sys.path.insert(0, CALIB)

import hand_eye_collect as hc  # noqa: E402  (카메라·로봇 연결, Mover를 같이 쓴다)
import handeye_math as hm  # noqa: E402
import pointing as pt  # noqa: E402

WIN = "click-point"
SCALE = 0.6           # 창 크기 배율
Z_FLOOR = 80.0        # 플랜지 높이 하한(mm, 베이스 좌표)
MAX_TRAVEL = 400.0    # 홈에서 목표까지 최대 거리(mm)
AT_HOME_MM = 2.0


HOME_PATH = os.path.join(HERE, "home.json")

# 한글 입력 상태에서는 h가 'ㅗ'(U+3157), r이 'ㄱ'(U+3131)로 들어온다(11-17 h가 안 먹음).
KEYS = {13: "move", 10: "move", 27: "quit",
        ord("h"): "home", ord("H"): "home", ord(" "): "home", 0x3157: "home",
        ord("r"): "recapture", ord("R"): "recapture", 0x3131: "recapture"}


def action_for_key(code):
    """정확히 일치하는 키만 받는다(아래 바이트만 보면 엉뚱한 키가 Enter로 읽힐 수 있다)."""
    if code is None or code < 0:
        return None
    return KEYS.get(code)


def load_home(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["position"], data["orientation"]


def save_home(path, position, orientation):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"position": list(position), "orientation": list(orientation)}, f, indent=1)


class RGBDCamera(hc.BoardCamera):
    def capture_rgbd(self):
        from mecheye.area_scan_3d_camera import ColorTypeOf2DCamera_Color, Frame2DAnd3D
        frame = Frame2DAnd3D()
        self._ok(self.cam.capture_2d_and_3d(frame), "2D+3D 촬영")
        f2 = frame.frame_2d()
        img = (f2.get_color_image() if f2.color_type() == ColorTypeOf2DCamera_Color
               else f2.get_gray_scale_image()).data().copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img, frame.frame_3d().get_depth_map().data().copy()


def check_path(steps, home):
    """경로의 모든 중간 자세도 범위 안인지."""
    for T in steps:
        problems = pt.check_pointing(T[:3, 3], Z_FLOOR, hc.MIN_REACH, hc.SAFE_MAX_REACH, home, MAX_TRAVEL)
        if problems:
            return problems
    return []


def move_along(mover, session, goal_T):
    s = session.status()
    for T in hm.interpolate(hm.pose_to_T(s.position, s.orientation), goal_T, 0.0, hc.STEP_MM, hc.STEP_DEG):
        mover.move(*hm.T_to_pose(T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--speed", type=float, default=0.20)
    ap.add_argument("--tip", type=float, default=80.0,
                    help="플랜지 끝면 → 그리퍼 손가락 끝 길이(mm). 11-17 그리퍼 약 80mm")
    ap.add_argument("--tip-offset", type=float, nargs=2, default=list(pt.TIP_OFFSET), metavar=("DX", "DY"),
                    help="그리퍼 끝이 플랜지 축에서 벗어난 정도(플랜지 좌표 mm). 기본값은 11-17 관찰(화면 오른쪽 5mm)")
    ap.add_argument("--clearance", type=float, default=40.0,
                    help="그리퍼 끝과 목표 사이 간격(mm, 20 이상). 11-17 플랜지 120mm(= 80 + 40)로 시험")
    ap.add_argument("--result", default=os.path.join(CALIB, "hand_eye_result.json"))
    ap.add_argument("--set-home", action="store_true", help="지금 자세를 새 홈으로 저장")
    args = ap.parse_args()
    try:
        args.hover = pt.flange_hover(args.tip, args.clearance)
    except ValueError as exc:
        raise SystemExit(str(exc))

    X, sign = pt.load_hand_eye(args.result)
    cam = RGBDCamera()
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
    home = None if args.set_home else load_home(HOME_PATH)
    if home is None:
        home = (list(st.position), list(st.orientation))
        save_home(HOME_PATH, *home)
        print(f"지금 자세를 홈으로 저장했습니다: {HOME_PATH}")
    home_pos, home_ori = home
    home_T = hm.pose_to_T(home_pos, home_ori)
    print(f"홈: {np.round(home_pos, 1).tolist()} {np.round(home_ori, 1).tolist()}, tip {args.tip:g} + 간격 {args.clearance:g} = 플랜지 {args.hover:g}mm, 끝 오프셋 {args.tip_offset}, "
          f"속도 {args.speed * 100:.0f}%")
    print("키(창에서): Enter 이동, h 또는 Space 홈, r 다시 찍기, Esc 정지/끝. 한글 입력 상태여도 됩니다.")
    out_dir = os.path.join(HERE, "output")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "points_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jsonl")
    mover = hc.Mover(session, stop_requested=hc.esc_pressed)

    clicked = {"uv": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked["uv"] = (int(round(x / SCALE)), int(round(y / SCALE)))

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)

    def at_home():
        return math.dist(session.status().position, home_pos) <= AT_HOME_MM

    def snapshot():
        s = session.status()
        img, depth = cam.capture_rgbd()
        print("사진 찍음. 가리킬 곳을 클릭하세요.")
        return s, img, depth

    def go_home():
        s = session.status()
        steps = hm.interpolate(hm.pose_to_T(s.position, s.orientation), home_T, 0.0, hc.STEP_MM, hc.STEP_DEG)
        problems = check_path(steps, home_pos)
        if problems:
            print("홈으로 가는 경로가 범위를 벗어나 움직이지 않습니다:", "; ".join(problems), "→ 펜던트로 옮기세요")
            return False
        print(f"홈으로 갑니다 ({len(steps)}번 나눔).")
        try:
            for T in steps:
                mover.move(*hm.T_to_pose(T))
        except hc.Rejected as exc:
            raise hc.Abort(f"홈으로 가는 명령이 거부됐습니다({exc}). 펜던트로 옮기세요") from exc
        time.sleep(hc.SETTLE_SEC)
        return True

    shot = img = depth = None
    if at_home():
        shot, img, depth = snapshot()
    else:
        print(f"지금 자세가 홈이 아닙니다(홈에서 {math.dist(st.position, home_pos):.0f}mm). "
              "창에서 h 또는 Space를 누르면 홈으로 갑니다.")
    plan, handled = None, None
    while True:
        session.tick()
        for line in session.drain_notices():
            print("로봇:", line)
        if session.view().warnings:
            raise hc.Abort(session.view().warnings[0])

        if img is not None and clicked["uv"] is not None and clicked["uv"] != handled:
            handled = clicked["uv"]
            plan = make_plan(handled, depth, shot, cam.K, X, sign, args.hover, home_pos, home_T,
                             offset=args.tip_offset)
            print_plan(plan)

        view = img.copy() if img is not None else np.zeros((1024, 1280, 3), np.uint8)
        if plan:
            u, v = plan["pixel"]
            color = (0, 255, 0) if plan["ok"] else (0, 0, 255)
            cv2.drawMarker(view, (u, v), color, cv2.MARKER_CROSS, 40, 3)
            label = (f"base {np.round(plan['base'], 0).astype(int).tolist()}  "
                     f"{'Enter = move' if plan['ok'] else 'BLOCKED'}" if plan.get("base") is not None
                     else "no depth here")
            cv2.putText(view, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
        if not at_home():
            cv2.putText(view, "away from home: h / Space = go home", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 255, 255), 3, cv2.LINE_AA)
        cv2.imshow(WIN, cv2.resize(view, None, fx=SCALE, fy=SCALE))
        code = cv2.waitKeyEx(30)
        action = action_for_key(code)
        if code >= 0 and action is None:
            print(f"(이 키는 쓰지 않습니다: 코드 {code:#x})")

        if action == "quit":
            print("끝냅니다.")
            return
        if action == "move":
            if not (plan and plan["ok"]):
                continue
            if not at_home():
                print("홈이 아닙니다. h(또는 Space)로 돌아간 뒤 다시 클릭하세요.")
                continue
            print(f"이동: {np.round(plan['target_pos'], 1).tolist()} ({plan['steps']}번 나눔)")
            record = dict(plan, time=datetime.now().isoformat(timespec="seconds"))
            try:
                move_along(mover, session, hm.pose_to_T(plan["target_pos"], plan["target_ori"]))
                s = session.status()
                record["arrived"] = {"position": list(s.position), "orientation": list(s.orientation),
                                     "joint": list(s.joint)}
                print(f"도착: {np.round(s.position, 1).tolist()}. 확인 후 h(또는 Space)로 홈에 돌아갑니다.")
            except hc.Rejected as exc:
                record["rejected"] = str(exc)
                print(f"컨트롤러가 거부했습니다(움직이지 않음): {exc}. h(또는 Space)로 홈에 돌아가세요.")
            write_log(log_path, record)
            plan, handled, clicked["uv"] = None, None, None
        elif action == "home":
            if at_home():
                print("이미 홈입니다.")
                continue
            if go_home():
                shot, img, depth = snapshot()
                plan, handled, clicked["uv"] = None, None, None
        elif action == "recapture":
            if not at_home():
                print("홈에서만 다시 찍습니다. h(또는 Space)로 돌아가세요.")
                continue
            shot, img, depth = snapshot()
            plan, handled, clicked["uv"] = None, None, None


def make_plan(uv, depth, shot, K, X, sign, hover, home_pos, home_T, offset=(0.0, 0.0)):
    u, v = uv
    plan = {"pixel": [u, v], "ok": False, "base": None}
    z = pt.depth_at(depth, u, v)
    if z is None:
        plan["problems"] = ["이 점에는 뎁스가 없습니다(검은 곳, 반사, 가장자리). 다른 곳을 클릭하세요"]
        return plan
    p_cam = pt.pixel_to_cam(u, v, z, K)
    T_flange = hm.pose_to_T(shot.position, shot.orientation)
    p_base = pt.cam_to_base(p_cam, T_flange, shot.joint[5], X, sign)
    pos, ori = pt.pointing_pose(p_base, hover, shot.orientation[2], offset)
    steps = hm.interpolate(home_T, hm.pose_to_T(pos, ori), 0.0, hc.STEP_MM, hc.STEP_DEG)
    problems = check_path(steps, home_pos)
    plan.update(depth=z, cam=p_cam.tolist(), base=p_base.tolist(), target_pos=pos, target_ori=ori,
                tip_offset=[float(v) for v in offset],
                steps=len(steps), problems=problems, ok=not problems,
                shot={"position": list(shot.position), "orientation": list(shot.orientation),
                      "joint": list(shot.joint)})
    return plan


def print_plan(plan):
    u, v = plan["pixel"]
    if plan.get("base") is None:
        print(f"클릭 ({u}, {v}): {plan['problems'][0]}")
        return
    print(f"클릭 ({u}, {v}): 뎁스 {plan['depth']:.1f}mm → 베이스 {np.round(plan['base'], 1).tolist()} → "
          f"플랜지 목표 {np.round(plan['target_pos'], 1).tolist()} ({plan['steps']}번 나눔)")
    if plan["problems"]:
        print("  움직이지 않음:", "; ".join(plan["problems"]))
    else:
        print("  창에서 Enter를 누르면 이동합니다.")


def write_log(path, record):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=conv) + "\n")


if __name__ == "__main__":
    main()
