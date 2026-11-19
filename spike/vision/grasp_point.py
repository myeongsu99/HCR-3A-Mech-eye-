"""잡을 자리 실물 확인(그리퍼 없이): 홈에서 찍기 → 학습 모델 → 잡을 자리 계산 → Enter면 가장 좋은 자리 위로 가서
6축을 손가락 닫는 방향으로 돌려 멈춘 뒤 홈으로 돌아와 다시 찍는다(실제 집기의 "한 번 집고 다시 찍기"와 같은 흐름).

내려가서 잡지는 않는다: 그리퍼 끝이 잡을 점 위 --clearance mm(기본 80)에서 멈춘다.
닫는 방향 = 플랜지 x축으로 가정(그리퍼를 달면 장착 각도에 맞춰 바꿀 것).
화면: 초록 사각형 = 걸림 없는 손가락 자리, 주황 = 밀어 넣기, x = 못 잡음. 1번이 이번에 갈 곳.
키(창): Enter 1번 위로 갔다 오기, r 다시 찍기, h/Space 홈, Esc 정지/끝.
비상정지 담당자가 반드시 옆에 있어야 한다. 카메라 앞면(프로젝터)을 들여다보지 말 것.

실행: .\\.venv\\Scripts\\python.exe spike/vision/grasp_point.py [--clearance 80] [--dwell 3] [--speed 0.20]
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "spike", "point"), os.path.join(REPO, "spike", "calib"), REPO]
import auto_point as ap  # noqa: E402
import click_point as cp  # noqa: E402
import find_objects as fo  # noqa: E402
import grasp_plan as gp  # noqa: E402
import grasp_view as gv  # noqa: E402
import hand_eye_collect as hc  # noqa: E402
import handeye_math as hm  # noqa: E402
import pointing as pt  # noqa: E402

WIN = "grasp-point"


def hover_plan(g, home_T, hover, offset):
    """→ (목표 위치, 목표 자세, 홈→목표 나눈 자세들, 목표→홈, 범위 문제). 6축은 손가락 방향(홈 rz ±90° 안)."""
    home_pos, home_ori = hm.T_to_pose(home_T)
    rz = gp.yaw_to_rz(g.yaw, round(home_ori[2], 6))
    pos, ori = pt.pointing_pose(g.center, hover, rz, offset)
    goal = hm.pose_to_T(pos, ori)
    out = hm.interpolate(home_T, goal, 0.0, hc.STEP_MM, hc.STEP_DEG)
    back = hm.interpolate(goal, home_T, 0.0, hc.STEP_MM, hc.STEP_DEG)
    return pos, ori, out, back, cp.check_path(out, list(home_pos)) or cp.check_path(back, list(home_pos))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--host", default="192.168.10.100")
    a.add_argument("--speed", type=float, default=0.20)
    a.add_argument("--tip", type=float, default=80.0, help="플랜지 끝면 → 지금 달린 도구 끝 길이(mm)")
    a.add_argument("--clearance", type=float, default=80.0, help="도구 끝과 잡을 점 사이(mm). 접근 높이")
    a.add_argument("--dwell", type=float, default=3.0)
    a.add_argument("--model", default=gv.MODEL)
    a.add_argument("--conf", type=float, default=0.5)
    args = a.parse_args()
    hover = pt.flange_hover(args.tip, args.clearance)
    home = cp.load_home(cp.HOME_PATH)
    if home is None:
        raise SystemExit(f"홈이 없습니다: {cp.HOME_PATH}")
    home_T = hm.pose_to_T(*home)
    spec = gp.GripperSpec()

    cam = cp.RGBDCamera()
    session = hc.connect_robot(args.host, args.speed)
    mover = hc.Mover(session, stop_requested=hc.esc_pressed)
    cv2.namedWindow(WIN)

    def at_home():
        return math.dist(session.status().position, home[0]) <= cp.AT_HOME_MM

    def follow(steps):
        for T in steps:
            session.tick()
            if session.view().warnings:
                raise hc.Abort(session.view().warnings[0])
            mover.move(*hm.T_to_pose(T))

    def shoot():
        s = session.status()
        img, depth = cam.capture_rgbd()
        T_cam = gv.camera_T(s.position, s.orientation, s.joint[5])
        valid = np.isfinite(depth) & (depth > 0)
        table = fo.fit_table(fo.depth_to_base(depth, cam.K, T_cam)[valid][::7])
        dets = gv.detect(img, args.model, args.conf)
        grasps, rejected = gp.plan(dets, depth, cam.K, T_cam, table, spec)
        print(f"검출 {len(dets)}개, 잡기 {len(grasps)}개")
        for n, g in enumerate(grasps, 1):
            print(f"  {n}. {g.cls:<14} {g.state:<5} 점수 {g.score:.2f} 잡을 점 {np.round(g.center, 1).tolist()} "
                  f"닫는 방향 {g.yaw:.0f}° 벌림 {g.open_w:.0f}mm")
        for i, why in rejected:
            print(f"  x {dets[i].cls}: {why}")
        return gv.draw_grasps(img, dets, grasps, rejected, cam.K, T_cam, spec), grasps

    try:
        view, grasps = shoot() if at_home() else (np.zeros((1024, 1280, 3), np.uint8), [])
        if not at_home():
            print("홈이 아닙니다. 창에서 h(또는 Space)로 홈에 간 뒤 r로 찍으세요.")
        while True:
            cv2.imshow(WIN, cv2.resize(view, None, fx=cp.SCALE, fy=cp.SCALE))
            act = cp.action_for_key(cv2.waitKeyEx(30))
            if act == "quit":
                return
            if act == "home":
                s = session.status()
                steps = hm.interpolate(hm.pose_to_T(s.position, s.orientation), home_T, 0.0, hc.STEP_MM, hc.STEP_DEG)
                problems = cp.check_path(steps, list(home[0]))
                if problems:
                    print("홈 경로가 범위를 벗어나 움직이지 않습니다:", "; ".join(problems), "→ 펜던트로 옮기세요")
                    continue
                follow(steps)
                view, grasps = shoot()
            elif act == "recapture":
                if at_home():
                    view, grasps = shoot()
                else:
                    print("홈에서만 찍습니다")
            elif act == "move":
                if not (at_home() and grasps):
                    print("홈이 아니거나 잡을 물건이 없습니다")
                    continue
                g = grasps[0]
                pos, ori, out, back, problems = hover_plan(g, home_T, hover, pt.TIP_OFFSET)
                if problems:
                    print("갈 수 없음:", "; ".join(problems))
                    continue
                print(f"1번({g.cls}) 위로: 플랜지 {np.round(pos, 1).tolist()}, rz {ori[2]:.1f}° ({len(out)}번 나눔)")
                follow(out)
                end = time.monotonic() + args.dwell
                while time.monotonic() < end:
                    if hc.esc_pressed():
                        raise hc.Abort("Esc로 정지했습니다")
                    time.sleep(0.03)
                follow(back)
                time.sleep(hc.SETTLE_SEC)
                view, grasps = shoot()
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
