"""우리 홈(spike/point/home.json)으로 옮기기. 기본은 읽기만(계획 출력), --go일 때만 움직인다.

가까우면(경로 전체가 반경 200–440, 플랜지 80mm 위, 홈에서 400mm 안) 직선으로,
아니면(펜던트 홈처럼 팔을 세운 자세) 기록해 둔 홈 관절 각도로 관절 이동(한 번에 20° 이하씩) 뒤 직선으로 마무리.

실행: .\\.venv\\Scripts\\python.exe spike/point/go_home.py          # 지금 자세·계획만
      .\\.venv\\Scripts\\python.exe spike/point/go_home.py --go     # 이동(비상정지 담당자 필수, 속도 20%)
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "spike", "calib"), REPO]
import click_point as cp  # noqa: E402
import hand_eye_collect as hc  # noqa: E402
import handeye_math as hm  # noqa: E402

# 11-19 홈에서 로봇이 알려 준 관절 각도(spike/point/output/auto_20261119_123106.jsonl, 홈과 0.01mm 안)
HOME_JOINT = [6.7873, -62.0631, -63.1912, -144.7374, 89.9983, 27.4338]
JOINT_STEP = 20.0          # 컨트롤러 안전 제한 30°/명령보다 여유
JOINT_ARRIVE = 0.3
JOINT_TIMEOUT = 60.0


def joint_steps(now, goal, step=JOINT_STEP):
    d = [g - n for n, g in zip(now, goal)]   # 360° 감싸지 말고 실제 관절 각도 차이(한 바퀴 돌려 맞추지 않음)
    n = max(1, math.ceil(max(abs(v) for v in d) / step))
    return [[a + v * k / n for a, v in zip(now, d)] for k in range(1, n + 1)]


def move_joint_wait(session, target):
    session.drain_notices()
    session.move_joint([float(v) for v in target])
    start = last = time.monotonic()
    best = None
    while True:
        session.tick()
        notices = session.drain_notices()
        if notices:
            session.stop()
            raise hc.Abort(notices[0])
        if session.view().warnings:
            session.stop()
            raise hc.Abort(session.view().warnings[0])
        s = session.status()
        gap = max(abs(a - b) for a, b in zip(s.joint, target))
        if gap <= JOINT_ARRIVE and not s.moving:
            return s
        if best is None or gap < best - 0.1:
            best, last = gap, time.monotonic()
        if time.monotonic() - last > hc.STALL_SEC:
            session.stop()
            raise hc.Abort("관절 목표에 도착하지 않고 멈췄습니다(직접교시 모드면 끄세요)")
        if time.monotonic() - start > JOINT_TIMEOUT:
            session.stop()
            raise hc.Abort("관절 이동 시간이 너무 깁니다")
        time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--speed", type=float, default=0.20)
    ap.add_argument("--go", action="store_true", help="실제로 움직임(없으면 계획만)")
    args = ap.parse_args()
    home = cp.load_home(cp.HOME_PATH)
    home_T = hm.pose_to_T(*home)

    session = hc.connect_robot(args.host, args.speed)
    try:
        s = session.status()
        cur_T = hm.pose_to_T(s.position, s.orientation)
        dist = math.dist(s.position, home[0])
        print("지금 플랜지:", [round(v, 1) for v in s.position], [round(v, 1) for v in s.orientation])
        print("지금 관절:  ", [round(v, 1) for v in s.joint])
        print("홈 관절:    ", [round(v, 1) for v in HOME_JOINT])
        print("관절 차이:  ", [round(g - n, 1) for n, g in zip(s.joint, HOME_JOINT)])
        print(f"홈까지 {dist:.1f}mm")
        if dist <= cp.AT_HOME_MM:
            print("이미 홈입니다.")
            return
        steps = hm.interpolate(cur_T, home_T, 0.0, hc.STEP_MM, hc.STEP_DEG)
        problems = cp.check_path(steps, list(home[0]))
        if not problems:
            plan = "linear"
            print(f"계획: 직선 {len(steps)}번 이동")
        else:
            plan = "joint"
            js = joint_steps(s.joint, HOME_JOINT)
            print(f"직선은 안 됨({problems[0]}) → 계획: 관절 이동 {len(js)}번(한 번에 {JOINT_STEP:.0f}° 이하) + 직선 마무리")
        if not args.go:
            print("읽기만 했습니다. 움직이려면 --go")
            return
        print(f"이동 시작(속도 {args.speed * 100:.0f}%). 이상하면 비상정지.")
        mover = hc.Mover(session)
        if plan == "linear":
            for T in steps:
                mover.move(*hm.T_to_pose(T))
        else:
            for q in joint_steps(s.joint, HOME_JOINT):
                move_joint_wait(session, q)
            s = session.status()
            if math.dist(s.position, home[0]) > 0.5:
                mover.move(*home)
        s = session.status()
        print(f"도착: 홈까지 {math.dist(s.position, home[0]):.2f}mm, 관절 {[round(v, 2) for v in s.joint]}")
    except hc.Abort as exc:
        print("정지:", exc)
    finally:
        session.shutdown()
        session.close()


if __name__ == "__main__":
    main()
