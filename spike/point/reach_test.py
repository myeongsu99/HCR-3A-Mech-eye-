"""도달 시험: 홈에서 담는 통 후보 자리 위로 직선 이동 → 공중 높이 → 놓는 높이 → 다시 위 → 홈.
도구는 홈과 같은 방향(똑바로 아래). 기본은 읽기만(계획 출력), --go일 때만 움직인다.

11-24: 페트병 통을 집는 통 너머(로봇 앞, 반경 약 530)에 두고 싶음. 지금 코드는 반경 440까지만 허용
(손눈 보정 때 카메라를 기울인 자세 502·528을 컨트롤러가 거부). 수직 자세로는 되는지 확인한다.

실행: .\\.venv\\Scripts\\python.exe spike/point/reach_test.py                 # 계획만
      .\\.venv\\Scripts\\python.exe spike/point/reach_test.py --go            # 이동(비상정지 담당자 필수)
      옵션: --target 530 -40  --air-z 365  --drop-z 265  --max-reach 570  --speed 0.20
결과: spike/point/output/reach_<시각>.json (멈춘 자리마다 플랜지·관절, 거부되면 그 이유)
놓는 높이 265 = 놓는 점 135 + 가정 그리퍼 130. 지금 막대(80mm)면 끝이 테이블 위 약 20cm.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "spike", "calib"), REPO]
import click_point as cp  # noqa: E402
import hand_eye_collect as hc  # noqa: E402
import handeye_math as hm  # noqa: E402
import pointing as pt  # noqa: E402

MAX_TRAVEL = 450.0      # 홈에서 최대 거리(click_point는 400; 이 시험의 놓는 높이 자리가 약 340)


def waypoints(home, target_xy, air_z, drop_z):
    """(이름, 플랜지 T) 순서: 위(공중) → 놓는 높이 → 위 → 홈. 방향은 홈 그대로."""
    home_T = hm.pose_to_T(*home)
    out = []
    for name, z in (("공중", air_z), ("놓는 높이", drop_z), ("공중(올라옴)", air_z)):
        T = home_T.copy()
        T[:3, 3] = [target_xy[0], target_xy[1], z]
        out.append((name, T))
    out.append(("홈", home_T))
    return out


def plan(start_T, home, target_xy, air_z, drop_z, max_reach):
    """구간마다 보간 자세와 범위 문제. 반환 [(이름, [T...], [문제...])]."""
    segs, cur = [], start_T
    for name, goal in waypoints(home, target_xy, air_z, drop_z):
        steps = hm.interpolate(cur, goal, 0.0, hc.STEP_MM, hc.STEP_DEG)
        probs = []
        for T in steps:
            probs += pt.check_pointing(T[:3, 3], cp.Z_FLOOR, hc.MIN_REACH, max_reach, list(home[0]), MAX_TRAVEL)
        segs.append((name, steps, sorted(set(probs))))
        cur = goal
    return segs


def probe_plan(start_T, home, target_xy, z, r_start, r_max, step):
    """한계 재기: 목표 방향 반경 r_start(높이 z)까지 보간 → 거기서 step씩 r_max까지 바깥으로 한 번씩.
    반환 (시작까지 [T...], 바깥 [T...]). 방향은 홈 그대로(도구 똑바로 아래)."""
    home_T = hm.pose_to_T(*home)
    a = math.atan2(target_xy[1], target_xy[0])

    def at(r):
        T = home_T.copy()
        T[:3, 3] = [r * math.cos(a), r * math.sin(a), z]
        return T
    to_start = hm.interpolate(start_T, at(r_start), 0.0, hc.STEP_MM, hc.STEP_DEG)
    n = int(round((r_max - r_start) / step))
    return to_start, [at(r_start + step * k) for k in range(1, n + 1)]


def run_probe(args, session, home, log):
    """거부될 때까지 바깥으로. 거부되면 그 자리에 멈추고(마지막 성공 자세) 반경을 기록."""
    to_start, out = probe_plan(hm.pose_to_T(session.status().position, session.status().orientation), home,
                               args.target, args.probe_z, args.probe_from, args.max_reach, args.probe_step)
    probs = sorted({q for T in to_start for q in pt.check_pointing(
        T[:3, 3], cp.Z_FLOOR, hc.MIN_REACH, args.max_reach, list(home[0]), MAX_TRAVEL)})
    print(f"한계 재기: 높이 z {args.probe_z:.0f}, 반경 {args.probe_from:.0f}까지 {len(to_start)}번 이동 → "
          f"{args.probe_step:.0f}mm씩 최대 {args.max_reach:.0f}까지 {len(out)}번" + (f"  문제: {'; '.join(probs)}" if probs else ""))
    if probs:
        print("범위 밖이 있어 움직이지 않습니다.")
        return
    if not args.go:
        print("읽기만 했습니다. 움직이려면 --go")
        return
    print(f"이동 시작(속도 {args.speed * 100:.0f}%). 이상하면 비상정지.")
    mover = hc.Mover(session)
    for T in to_start:
        mover.move(*hm.T_to_pose(T))
    best = args.probe_from
    for T in out:
        try:
            mover.move(*hm.T_to_pose(T))
        except hc.Abort as exc:
            log["probe_error"] = str(exc)
            print(f"  거부: {exc}")
            break
        best = math.hypot(T[0, 3], T[1, 3])
    time.sleep(hc.SETTLE_SEC)
    st = session.status()
    log["probe_max_radius"] = best
    log["stops"].append({"name": "한계", "position": [round(v, 2) for v in st.position],
                         "orientation": [round(v, 2) for v in st.orientation],
                         "joint": [round(v, 2) for v in st.joint]})
    print(f"한계: 반경 {best:.0f}mm (z {args.probe_z:.0f})  플랜지 {[round(v, 1) for v in st.position]}  "
          f"관절 {[round(v, 1) for v in st.joint]}")
    print("지금 자리에 멈춰 있습니다. go_home.py로 홈에 돌아가세요.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--speed", type=float, default=0.20)
    ap.add_argument("--target", type=float, nargs=2, default=[530.0, -40.0], metavar=("X", "Y"))
    ap.add_argument("--air-z", type=float, default=365.0, help="플랜지 높이(공중 연습 놓는 자리)")
    ap.add_argument("--drop-z", type=float, default=265.0, help="플랜지 높이(실제 놓는 자리)")
    ap.add_argument("--max-reach", type=float, default=570.0, help="이 시험에서만 허용하는 플랜지 반경")
    ap.add_argument("--probe", action="store_true", help="목표 방향으로 1cm씩 밀어 반경 한계 재기")
    ap.add_argument("--probe-z", type=float, default=265.0)
    ap.add_argument("--probe-from", type=float, default=420.0)
    ap.add_argument("--probe-step", type=float, default=10.0)
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args()
    home = cp.load_home(cp.HOME_PATH)
    r = math.hypot(*args.target)
    print(f"목표 ({args.target[0]:.0f}, {args.target[1]:.0f}) 반경 {r:.0f}mm, 플랜지 z {args.air_z:.0f} → {args.drop_z:.0f}")

    session = hc.connect_robot(args.host, args.speed)
    log = {"target": args.target, "radius": r, "air_z": args.air_z, "drop_z": args.drop_z, "stops": []}
    try:
        s = session.status()
        if math.dist(s.position, home[0]) > cp.AT_HOME_MM:
            print(f"홈이 아닙니다(홈까지 {math.dist(s.position, home[0]):.0f}mm). go_home.py로 먼저 옮기세요.")
            return
        if args.probe:
            run_probe(args, session, home, log)
            return
        segs = plan(hm.pose_to_T(s.position, s.orientation), home, args.target, args.air_z, args.drop_z,
                    args.max_reach)
        for name, steps, probs in segs:
            print(f"  {name}: {len(steps)}번 이동" + (f"  문제: {'; '.join(probs)}" if probs else ""))
        if any(p for _, _, p in segs):
            print("범위 밖이 있어 움직이지 않습니다.")
            return
        if not args.go:
            print("읽기만 했습니다. 움직이려면 --go")
            return
        print(f"이동 시작(속도 {args.speed * 100:.0f}%). 이상하면 비상정지.")
        mover = hc.Mover(session)
        for name, steps, _ in segs:
            try:
                for T in steps:
                    mover.move(*hm.T_to_pose(T))
            except hc.Abort as exc:
                log["stops"].append({"name": name, "error": str(exc),
                                     "position": list(session.status().position),
                                     "joint": list(session.status().joint)})
                print(f"  {name}: 정지 — {exc}")
                print("지금 자리에서 멈췄습니다. go_home.py로 홈에 돌아가세요.")
                return
            time.sleep(hc.SETTLE_SEC)
            st = session.status()
            log["stops"].append({"name": name, "position": [round(v, 2) for v in st.position],
                                 "orientation": [round(v, 2) for v in st.orientation],
                                 "joint": [round(v, 2) for v in st.joint]})
            print(f"  {name}: 도착  플랜지 {[round(v, 1) for v in st.position]}  관절 {[round(v, 1) for v in st.joint]}")
        print("끝: 모든 자리에 도착")
    finally:
        if log["stops"]:
            out = os.path.join(HERE, "output", "reach_" + time.strftime("%Y%m%d_%H%M%S") + ".json")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(log, f, ensure_ascii=False, indent=1)
            print("기록:", out)
        session.shutdown()
        session.close()


if __name__ == "__main__":
    main()
