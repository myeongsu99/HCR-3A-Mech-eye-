"""실측 로봇 기록(session_*.jsonl) → 이동 시간 모델 상수와 사이클 비교 표.

실행: python -m trashsort.tools.fit_motion_time <기록 폴더> [--speed 0.2]
출력 상수를 trashsort/plan/timing.py에 적는다.
"""
import argparse
import glob
import json
import math
import os
from datetime import datetime
from typing import List, Sequence, Tuple

import numpy as np

from ..core import geometry as hm
from ..plan import timing

MAX_GAP = 20.0           # 이보다 긴 간격은 사람이 기다린 것으로 보고 뺀다(초)
OUTLIER = 2.0            # 첫 맞춤에서 잔차가 이보다 큰 간격(사진·그리퍼 정지)을 빼고 다시 맞춘다(초)
HOME_MM = 3.0


def _sessions(folder: str, speed: float):
    """세션마다 속도 speed일 때 보낸 move_linear 목록 [(시각, 위치, 방향)]. 다른 명령이 끼면 끊는다."""
    for f in sorted(glob.glob(os.path.join(folder, "session_*.jsonl"))):
        run, cur = [], None
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                    if d.get("kind") != "send":
                        continue
                    r = json.loads(d["request"])
                except (ValueError, KeyError, TypeError):
                    continue
                if r.get("command") == "robot_speed":
                    cur = r["param"]["velocity"]
                    if run:
                        yield run
                    run = []
                    continue
                if r.get("command") != "move_linear" or cur is None or abs(cur - speed) > 1e-6:
                    continue
                p = r["param"]
                run.append((datetime.fromisoformat(d["time"]).timestamp(), p["position"], p["orientation"]))
        if run:
            yield run


def load_moves(folder: str, speed: float = 0.2) -> List[Tuple[float, float, float]]:
    out = []
    for run in _sessions(folder, speed):
        for (t0, p0, o0), (t1, p1, o1) in zip(run, run[1:]):
            dt = t1 - t0
            if 0 < dt <= MAX_GAP:
                mm, deg = timing.pose_gap(hm.pose_to_T(p0, o0), hm.pose_to_T(p1, o1))
                out.append((mm, deg, dt))
    return out


def load_cycles(folder: str, home: Sequence[float], speed: float = 0.2):
    """홈 밖으로 나간 첫 목표를 보낸 때 ~ 다시 홈 목표를 보낸 때(이동 6개 이상). → [(목표들, 초)].
    시간은 홈 출발 명령 시각부터 홈 도착 명령 시각까지이므로 마지막 홈 이동 시간은 빠진다 → 목표에서도 뺀다."""
    home = np.asarray(home, float)
    cycles = []
    for run in _sessions(folder, speed):
        start = None
        for i, (t, p, o) in enumerate(run):
            at_home = np.linalg.norm(np.asarray(p) - home) < HOME_MM
            if start is None and not at_home:
                start = i
            elif start is not None and at_home:
                if i - start >= 6:
                    targets = [(q, r) for _, q, r in run[start:i]]
                    cycles.append((targets, run[i][0] - run[start][0]))
                start = None
    return cycles


def _lstsq_nonneg(X, y):
    """최소제곱. 거리·회전 계수가 음수로 나오면(시간이 줄 수는 없음) 그 항을 빼고 다시 맞춘다."""
    cols = list(range(X.shape[1]))
    while True:
        coef = np.zeros(X.shape[1])
        coef[cols] = np.linalg.lstsq(X[:, cols], y, rcond=None)[0]
        neg = [k for k in cols[1:] if coef[k] < 0]
        if not neg:
            return coef
        cols.remove(neg[0])


def fit(moves) -> Tuple[float, float, float]:
    M = np.array(moves, float)
    X = np.column_stack([np.ones(len(M)), M[:, 0], M[:, 1]])
    keep = np.ones(len(M), bool)
    for _ in range(2):
        coef = _lstsq_nonneg(X[keep], M[keep, 2])
        keep = np.abs(M[:, 2] - X @ coef) <= OUTLIER
    return float(coef[0]), float(coef[1]), float(coef[2])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fit_motion_time")
    ap.add_argument("folder")
    ap.add_argument("--speed", type=float, default=0.2)
    ap.add_argument("--home", type=float, nargs=3, default=[231.9, -122.1, 395.1])
    ap.add_argument("--home-rz", type=float, default=-110.65)
    args = ap.parse_args(argv)
    moves = load_moves(args.folder, args.speed)
    a, b, c = fit(moves)
    timing.A_SEC, timing.B_SEC_PER_MM, timing.C_SEC_PER_DEG = a, b, c
    start = hm.pose_to_T(args.home, [180.0, 0.0, args.home_rz])
    # 사이클 시간 = 홈 출발 ~ 홈 목표 보냄: 첫 목표는 홈에서, 마지막 홈 이동은 들어가지 않음
    cyc = load_cycles(args.folder, args.home, args.speed)
    pure = [(timing.targets_time(t, start), s) for t, s in cyc]
    stop = float(np.mean([s - m for m, s in pure])) if pure else 0.0
    err = max((abs(m + stop - s) / s for m, s in pure), default=0.0)
    print(f"이동 {len(moves)}회, 사이클 {len(cyc)}개 (속도 {args.speed:g})")
    print(f"A_SEC = {a:.4f}\nB_SEC_PER_MM = {b:.6f}\nC_SEC_PER_DEG = {c:.6f}\nSTOP_SEC = {stop:.2f}\nERROR_PCT = {math.ceil(err * 100)}")
    for (m, s), (t, _) in zip(pure, cyc):
        print(f"  이동 {len(t):3d}개  실측 {s:6.1f}s  예측 {m + stop:6.1f}s  ({(m + stop - s) / s * 100:+.0f}%)")


if __name__ == "__main__":
    main()
