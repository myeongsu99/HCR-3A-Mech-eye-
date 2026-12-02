"""도착을 확인하는 이동. 명령 하나를 보내고 도착할 때까지 지켜보다가, 이상하면 정지를 보내고 멈춘다.

어떤 로봇 드라이버든 같은 규칙: 컨트롤러 거부 → Rejected(실행 안 됨, 건너뛸 수 있음), 그 밖의 알림·경고·정체·시간 초과 → Abort.
"""
import math
import time
from typing import List, Optional

from . import geometry as hm

ARRIVE_MM = 1.0
ARRIVE_DEG = 0.5
STALL_SEC = 3.0      # 이만큼 목표 쪽으로 다가가지 않으면 정지
MOVE_TIMEOUT = 90.0
SETTLE_SEC = 1.0     # 도착 뒤 흔들림이 가라앉기를 기다림
STEP_MM = 80.0       # 직선 경로 한 걸음(컨트롤러 안전 제한 100mm / 30°보다 여유)
STEP_DEG = 20.0
JOINT_STEP = 20.0    # 관절 이동 한 번(컨트롤러 안전 제한 30°/명령보다 여유)
JOINT_ARRIVE = 0.3
JOINT_TIMEOUT = 60.0


class Abort(Exception):
    """이동을 멈춤. 실행됐는지 모를 수 있으니 자동으로 이어 가지 않는다."""


class Rejected(Abort):
    """컨트롤러가 명령을 거부함(실행 안 됨)."""


def _gap(state, position, orientation):
    mm = math.dist(state.position, position)
    deg = max(hm.angle_diff(a, b) for a, b in zip(state.orientation, orientation))
    return mm, deg


def _raise_on_events(robot) -> None:
    for e in robot.events():
        robot.stop()
        raise (Rejected if e.kind == "rejected" else Abort)(e.text)


class Mover:
    """move_linear 하나를 보내고 도착할 때까지 지켜본다."""

    def __init__(self, robot, clock=time.monotonic, sleep=time.sleep, stop_requested=lambda: False):
        self.robot = robot
        self.clock = clock
        self.sleep = sleep
        self.stop_requested = stop_requested

    def _abort(self, reason, kind=Abort):
        self.robot.stop()
        raise kind(reason)

    def move(self, position, orientation):
        position, orientation = [float(v) for v in position], [float(v) for v in orientation]
        self.robot.events()
        self.robot.move_linear(position, orientation)
        start = last_progress = self.clock()
        best_mm, best_deg = _gap(self.robot.state(), position, orientation)
        progressed = False
        while True:
            if self.stop_requested():
                self._abort("정지 요청으로 멈췄습니다")
            _raise_on_events(self.robot)
            state = self.robot.state()
            if state.warnings:
                self._abort(state.warnings[0])
            now = self.clock()
            mm, deg = _gap(state, position, orientation)
            if mm <= ARRIVE_MM and deg <= ARRIVE_DEG and not state.moving:
                return state
            if mm < best_mm - 0.3 or deg < best_deg - 0.1:
                best_mm, best_deg = min(mm, best_mm), min(deg, best_deg)
                last_progress, progressed = now, True
            if now - last_progress > STALL_SEC:
                self._abort("목표에 도착하지 않고 멈췄습니다" if progressed else
                            "명령을 보냈지만 팔이 움직이지 않습니다. 직접교시 모드가 켜져 있으면 끄세요.")
            if now - start > MOVE_TIMEOUT:
                self._abort("이동 시간이 너무 깁니다")
            self.sleep(0.05)


def joint_steps(now, goal, step: float = JOINT_STEP) -> List[List[float]]:
    d = [g - n for n, g in zip(now, goal)]   # 360° 감싸지 않고 실제 관절 각도 차이
    n = max(1, math.ceil(max(abs(v) for v in d) / step))
    return [[a + v * k / n for a, v in zip(now, d)] for k in range(1, n + 1)]


def move_joint_wait(robot, target, stop_requested=lambda: False):
    target = [float(v) for v in target]
    robot.events()
    robot.move_joint(target)
    start = last = time.monotonic()
    best = None
    while True:
        if stop_requested():
            robot.stop()
            raise Abort("정지 요청으로 멈췄습니다")
        _raise_on_events(robot)
        s = robot.state()
        if s.warnings:
            robot.stop()
            raise Abort(s.warnings[0])
        gap = max(abs(a - b) for a, b in zip(s.joint, target))
        if gap <= JOINT_ARRIVE and not s.moving:
            return s
        if best is None or gap < best - 0.1:
            best, last = gap, time.monotonic()
        if time.monotonic() - last > STALL_SEC:
            robot.stop()
            raise Abort("관절 목표에 도착하지 않고 멈췄습니다(직접교시 모드면 끄세요)")
        if time.monotonic() - start > JOINT_TIMEOUT:
            robot.stop()
            raise Abort("관절 이동 시간이 너무 깁니다")
        time.sleep(0.05)


def speed_error(reported: Optional[float], wanted: float) -> Optional[str]:
    """상태에 보고된 속도 배율이 원하는 값과 다르면 사유 문자열."""
    if reported is None:
        return "로봇 속도 배율을 확인하지 못했습니다"
    if abs(reported - wanted) > 0.005:
        return (f"로봇 속도 배율이 {reported * 100:.0f}%입니다(원하는 값 {wanted * 100:.0f}%). "
                "컨트롤러가 속도 변경을 거부했을 수 있습니다. 펜던트에서 맞춘 뒤 다시 실행하세요")
    return None
