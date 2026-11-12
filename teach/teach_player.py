"""경유점 재생 상태 기계. 스레드를 만들지 않고, 창의 갱신 루프가 session.tick() 다음에 tick()을 부른다.

이동 명령과 안전 검사, 동작 완료 추적은 RobotSession(hcr3a_remote)이 한다. 여기서는
'다음에 무엇을 보낼지'와 '언제 멈출지'만 정한다.
"""
import math
import time
from typing import Callable, List, Optional, Sequence, Tuple

import teach.remote_path  # noqa: F401
from panel_state import JOINT_TOLERANCE
from teach.teach_motion import JointHistory
from teach.teach_program import Program, out_of_range, split_move

DIRECT_TEACH_HINT = "직접교시 모드가 켜져 있으면 끄고 다시 시도하세요."
SEGMENT_MAX_STEP = 29.0  # safety는 30° 초과를 거부한다. 읽은 값과 검사 시점 값의 차이를 고려해 여유를 둔다
_BUSY_GRACE_SEC = 0.5
# 직접교시 중에는 move_joint가 접수(SUCCESS_SET)되고 상태도 MOVING이 되지만 팔은 안 움직인다(2026-11-12 실측).
# 그대로 기다리다 직접교시를 끄면 접수된 명령이 실행될 수 있으므로, MOVING인데 관절이 그대로면 중단한다.
STALL_SEC = 3.0
STALL_TOL = 0.05
STALL_REASON = "명령을 접수했지만 팔이 움직이지 않습니다."  # 명령 뒤 세션이 바쁜 모습을 한 번도 못 보면 이만큼 기다린 뒤 도착 판정


class TeachPlayer:
    def __init__(self, session, joint_ranges: Callable[[], Sequence[Tuple[float, float]]],
                 history: JointHistory, clock: Callable[[], float] = time.monotonic):
        self._session = session
        self._ranges = joint_ranges
        self._history = history
        self._clock = clock
        self.state = "idle"
        self.reason: Optional[str] = None
        self.index: Optional[int] = None
        self.next_index = 0
        self._program: Optional[Program] = None
        self._single = False
        self._sent = False
        self._seen_busy = False
        self._sent_at = 0.0
        self._segment = None
        self._start_gap = 0.0
        self._moving_since = None
        self._progressed = False

    # ---------- 시작 ----------

    def check_start(self, program: Program, index: int) -> Optional[str]:
        now = self._clock()
        self._history.add(self._session.status(), now)
        if not program.points or not 0 <= index < len(program.points):
            return "재생할 점이 없습니다"
        view = self._session.view()
        if not view.can_move:
            return view.warnings[0] if view.warnings else "지금은 이동할 수 없습니다"
        if not self._history.covers(now):
            return "팔이 멈춰 있는지 2초 동안 확인하지 못했습니다. 잠시 뒤 다시 누르세요"
        if self._history.moved_within(now):
            return "최근 2초 안에 팔이 움직였습니다. 손을 떼고 기다린 뒤 다시 누르세요"
        return out_of_range(program, self._ranges())

    def plan(self, program: Program, index: int) -> Tuple[List[float], List[float], int]:
        current = list(self._session.status().joint)
        target = list(program.points[index].joint)
        return current, target, len(split_move(current, target, SEGMENT_MAX_STEP))

    def start(self, program: Program, index: int, single: bool) -> List[str]:
        reason = self.check_start(program, index)
        if reason:
            self.state, self.reason = "aborted", reason
            return []
        lines = self._session.drain_notices()  # 시작 전에 쌓인 알림으로 바로 중단되지 않게
        self._program, self.index, self._single = program, index, single
        self.state, self.reason = "running", None
        self._sent = False
        return lines

    def stop(self) -> None:
        self._session.stop()
        if self.state == "running":
            self.state, self.reason = "aborted", "정지"

    # ---------- 진행 ----------

    def tick(self) -> List[str]:
        now = self._clock()
        self._history.add(self._session.status(), now)
        lines = self._session.drain_notices()
        if self.state != "running":
            return lines
        if lines:
            reason = lines[0]
            if "거부" in reason:
                reason = f"{reason} {DIRECT_TEACH_HINT}"
            self._abort(reason)
            return lines
        view = self._session.view()
        if view.warnings:
            self._abort(view.warnings[0])
            return lines
        status = self._session.status()
        if self._sent:
            if self._stalled(status, now):
                self._abort(f"{STALL_REASON} {DIRECT_TEACH_HINT}")
                return lines
            if not self._session.idle() or not view.can_move:
                self._seen_busy = True
                return lines
            if not self._seen_busy and now - self._sent_at < _BUSY_GRACE_SEC:
                return lines
            self._sent = False
        if status is None:
            return lines
        target = self._program.points[self.index].joint
        if all(abs(a - b) <= JOINT_TOLERANCE for a, b in zip(status.joint, target)):
            self._arrived()
            return lines
        segment = split_move(status.joint, target, SEGMENT_MAX_STEP)[0]
        self._session.move_joint(segment)
        # RobotSession은 move_joint 호출 안에서 곧바로 바쁨 표시를 세운다
        self._sent, self._seen_busy, self._sent_at = True, not self._session.idle(), now
        self._segment, self._moving_since, self._progressed = segment, None, False
        self._start_gap = math.dist(status.joint, segment)
        return lines

    def _stalled(self, status, now: float) -> bool:
        """컨트롤러가 MOVING이라고 한 지 STALL_SEC가 지나도록 목표 쪽으로 STALL_TOL 넘게 다가간 적이 없는가.

        관절이 바뀐 것만으로는 진행으로 보지 않는다. 직접교시 중 카메라 무게로 팔이 처지면
        관절은 바뀌지만 목표와는 가까워지지 않는다(2026-11-12 실측).
        """
        if status is None or self._progressed:
            return False
        if self._start_gap - math.dist(status.joint, self._segment) > STALL_TOL:
            self._progressed = True
            return False
        if not status.moving:
            return False
        if self._moving_since is None:
            self._moving_since = now
        return now - self._moving_since >= STALL_SEC

    def _arrived(self) -> None:
        self.next_index = self.index + 1
        if self._single or self.next_index >= len(self._program.points):
            self.state = "done"
        else:
            self.index = self.next_index

    def _abort(self, reason: str) -> None:
        self._session.stop()
        self.state, self.reason = "aborted", reason
