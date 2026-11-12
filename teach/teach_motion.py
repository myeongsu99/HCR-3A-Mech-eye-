"""받은 상태로 관절 이력을 쌓아 '멈췄는가', '최근에 움직였는가'를 판정하고 점을 캡처한다.

직접교시로 팔을 손으로 움직이는 동안에도 robot_state는 IDLE로 나오므로(2026-11-12 실측)
움직임은 관절값 변화로만 판단한다.
"""
from collections import deque
from typing import Optional

from teach.teach_program import Point

FRESH_SEC = 0.5


class CaptureRejected(ValueError):
    """str()이 사용자에게 보여 줄 사유다."""


class JointHistory:
    def __init__(self, keep_sec: float = 3.0):
        self._keep = keep_sec
        self._samples = deque()  # (time, joint tuple)
        self._last_obj = None
        self.last_time: Optional[float] = None

    def add(self, status, now: float) -> None:
        if status is None or status is self._last_obj:  # 같은 상태를 두 번 세지 않는다
            return
        self._last_obj = status
        self._samples.append((now, tuple(status.joint)))
        self.last_time = now
        while self._samples and now - self._samples[0][0] > self._keep:
            self._samples.popleft()

    def _spread(self, now: float, window: float):
        recent = [j for t, j in self._samples if t >= now - window]
        if not recent:
            return recent, 0.0
        return recent, max(max(axis) - min(axis) for axis in zip(*recent))

    def stable(self, now: float, window: float = 0.6, tol: float = 0.05, min_samples: int = 3) -> bool:
        recent, spread = self._spread(now, window)
        return len(recent) >= min_samples and spread <= tol

    def covers(self, now: float, window: float = 2.0, min_samples: int = 8, slack: float = 0.3) -> bool:
        """창 전체를 실제로 지켜봤는가. 표본이 적으면 '안 움직였다'고 말할 수 없다."""
        recent = [t for t, _ in self._samples if t >= now - window]
        return len(recent) >= min_samples and recent[0] <= now - window + slack

    def moved_within(self, now: float, window: float = 2.0, tol: float = 0.05) -> bool:
        _, spread = self._spread(now, window)
        return spread > tol


def capture_point(status, history: JointHistory, now: float, name: str, saved_at: str) -> Point:
    if status is None or history.last_time is None or now - history.last_time > FRESH_SEC:
        raise CaptureRejected("상태가 0.5초 넘게 들어오지 않았습니다")
    if status.moving:
        raise CaptureRejected("로봇이 동작 중입니다")
    if not history.stable(now):
        raise CaptureRejected("팔이 아직 움직이고 있습니다. 멈춘 뒤 다시 누르세요")
    return Point(name, list(status.joint), list(status.position) + list(status.orientation), saved_at)
