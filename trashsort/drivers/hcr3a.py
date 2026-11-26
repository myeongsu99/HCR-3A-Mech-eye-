"""한화 HCR-3A 드라이버(검증 구성).

치수: CAD 조립품 관절 위치 → UR형 표준 DH. 실물 6자세 + 손눈 보정 56쌍에서 플랜지 위치 0.5mm 안.
통신: 외부 구성 요소 hcr3a_remote(RobotSession, 포트 20001). site.json의 robot.sdk_path가 그 폴더.
"""
import math
import os
import sys
import threading
import time
from typing import List, Optional

from .base import RobotEvent, RobotModel, RobotState

HCR3A_MODEL = RobotModel(
    name="hcr3a",
    dh=((0.0, math.pi / 2, 139.6), (-201.0, 0.0, 0.0), (-281.5, 0.0, 0.0),
        (0.0, math.pi / 2, 148.6), (0.0, -math.pi / 2, 147.5), (0.0, 0.0, 152.5)),
    home_joint=[6.7873, -62.0631, -63.1912, -144.7374, 89.9983, 27.4338],
    elbow_margin=5.0,
    j3_limit=160.0,
)
PORT = 20001
ACK_TIMEOUT = 5.0       # 명령 응답 대기(초). 컨트롤러는 실행할 수 없는 경로를 거부하는 데 2초 넘게 걸린다
DEFAULT_SPEED = 0.10    # 연결 직후 컨트롤러 속도 배율


def _not_ready_reason(status, view) -> str:
    """연결 뒤 이동 가능 상태가 안 될 때 사람이 할 일을 담은 사유."""
    if view.warnings:
        return " / ".join(view.warnings)
    if status is None:
        return "로봇 상태를 받지 못했습니다. 네트워크와 컨트롤러 전원을 확인하세요"
    if not status.servo_on:
        return "서보(모터)가 꺼져 있습니다. 펜던트에서 서보를 켠 뒤 다시 실행하세요"
    if status.moving:
        return "로봇이 움직이는 중입니다. 멈춘 뒤 다시 실행하세요"
    return "컨트롤러가 이동 준비 상태가 아닙니다. 펜던트를 확인하세요"


class HCR3ARobot:
    model = HCR3A_MODEL

    def __init__(self, session):
        self._s = session
        self._lock = threading.RLock()          # 화면 스레드와 사이클 스레드가 함께 부른다
        self._pending: List[str] = []

    @classmethod
    def connect(cls, host: str, speed: float, sdk_path: str, log_dir: str, session_factory=None,
                wait_sec: float = 15.0, settle_sec: float = 1.0) -> "HCR3ARobot":
        """연결 → 이동 가능할 때까지 기다림 → 속도 설정 → 속도 확인. 실패하면 ConnectionError."""
        from ..core.motion import speed_error
        if session_factory is None:
            if not os.path.isdir(sdk_path):
                raise ConnectionError(f"hcr3a_remote 폴더를 찾을 수 없습니다: {sdk_path}")
            if sdk_path not in sys.path:
                sys.path.insert(0, sdk_path)
            from session import RobotSession
            session_factory = lambda: RobotSession(log_dir=log_dir, ack_timeout=ACK_TIMEOUT)  # noqa: E731
        s = session_factory()
        s.connect(host, PORT)
        robot = cls(s)
        deadline = time.monotonic() + wait_sec
        while True:
            robot._poll()
            if s.status() is not None and s.view().can_move:
                break
            if time.monotonic() > deadline:
                reason = _not_ready_reason(s.status(), s.view())
                robot.close()
                raise ConnectionError(f"로봇이 이동 가능한 상태가 아닙니다: {reason}")
            time.sleep(0.1)
        if abs(speed - DEFAULT_SPEED) > 1e-9:
            s.set_speed(speed)
        time.sleep(settle_sec)                  # 속도 변경이 상태에 반영될 때까지
        robot._poll()
        err = speed_error(getattr(s.status(), "speed", None), speed)
        if err:
            robot.close()
            raise ConnectionError(err)
        return robot

    def _poll(self) -> None:
        with self._lock:
            self._s.tick()
            self._pending += self._s.drain_notices()

    def state(self) -> Optional[RobotState]:
        with self._lock:
            self._poll()
            st = self._s.status()
            if st is None:
                return None
            v = self._s.view()
            return RobotState(position=list(st.position), orientation=list(st.orientation), joint=list(st.joint),
                              servo_on=bool(st.servo_on), moving=bool(st.moving), speed=getattr(st, "speed", None),
                              can_move=bool(v.can_move), warnings=list(v.warnings))

    def events(self) -> List[RobotEvent]:
        with self._lock:
            self._poll()
            out, self._pending = self._pending, []
        return [RobotEvent("rejected" if "거부" in t else "error", t) for t in out]

    def move_linear(self, position, orientation) -> None:
        with self._lock:
            self._s.move_linear([float(v) for v in position], [float(v) for v in orientation])

    def move_joint(self, joint) -> None:
        with self._lock:
            self._s.move_joint([float(v) for v in joint])

    def stop(self) -> None:
        with self._lock:
            self._s.stop()

    def set_speed(self, fraction: float) -> None:
        with self._lock:
            self._s.set_speed(float(fraction))

    def close(self) -> None:
        with self._lock:
            self._s.shutdown()
            self._s.close()
