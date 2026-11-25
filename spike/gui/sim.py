"""로봇·카메라 없이 화면과 상태 기계를 돌리기 위한 가짜 세션·가짜 카메라.

FakeSession: move_linear/move_joint를 받으면 move_time 동안 직선으로 옮겨 간다. 관절은 kin 역기구학으로 맞춘다.
             fail_next(문구) = 다음 move_linear를 컨트롤러 거부처럼, set_warning(문구) = 연결 끊김 같은 경고.
FakeCamera:  저장된 촬영 폴더(image.png + depth.npy, grasp_view가 저장)를 매번 돌려준다.
"""
import math
import os
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, List, Optional

import numpy as np

import kin

HOME_POS = [231.9, -122.1, 395.1]
HOME_ORI = [180.0, 0.0, -110.65]


@dataclass
class FakeStatus:
    joint: List[float]
    position: List[float]
    orientation: List[float]
    moving: bool = False
    servo_on: bool = True
    robot_state: str = "ROBOT_STATE_IDLE"
    speed: float = 0.2
    collision: bool = False
    emergency: bool = False


class FakeSession:
    def __init__(self, joint=None, move_time: float = 0.4, clock: Callable[[], float] = time.monotonic):
        import handeye_math as hm
        self._hm = hm
        self.move_time = move_time
        self.clock = clock
        self._lock = threading.Lock()
        q = list(joint or kin.HOME_JOINT)
        T = kin.fk(q)
        pos, ori = hm.T_to_pose(T)
        self._from = (list(pos), list(ori), q)
        self._to = self._from
        self._t0 = -1e9
        self._notices: List[str] = []
        self._warning: Optional[str] = None
        self._fail: Optional[str] = None
        self.moves: List[List[float]] = []          # 받은 move_linear 목표 위치
        self.stop_calls = 0
        self.on_move: Optional[Callable[[int, list], None]] = None

    # ---- 시험용 조작 ----
    def fail_next(self, notice: str) -> None:
        self._fail = notice

    def set_warning(self, text: Optional[str]) -> None:
        self._warning = text

    def place(self, position, orientation=HOME_ORI) -> None:
        """그 자리에 바로 둔다(시험 준비)."""
        T = self._hm.pose_to_T(position, orientation)
        q = kin.ik(T, kin.HOME_JOINT)
        with self._lock:
            self._from = self._to = (list(position), list(orientation), list(q if q is not None else kin.HOME_JOINT))
            self._t0 = -1e9

    # ---- 세션 흉내 ----
    def _now_state(self):
        s = min(1.0, (self.clock() - self._t0) / self.move_time) if self.move_time > 0 else 1.0
        (p0, o0, q0), (p1, o1, q1) = self._from, self._to
        pos = [a + (b - a) * s for a, b in zip(p0, p1)]
        q = [a + (b - a) * s for a, b in zip(q0, q1)]
        return pos, (o1 if s >= 1.0 else o0), q, s < 1.0

    def status(self):
        with self._lock:
            pos, ori, q, moving = self._now_state()
        return FakeStatus(joint=q, position=pos, orientation=list(ori), moving=moving)

    def view(self):
        w = [self._warning] if self._warning else []
        return SimpleNamespace(warnings=w, can_move=not w)

    def tick(self) -> None:
        pass

    def drain_notices(self) -> List[str]:
        with self._lock:
            n, self._notices = self._notices, []
        return n

    def move_linear(self, position, orientation) -> None:
        with self._lock:
            self.moves.append(list(position))
            n = len(self.moves)
            if self._fail:
                self._notices.append(self._fail)
                self._fail = None
                return
            pos, ori, q, _ = self._now_state()
            T = self._hm.pose_to_T(position, orientation)
            q1 = kin.ik(T, q)
            self._from = (pos, ori, q)
            self._to = (list(position), list(orientation), list(q1 if q1 is not None else q))
            self._t0 = self.clock()
        if self.on_move:
            self.on_move(n, list(position))

    def move_joint(self, target) -> None:
        with self._lock:
            pos, ori, q, _ = self._now_state()
            T = kin.fk(target)
            p1, o1 = self._hm.T_to_pose(T)
            self._from = (pos, ori, q)
            self._to = (list(p1), list(o1), list(target))
            self._t0 = self.clock()

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1
            pos, ori, q, _ = self._now_state()
            self._from = self._to = (pos, ori, q)
            self._t0 = -1e9

    def shutdown(self) -> bool:
        return True

    def close(self) -> None:
        pass


class FakeCamera:
    def __init__(self, folder: str):
        import cv2
        import grasp_view as gv
        self.img = cv2.imread(os.path.join(folder, "image.png"))
        self.depth = np.load(os.path.join(folder, "depth.npy"))
        self.K = gv.K_TEXTURE

    def capture_rgbd(self):
        return self.img.copy(), self.depth.copy()

    def close(self) -> None:
        pass
