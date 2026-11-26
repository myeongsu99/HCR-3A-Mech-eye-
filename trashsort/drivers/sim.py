"""시뮬레이터 드라이버: 장비 없이 셀을 돌린다.

SimRobot: move_linear/move_joint를 받으면 move_time 동안 직선으로 옮겨 간다. 관절은 역기구학으로 맞춘다.
          시험용: fail_next(문구) = 다음 move_linear를 컨트롤러 거부로, set_warning(문구) = 연결 끊김 같은 경고.
ReplayCamera: 저장된 촬영 폴더(image.png, depth.npy, K.json)를 매번 돌려준다.
"""
import json
import os
import threading
import time
from typing import Callable, List, Optional

import numpy as np

from ..config import ConfigError
from ..core import geometry as geo
from ..core import kin
from .base import Frame, RobotEvent, RobotModel, RobotState


class SimRobot:
    def __init__(self, model: RobotModel, joint=None, move_time: float = 0.4,
                 clock: Callable[[], float] = time.monotonic):
        self.model = model
        self.move_time = move_time
        self.clock = clock
        self.speed = 0.2
        self._lock = threading.Lock()
        q = list(joint or model.home_joint)
        pos, ori = geo.T_to_pose(kin.fk(model, q))
        self._from = (list(pos), list(ori), q)
        self._to = self._from
        self._t0 = -1e9
        self._events: List[RobotEvent] = []
        self._warning: Optional[str] = None
        self._fail: Optional[str] = None
        self.moves: List[List[float]] = []          # 받은 move_linear 목표 위치
        self.stop_calls = 0
        self.on_move: Optional[Callable[[int, list], None]] = None

    # ---- 시험용 조작 ----
    def fail_next(self, text: str) -> None:
        self._fail = text

    def set_warning(self, text: Optional[str]) -> None:
        self._warning = text

    def place(self, position, orientation=None) -> None:
        """그 자리에 바로 둔다(시험 준비)."""
        orientation = list(orientation) if orientation is not None else list(self._to[1])
        q = kin.ik(self.model, geo.pose_to_T(position, orientation), self.model.home_joint)
        with self._lock:
            self._from = self._to = (list(position), orientation,
                                     list(q if q is not None else self.model.home_joint))
            self._t0 = -1e9

    # ---- 규격 ----
    def _now(self):
        s = min(1.0, (self.clock() - self._t0) / self.move_time) if self.move_time > 0 else 1.0
        (p0, o0, q0), (p1, o1, q1) = self._from, self._to
        pos = [a + (b - a) * s for a, b in zip(p0, p1)]
        q = [a + (b - a) * s for a, b in zip(q0, q1)]
        return pos, (o1 if s >= 1.0 else o0), q, s < 1.0

    def state(self) -> RobotState:
        with self._lock:
            pos, ori, q, moving = self._now()
        w = [self._warning] if self._warning else []
        return RobotState(position=pos, orientation=list(ori), joint=q, servo_on=True, moving=moving,
                          speed=self.speed, can_move=not w and not moving, warnings=w)

    def events(self) -> List[RobotEvent]:
        with self._lock:
            out, self._events = self._events, []
        return out

    def move_linear(self, position, orientation) -> None:
        with self._lock:
            self.moves.append(list(position))
            n = len(self.moves)
            if self._fail:
                self._events.append(RobotEvent("rejected", self._fail))
                self._fail = None
                return
            pos, ori, q, _ = self._now()
            q1 = kin.ik(self.model, geo.pose_to_T(position, orientation), q)
            self._from = (pos, ori, q)
            self._to = (list(position), list(orientation), list(q1 if q1 is not None else q))
            self._t0 = self.clock()
        if self.on_move:
            self.on_move(n, list(position))

    def move_joint(self, joint) -> None:
        with self._lock:
            pos, ori, q, _ = self._now()
            p1, o1 = geo.T_to_pose(kin.fk(self.model, joint))
            self._from = (pos, ori, q)
            self._to = (list(p1), list(o1), list(joint))
            self._t0 = self.clock()

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1
            pos, ori, q, _ = self._now()
            self._from = self._to = (pos, ori, q)
            self._t0 = -1e9

    def set_speed(self, fraction: float) -> None:
        self.speed = float(fraction)

    def close(self) -> None:
        pass


class ReplayCamera:
    def __init__(self, folder: str):
        import cv2
        k_path = os.path.join(folder, "K.json")
        if not os.path.isfile(k_path):
            raise ConfigError(f"재생 폴더에 K.json 없음 ({k_path})")
        with open(k_path, encoding="utf-8") as f:
            self.K = np.array(json.load(f)["K"], np.float64)
        self.rgb = cv2.imread(os.path.join(folder, "image.png"))
        if self.rgb is None:
            raise ConfigError(f"재생 폴더에 image.png 없음 ({folder})")
        self.depth = np.load(os.path.join(folder, "depth.npy"))

    def capture(self) -> Frame:
        return Frame(self.rgb.copy(), self.depth.copy())

    def close(self) -> None:
        pass
