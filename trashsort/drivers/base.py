"""장비 연결 규격. 로봇·카메라·그리퍼 드라이버는 이 함수들만 갖추면 된다.

단위: 위치 mm, 각도 deg, 자세 = 플랜지(회전 R = Rz·Ry·Rx). 깊이는 mm, 값이 없으면 nan.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np


@dataclass
class RobotState:
    position: List[float]
    orientation: List[float]
    joint: List[float]
    servo_on: bool
    moving: bool
    speed: Optional[float]
    can_move: bool
    warnings: List[str] = field(default_factory=list)


@dataclass
class RobotEvent:
    kind: str            # "rejected"(컨트롤러가 명령 거부) | "error"
    text: str


@dataclass
class RobotModel:
    name: str                                    # 화면 메시 폴더 이름
    dh: Tuple[Tuple[float, float, float], ...]   # (a mm, alpha rad, d mm), 표준 DH 6개
    home_joint: List[float]
    elbow_margin: float = 5.0                    # |3축| < 이 값 = 팔 펴짐(특이점)
    j3_limit: float = 160.0


@dataclass
class Frame:
    rgb: np.ndarray      # (H, W, 3) uint8 BGR
    depth: np.ndarray    # (H, W) mm float, 없음 = nan


@runtime_checkable
class Robot(Protocol):
    model: RobotModel

    def state(self) -> Optional[RobotState]:
        """지금 상태. 연결이 안 됐으면 None."""

    def events(self) -> List[RobotEvent]:
        """쌓인 컨트롤러 알림을 꺼낸다(꺼낸 것은 비운다)."""

    def move_linear(self, position: Sequence[float], orientation: Sequence[float]) -> None:
        """직선 이동 명령을 보내기만 한다(기다리지 않음)."""

    def move_joint(self, joint: Sequence[float]) -> None:
        """관절 이동 명령을 보내기만 한다."""

    def stop(self) -> None: ...

    def set_speed(self, fraction: float) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class Camera(Protocol):
    K: np.ndarray        # 3×3, rgb 영상의 내부 행렬(깊이는 같은 화소에 맞춰져 있어야 함)

    def capture(self) -> Frame: ...

    def close(self) -> None: ...


@runtime_checkable
class Gripper(Protocol):
    real: bool           # False = 가짜(잡는 높이까지 내려가지 않음)

    def open(self, width_mm: float) -> None: ...

    def close(self, force: str) -> bool:
        """force: "gentle" | "strong". 잡혔으면 True."""
