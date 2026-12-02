"""그리퍼 드라이버.

FakeGripper: 실제 그리퍼 없이 명령을 기록하고 동작 시간만 기다린다.
IoGripper: 로봇 제어기 DO로 PLC에 열기·닫기를 명령하고, PLC가 돌려주는 DI(열림·닫힘 램프와 같은 신호)로 확인한다.
  배선(기본값): 로봇 DO0 → PLC 열기 입력, DO1 → 닫기 입력, PLC 열림 출력 → 로봇 DI0, 닫힘 출력 → DI1.
  PLC 래더: 열기 입력 → 열림 켜고 닫힘 끔, 닫기 입력 → 닫힘 켜고 열림 끔, 둘 다 켜지면 그대로.
"""
import time
from typing import List, Tuple

FORCES = ("gentle", "strong")      # 종이컵 = gentle(찌그러지지 않게), 캔·병 = strong


class FakeGripper:
    """실제 그리퍼 없음: 명령을 출력하고 기록하고 동작 시간만큼 기다린다."""
    real = False

    def __init__(self, delay: float = 1.0):
        self.delay = delay
        self.log: List[Tuple[str, object]] = []

    def open(self, width_mm: float) -> None:
        self.log.append(("open", width_mm))
        print(f"  [가짜 그리퍼] 벌리기 {width_mm:.0f}mm")
        time.sleep(self.delay)

    def close(self, force: str) -> bool:
        if force not in FORCES:
            raise ValueError(f"힘은 {FORCES} 중 하나: {force}")
        self.log.append(("close", force))
        print(f"  [가짜 그리퍼] 닫기 ({force})")
        time.sleep(self.delay)
        return True                  # 잡았는지 모름 → 잡았다고 봄


class GripperError(RuntimeError):
    pass


class IoGripper:
    """램프로 열림·닫힘만 확인한다(잡았는지는 모름): real = False → 잡는 높이까지 내려가지 않는다."""
    real = False

    def __init__(self, io, open_do: int = 0, close_do: int = 1, open_di: int = 0, close_di: int = 1,
                 timeout: float = 2.0, poll: float = 0.02):
        if open_do == close_do:
            raise ValueError(f"열기·닫기 DO 번호가 같습니다: {open_do}")
        if open_di == close_di:
            raise ValueError(f"열림·닫힘 DI 번호가 같습니다: {open_di}")
        self.io = io
        self.open_do, self.close_do, self.open_di, self.close_di = open_do, close_do, open_di, close_di
        self.timeout, self.poll = timeout, poll

    def open(self, width_mm: float) -> None:
        self._command(self.open_do, self.close_do, self.open_di, self.close_di, "열림")

    def close(self, force: str) -> bool:
        if force not in FORCES:
            raise ValueError(f"힘은 {FORCES} 중 하나: {force}")
        self._command(self.close_do, self.open_do, self.close_di, self.open_di, "닫힘")
        return True                  # 램프만 있음 → 잡았다고 봄

    def state(self) -> str:
        di = self.io.di()
        o = self._bit(di, self.open_di)
        c = self._bit(di, self.close_di)
        if o and c:
            return "이상(둘 다 켜짐)"
        return "열림" if o else "닫힘" if c else "모름"

    def disconnect(self) -> None:
        close = getattr(self.io, "close", None)
        if close:
            close()

    @staticmethod
    def _bit(di, n) -> int:
        return di[n] if n < len(di) else 0

    def _command(self, on_do, off_do, on_di, off_di, name) -> None:
        self.io.set_do(off_do, False)            # 먼저 반대쪽을 끈다(둘 다 켜짐 = PLC가 무시)
        self.io.set_do(on_do, True)
        deadline = time.monotonic() + self.timeout
        while True:
            di = self.io.di()
            if self._bit(di, on_di) and not self._bit(di, off_di):
                return
            if time.monotonic() > deadline:
                raise GripperError(
                    f"그리퍼 {name} 확인 실패: DO{on_do}을 켠 뒤 {self.timeout:g}초 안에 DI{on_di}이 켜지지 않았습니다"
                    f"(지금 DI{on_di}={self._bit(di, on_di)}, DI{off_di}={self._bit(di, off_di)}). "
                    "PLC 전원·래더와 로봇–PLC 배선을 확인하세요")
            time.sleep(self.poll)
