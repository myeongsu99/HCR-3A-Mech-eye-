"""그리퍼 명령(바꿔 끼우기). 그리퍼가 만들어질 때까지는 FakeGripper(출력하고 기다리기만).

나중에 PlcGripper: PC → USB-RS232 → LS XBC-DR30SU 내장 RS-232C, Modbus RTU(PLC가 슬레이브, PC는 pymodbus)
→ PLC가 내장 RS-485로 MS3008 드라이버를 움직인다. 아래 레지스터 약속은 PLC 프로그램과 맞춰 정할 가정값.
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

    def open(self, width: float) -> None:
        self.log.append(("open", width))
        print(f"  [가짜 그리퍼] 벌리기 {width:.0f}mm")
        time.sleep(self.delay)

    def close(self, force: str) -> bool:
        if force not in FORCES:
            raise ValueError(f"힘은 {FORCES} 중 하나: {force}")
        self.log.append(("close", force))
        print(f"  [가짜 그리퍼] 닫기 ({force})")
        time.sleep(self.delay)
        return True                  # 잡았는지 모름 → 잡았다고 봄


class PlcGripper:
    """가정한 레지스터 약속(PLC 프로그램을 만들 때 확정):
    쓰기 40001 명령(0 정지, 1 벌리기, 2 닫기), 40002 폭(0.1mm), 40003 힘(1 약, 2 강)
    읽기 30001 상태(0 대기, 1 동작 중, 2 완료, 9 오류), 30002 현재 폭(0.1mm), 30003 잡힘(0/1)"""
    real = True

    def __init__(self, port: str, slave: int = 1, baud: int = 9600):
        raise NotImplementedError("PLC 그리퍼는 PLC 프로그램과 배선이 정해진 뒤에 만든다(pymodbus)")
