"""경유점 목록, JSON 파일 형식, 관절 이동 분할. 로봇 없이 시험할 수 있다."""
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

FORMAT = "hcr3a-teach/1"


class ProgramError(ValueError):
    """str()이 사용자에게 보여 줄 사유다."""


@dataclass
class Point:
    name: str
    joint: List[float]
    flange: List[float]
    saved_at: str


@dataclass
class Program:
    points: List[Point] = field(default_factory=list)
    created: str = ""
    robot_model: str = "HCR3"

    def next_name(self) -> str:
        used = {p.name for p in self.points}
        n = 1
        while f"P{n}" in used:
            n += 1
        return f"P{n}"

    def add(self, point: Point) -> None:
        self.points.append(point)

    def remove(self, index: int) -> None:
        del self.points[index]

    def move(self, index: int, delta: int) -> int:
        target = index + delta
        if not 0 <= target < len(self.points):
            return index
        self.points[index], self.points[target] = self.points[target], self.points[index]
        return target

    def rename(self, index: int, name: str) -> None:
        name = name.strip()
        if not name:
            raise ProgramError("이름이 비어 있습니다")
        self.points[index].name = name


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _numbers(values, count: int, label: str) -> List[float]:
    if not isinstance(values, list) or len(values) != count or not all(_is_number(v) for v in values):
        raise ProgramError(f"{label}: 유한한 숫자 {count}개가 필요합니다")
    return [float(v) for v in values]


def save_program(program: Program, path: str) -> None:
    if not program.created:
        program.created = datetime.now().isoformat(timespec="seconds")
    body = {"format": FORMAT, "robot_model": program.robot_model, "created": program.created,
            "points": [asdict(p) for p in program.points]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=2, allow_nan=False)


def load_program(path: str) -> Program:
    try:
        with open(path, encoding="utf-8") as f:
            body = json.load(f)
    except (OSError, ValueError) as exc:
        raise ProgramError(f"파일을 읽을 수 없습니다: {exc}") from exc
    if not isinstance(body, dict) or body.get("format") != FORMAT:
        raise ProgramError(f"형식이 {FORMAT}이 아닙니다")
    raw_points = body.get("points")
    if not isinstance(raw_points, list):
        raise ProgramError("points 목록이 없습니다")
    points = []
    for i, raw in enumerate(raw_points, 1):
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
            raise ProgramError(f"{i}번째 점의 이름이 없습니다")
        name = raw["name"]
        points.append(Point(name, _numbers(raw.get("joint"), 6, f"{name} 관절"),
                            _numbers(raw.get("flange"), 6, f"{name} 플랜지"),
                            str(raw.get("saved_at", ""))))
    return Program(points, str(body.get("created", "")), str(body.get("robot_model", "HCR3")))


def out_of_range(program: Program, ranges: Sequence[Tuple[float, float]]) -> Optional[str]:
    for p in program.points:
        for k, (value, (low, high)) in enumerate(zip(p.joint, ranges), 1):
            if not low <= value <= high:
                return f"{p.name}의 J{k} {value}°가 범위({low}~{high}°)를 벗어났습니다"
    return None


def split_move(start: Sequence[float], end: Sequence[float], max_step: float = 30.0) -> List[List[float]]:
    max_diff = max(abs(b - a) for a, b in zip(start, end))
    n = max(1, math.ceil(max_diff / max_step - 1e-9))
    segments = [[a + (b - a) * i / n for a, b in zip(start, end)] for i in range(1, n)]
    segments.append(list(end))
    return segments
