"""3D 프린트용 통 STL 만들기(Bambu, 바닥 256 × 256mm). 실행:
  .\\.venv\\Scripts\\python.exe spike\\bins\\make_bins.py   → spike/bins/stl/*.stl

- 집는 통(3종을 섞어 담음): 안쪽 200(x) × 200(y), 깊이 60. 원래 권장 300은 프린터 바닥(256)을 넘어서 줄였고, 240은 바닥에 너무 꽉 맞아 출력이 안 돼서 200으로 줄임
- 담는 통(종류별 3개, 같은 파일을 3번 출력): 안쪽 160 × 160, 바깥 높이 100

모양: 둥근 모서리 사각 통. 위 테두리와 바닥 바깥 모서리에 작은 모따기(바닥 퍼짐 방지),
안쪽 바닥과 벽 사이에 45° 경사(물건이 구석에 끼지 않고 손가락이 덜 걸리게).
메시는 단면 윤곽(같은 점 개수의 둥근 사각형)을 높이별로 이어서 만든다 → 항상 닫힌 몸체.
"""
import math
import os
import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

BED = 256.0          # Bambu X1/P1/A1 바닥(mm)
BED_MARGIN = 5.0
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl")


@dataclass
class BinSpec:
    name: str
    inner_w: float       # 안쪽 x(mm)
    inner_l: float       # 안쪽 y
    depth: float         # 안쪽 깊이(바닥 윗면 → 테두리)
    wall: float = 2.4
    floor: float = 2.4
    radius: float = 10.0     # 바깥 모서리 반지름
    chamfer: float = 0.6     # 위 테두리·바닥 바깥 모서리
    fillet: float = 5.0      # 안쪽 바닥-벽 45° 경사 폭
    k: int = 12              # 모서리 하나의 분할 수


SOURCE = BinSpec("bin_source_200x200x60", 200.0, 200.0, 60.0)
TARGET = BinSpec("bin_target_160x160x100", 160.0, 160.0, 98.0, wall=2.0, floor=2.0)


def rounded_rect(hw: float, hl: float, r: float, k: int) -> np.ndarray:
    """반폭 hw·hl, 모서리 반지름 r의 둥근 사각형, 반시계, 4(k+1)점."""
    if r <= 0:
        raise ValueError("모서리 반지름이 0 이하: radius를 wall + fillet보다 크게")
    pts = []
    for (sx, sy), a0 in (((1, 1), 0.0), ((-1, 1), 90.0), ((-1, -1), 180.0), ((1, -1), 270.0)):
        cx, cy = sx * (hw - r), sy * (hl - r)
        for i in range(k + 1):
            a = math.radians(a0 + 90.0 * i / k)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)


def profile(s: BinSpec) -> List[Tuple[float, float]]:
    """(바깥에서 안으로 들어간 거리, 높이): 바닥 바깥 → 바깥 벽 → 테두리 → 안쪽 벽 → 안쪽 바닥."""
    H, t, c, f = s.floor + s.depth, s.wall, s.chamfer, s.fillet
    pts = [(c, 0.0), (0.0, c), (0.0, H - c), (c, H), (t - c, H), (t, H - c), (t, s.floor + f), (t + f, s.floor)]
    out = []
    for p in pts:
        if not out or abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    return out


def bin_mesh(s: BinSpec) -> Tuple[np.ndarray, np.ndarray]:
    """→ (꼭짓점 N×3, 삼각형 M×3). 바깥 바닥 가운데가 원점, 바닥 z = 0."""
    rings = []
    for d, z in profile(s):
        xy = rounded_rect(s.inner_w / 2 + s.wall - d, s.inner_l / 2 + s.wall - d, s.radius - d, s.k)
        rings.append(np.column_stack([xy, np.full(len(xy), z)]))
    n = len(rings[0])
    V = np.vstack(rings + [[[0.0, 0.0, 0.0]], [[0.0, 0.0, s.floor]]])
    bottom_c, floor_c = len(V) - 2, len(V) - 1
    F = []
    for i in range(len(rings) - 1):                     # 윤곽 사이 띠: 법선 = 접선 × 진행 방향 = 재료 바깥
        a, b = i * n, (i + 1) * n
        for j in range(n):
            j1 = (j + 1) % n
            F += [(a + j, a + j1, b + j1), (a + j, b + j1, b + j)]
    last = (len(rings) - 1) * n
    for j in range(n):
        j1 = (j + 1) % n
        F.append((bottom_c, j1, j))                      # 바깥 바닥(아래 향함)
        F.append((floor_c, last + j, last + j1))         # 안쪽 바닥(위 향함)
    return V, np.array(F, dtype=np.int64)


def write_stl(path: str, V: np.ndarray, F: np.ndarray) -> None:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nrm = np.cross(b - a, c - a)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"], rec["v"] = nrm, np.stack([a, b, c], axis=1)
    with open(path, "wb") as f:
        f.write(b"HCR-3A bin".ljust(80, b" "))
        f.write(struct.pack("<I", len(F)))
        f.write(rec.tobytes())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for s in (SOURCE, TARGET):
        V, F = bin_mesh(s)
        p = os.path.join(OUT_DIR, s.name + ".stl")
        write_stl(p, V, F)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0 / 1000.0
        size = V.max(axis=0) - V.min(axis=0)
        print(f"{p}\n  바깥 {size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f}mm, 몸체 {vol:.0f}cm³ "
              f"(PLA 꽉 채우면 약 {vol * 1.24:.0f}g), 삼각형 {len(F)}")


if __name__ == "__main__":
    main()
