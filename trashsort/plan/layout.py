"""배치 입력(작업대·집는 통·담는 통·홈)과 현장 설정 사이 변환. 좌표는 로봇 베이스 기준 mm."""
import copy
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import config
from ..core import cell, kin
from ..core import geometry as hm

DROP_ABOVE = 48.0            # 놓는 점 = 담는 통 윗면보다 이만큼 위(도구 끝)
CORNER_INSET = 35.0          # 집는 통 구석 검사점: 벽에서 이만큼 안(캔·병 반지름 약 32mm)
CLASSES = ("can", "paper_cup", "plastic_bottle")
NAMES = {"can": "캔", "paper_cup": "종이컵", "plastic_bottle": "페트병"}
DEMO_SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sites", "demo")


@dataclass
class Layout:
    table: Dict[str, float]                  # x0 x1 y0 y1 z
    source_bin: Dict[str, float]             # x y deg w l h (안쪽 바닥 기준)
    bins: Dict[str, Tuple[float, float]]     # 담는 통 가운데 x, y
    bin_size: float
    bin_h: float
    home: Dict[str, float]                   # 플랜지 x y z rz (도구 수직)


def from_site(cfg) -> Layout:
    ws = cfg.workspace
    pos, ori = cfg.home
    return Layout(table={k: float(ws["table"][k]) for k in ("x0", "x1", "y0", "y1", "z")},
                  source_bin={k: float(ws["source_bin"][k]) for k in ("x", "y", "deg", "w", "l", "h")},
                  bins={c: (float(cfg.bins[c]["point"][0]), float(cfg.bins[c]["point"][1])) for c in CLASSES},
                  bin_size=float(ws["bin_size"]), bin_h=float(ws["bin_h"]),
                  home={"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "rz": float(ori[2])})


def demo() -> Layout:
    return from_site(config.load_site(DEMO_SITE, check_files=False))


def _num(v, label: str, positive: bool = False) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: 숫자를 입력하세요") from None
    if not math.isfinite(x):
        raise ValueError(f"{label}: 숫자를 입력하세요")
    if positive and x <= 0:
        raise ValueError(f"{label}: 0보다 커야 합니다")
    return x


def from_dict(d: dict) -> Layout:
    """화면 JSON → Layout. 잘못된 칸은 ValueError("<칸 이름>: …")."""
    try:
        t, s, b, h = d["table"], d["source_bin"], d["bins"], d["home"]
    except (KeyError, TypeError):
        raise ValueError("배치 입력이 비어 있습니다") from None
    table = {k: _num(t.get(k), f"작업대 {k}") for k in ("x0", "x1", "y0", "y1", "z")}
    source = {k: _num(s.get(k), f"집는 통 {k}", positive=k in ("w", "l", "h")) for k in ("x", "y", "deg", "w", "l", "h")}
    bins = {}
    for c in CLASSES:
        p = b.get(c) if isinstance(b, dict) else None
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"담는 통 {NAMES[c]}: x, y를 입력하세요")
        bins[c] = (_num(p[0], f"담는 통 {NAMES[c]} x"), _num(p[1], f"담는 통 {NAMES[c]} y"))
    home = {k: _num(h.get(k), f"홈 {k}") for k in ("x", "y", "z", "rz")}
    return Layout(table, source, bins, _num(d.get("bin_size"), "담는 통 크기", True),
                  _num(d.get("bin_h"), "담는 통 높이", True), home)


def to_dict(l: Layout) -> dict:
    return {"table": dict(l.table), "source_bin": dict(l.source_bin), "bins": {c: list(p) for c, p in l.bins.items()},
            "bin_size": l.bin_size, "bin_h": l.bin_h, "home": dict(l.home)}


def home_pose(l: Layout) -> Tuple[List[float], List[float]]:
    return [l.home["x"], l.home["y"], l.home["z"]], [180.0, 0.0, l.home["rz"]]


def home_joint(l: Layout, model) -> Optional[List[float]]:
    q = kin.ik(model, hm.pose_to_T(*home_pose(l)), model.home_joint)
    return None if q is None else [float(v) for v in q]


def bins_of(l: Layout) -> Dict[str, cell.Bin]:
    z = l.table["z"] + l.bin_h + DROP_ABOVE
    return {c: cell.Bin(np.array([x, y, z]), l.home["rz"]) for c, (x, y) in l.bins.items()}


def source_points(l: Layout) -> List[np.ndarray]:
    """집는 통 바닥의 가운데 + 안쪽 네 구석(벽에서 CORNER_INSET)."""
    s = l.source_bin
    a = math.radians(s["deg"])
    ex, ey = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    hu, hv = max(0.0, s["w"] / 2 - CORNER_INSET), max(0.0, s["l"] / 2 - CORNER_INSET)
    c = np.array([s["x"], s["y"]])
    pts = [c] + [c + ex * u + ey * v for u, v in ((-hu, -hv), (hu, -hv), (hu, hv), (-hu, hv))]
    return [np.array([p[0], p[1], l.table["z"]]) for p in pts]


def draft_site(l: Layout, model) -> dict:
    """site.json 초안(홈·담는 통·작업대). 연결 값과 손눈 보정은 현장에서."""
    pos, ori = home_pose(l)
    q = home_joint(l, model)
    home = {"position": pos, "orientation": ori}
    if q is not None:
        home["joint"] = q
    return {"home": home,
            "bins": {c: {"point": [round(float(v), 2) for v in b.point], "rz": b.rz} for c, b in bins_of(l).items()},
            "workspace": {"table": dict(l.table), "source_bin": dict(l.source_bin),
                          "bin_size": l.bin_size, "bin_h": l.bin_h}}
