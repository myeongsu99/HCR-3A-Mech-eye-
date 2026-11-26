"""설정 보고서(setup_report.json): 설정 값·손눈 흩어짐·확인 a·b·c 결과와 합격 여부. 운영 시작 때 경고에도 쓴다."""
import json
import os
from datetime import datetime
from typing import Optional

from .. import config
from . import checks, handeye, state

FILENAME = "setup_report.json"
BIN_NAMES = ("can", "paper_cup", "plastic_bottle")


def _hand_eye(cfg) -> Optional[dict]:
    rel = cfg.camera.get("hand_eye")
    if not rel or not os.path.isfile(cfg.path(rel)):
        return None
    with open(cfg.path(rel), encoding="utf-8") as f:
        he = json.load(f)
    passed = he.get("passed")
    if passed is None:
        passed = he.get("spread_mm", 99) <= handeye.PASS_MM and he.get("spread_deg", 99) <= handeye.PASS_DEG
    return {"mount": he.get("mount"), "spread_mm": he.get("spread_mm"), "spread_deg": he.get("spread_deg"),
            "passed": bool(passed)}


def build(folder: str, cfg, st: dict, results: dict, version: str) -> dict:
    """results = {"a": "맞음|다름", "b_mm": float, "c": {통: "도착|거부: …|경로 문제: …"}}."""
    reasons = []
    missing = [s for s in state.STEPS[:-1] if s not in st["saved"]]
    if missing:
        reasons.append(f"저장 안 된 단계: {', '.join(missing)}")
    stale = [s for s in st["stale"] if s != "verify"]
    if stale:
        reasons.append(f"다시 확인 필요한 단계: {', '.join(stale)}")
    he = _hand_eye(cfg)
    if he is None:
        reasons.append("손눈 보정 결과 없음")
    elif not he["passed"]:
        reasons.append(f"손눈 보정 불합격(흩어짐 {he['spread_mm']:.2f}mm / {he['spread_deg']:.2f}°)")
    a, b_mm, c = results.get("a"), results.get("b_mm"), results.get("c") or {}
    if a != "맞음":
        reasons.append("확인 a: 홈 사진 겹쳐 그리기가 실제와 다름" if a else "확인 a: 안 함")
    b_ok = b_mm is not None and b_mm <= checks.POINT_PASS_MM
    if not b_ok:
        reasons.append(f"확인 b: 어긋남 {b_mm:.1f}mm > {checks.POINT_PASS_MM:g}mm" if b_mm is not None else "확인 b: 안 함")
    for cls in BIN_NAMES:
        if c.get(cls) != "도착":
            reasons.append(f"확인 c: {cls} {c.get(cls) or '안 함'}")
    return {"date": datetime.now().isoformat(timespec="seconds"), "version": version, "site": cfg.site,
            "robot": {"model": cfg.robot.get("driver"), "host": cfg.robot.get("host")},
            "camera": {"driver": cfg.camera.get("driver"), "serial": cfg.camera.get("serial")},
            "steps": dict(st["saved"]), "hand_eye": he,
            "home": None if cfg.home is None else {"position": cfg.home[0], "orientation": cfg.home[1],
                                                   "joint": cfg.home_joint},
            "bins": cfg.bins, "workspace": cfg.workspace,
            "verify": {"a": a, "b_mm": b_mm, "b_passed": b_ok, "c": c},
            "passed": not reasons, "reasons": reasons}


def write(folder: str, report: dict) -> str:
    path = os.path.join(folder, FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return path


def read(folder: str) -> Optional[dict]:
    path = os.path.join(folder, FILENAME)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_warning(folder: str) -> Optional[str]:
    """운영 시작 때 보여 줄 한 줄. 문제가 없으면 None."""
    r = read(folder)
    if r is None:
        return "설정 보고서가 없습니다(python -m trashsort setup으로 확인하세요)"
    if not r.get("passed"):
        why = (r.get("reasons") or ["이유 없음"])[0]
        return f"설정 보고서가 불합격입니다: {why}"
    site = os.path.join(folder, config.FILENAME)
    if os.path.getmtime(site) > os.path.getmtime(os.path.join(folder, FILENAME)) + 1e-3:
        return "설정이 보고서 뒤에 바뀌었습니다(python -m trashsort setup으로 다시 확인하세요)"
    return None
