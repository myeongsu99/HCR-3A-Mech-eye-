"""설정 단계 상태(setup_state.json): 어떤 단계가 언제 저장됐고, 앞 단계를 고쳐 다시 확인해야 하는 단계는 무엇인지."""
import json
import os
from typing import List

from .. import config

STEPS = ("connect", "handeye", "home", "bins", "workspace", "verify")
DEPENDENTS = {"connect": STEPS[1:], "handeye": ("workspace", "verify"), "home": ("bins", "workspace", "verify"),
              "bins": ("verify",), "workspace": ("verify",), "verify": ()}
FILENAME = "setup_state.json"
EXISTING = "기존 설정"


def _from_site(folder: str) -> dict:
    """상태 파일이 없을 때: site.json에 값이 있는 단계를 저장된 것으로 본다(확인 단계는 빼고)."""
    saved = {}
    try:
        cfg = config.load_site(folder, check_files=False, partial=True)
    except config.ConfigError:
        return {"saved": saved, "stale": []}
    if cfg.robot and cfg.camera and cfg.model:
        saved["connect"] = EXISTING
    if cfg.camera.get("hand_eye") and os.path.isfile(cfg.path(cfg.camera["hand_eye"])):
        saved["handeye"] = EXISTING
    if cfg.home is not None:
        saved["home"] = EXISTING
    if all(k in cfg.bins for k in ("can", "paper_cup", "plastic_bottle")):
        saved["bins"] = EXISTING
    if cfg.workspace.get("table") and cfg.workspace.get("source_bin"):
        saved["workspace"] = EXISTING
    return {"saved": saved, "stale": []}


def load_state(folder: str) -> dict:
    path = os.path.join(folder, FILENAME)
    if not os.path.isfile(path):
        return _from_site(folder)
    with open(path, encoding="utf-8") as f:
        st = json.load(f)
    return {"saved": dict(st.get("saved", {})), "stale": list(st.get("stale", []))}


def save_state(folder: str, st: dict) -> None:
    with open(os.path.join(folder, FILENAME), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def mark_saved(st: dict, step: str, now: str) -> dict:
    saved = dict(st["saved"])
    stale = [s for s in st["stale"] if s != step]
    for dep in DEPENDENTS[step]:
        if dep in saved and dep not in stale:
            stale.append(dep)
    saved[step] = now
    return {"saved": saved, "stale": sorted(stale, key=STEPS.index)}


def open_steps(st: dict) -> List[str]:
    """앞 단계가 모두 저장(그리고 다시 확인 필요가 아님)인 단계까지."""
    out = []
    for step in STEPS:
        out.append(step)
        if step not in st["saved"] or step in st["stale"]:
            break
    return out


def label(st: dict, step: str) -> str:
    if step in st["stale"]:
        return "다시 확인 필요"
    if step in st["saved"]:
        return "저장됨"
    return "열림" if step in open_steps(st) else "잠김"
