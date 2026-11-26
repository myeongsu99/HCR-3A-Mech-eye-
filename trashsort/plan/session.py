"""배치 검토 세션: 화면 서버가 명령(review, save)을 넘기고 snapshot으로 그린다. 장비에 연결하지 않는다."""
import json
import os
from collections import deque
from datetime import datetime
from typing import Tuple

import numpy as np

from ..core import geometry as hm
from ..core import kin, vision
from ..drivers.hcr3a import HCR3A_MODEL
from . import layout as lay
from . import review as rv
from . import timing


class PlanSession:
    def __init__(self, layout: lay.Layout, model=HCR3A_MODEL):
        self.model = model
        self.layout = layout
        self._logs = deque(maxlen=50)
        self._reason = ""
        self._review()

    def log(self, text: str) -> None:
        self._logs.append(f"{datetime.now():%H:%M:%S} {text}")

    def _review(self) -> None:
        r = rv.review(self.layout, self.model)
        r["timing"] = timing.estimate(r["routes"], hm.pose_to_T(*lay.home_pose(self.layout))) if r["routes"] else None
        self.result = r
        bad = [i for i in r["items"] if not i["ok"]]
        self._reason = "합격" if not bad else f"불합격 {len(bad)}개"
        self.log(f"검토: {self._reason}")

    # ---------- 명령 ----------
    def command(self, name: str, args: dict) -> Tuple[bool, str]:
        fn = getattr(self, "_cmd_" + name, None)
        if fn is None:
            return False, f"모르는 명령: {name}"
        return fn(args or {})

    def _cmd_review(self, args):
        try:
            self.layout = lay.from_dict(args.get("layout") or {})
        except ValueError as exc:
            return False, str(exc)
        self._review()
        return True, self._reason

    def _cmd_save(self, args):
        """지정 폴더에 site.json 초안 + 검토 결과 + 설정 상태("초안")를 쓴다. 이미 설정된 현장에는 쓰지 않는다."""
        from .. import config
        from ..setup import state
        folder = str(args.get("folder") or "").strip()
        if not folder:
            return False, "저장할 현장 폴더를 입력하세요"
        folder = os.path.abspath(folder)
        site_path = os.path.join(folder, config.FILENAME)
        state_path = os.path.join(folder, state.FILENAME)
        if os.path.isfile(state_path):
            if state.load_state(folder)["saved"]:
                return False, "이미 설정된 현장입니다"
        elif os.path.isfile(site_path):
            return False, "이미 설정된 현장입니다"
        draft = lay.draft_site(self.layout, self.model)
        os.makedirs(folder, exist_ok=True)
        with open(site_path, "w", encoding="utf-8") as f:
            json.dump({"site": os.path.basename(folder), **draft}, f, ensure_ascii=False, indent=1)
        r = self.result
        with open(os.path.join(folder, "layout_report.json"), "w", encoding="utf-8") as f:
            json.dump({"date": datetime.now().isoformat(timespec="seconds"), "layout": lay.to_dict(self.layout),
                       "result": {"passed": r["passed"], "items": r["items"], "timing": r.get("timing")}},
                      f, ensure_ascii=False, indent=1)
        steps = [s for s in ("home", "bins", "workspace") if s != "home" or "joint" in draft["home"]]
        state.save_state(folder, {"saved": {}, "stale": [], "draft": steps})
        self.log(f"초안 저장: {folder}")
        return True, f"초안 저장: {folder}" + ("" if r["passed"] else " (검토 불합격 배치)")

    def estop(self):
        return False, "움직이는 장비 없음"

    def pause(self, reason: str = ""):
        return False, "움직이는 장비 없음"

    def image(self, name: str):
        return None

    # ---------- 화면 ----------
    def snapshot(self) -> dict:
        r = self.result
        l = self.layout
        q = r["home_joint"]
        path = []
        for steps in r["routes"].values():
            for st in steps:
                if st.kind == "move":
                    path += [T[:3, 3].tolist() for T in st.poses]
        snap = {"source": "배치 검토", "state": "준비", "reason": self._reason, "connected": True,
                "layout": lay.to_dict(l),
                "result": {"passed": r["passed"], "items": r["items"], "timing": r.get("timing")},
                "workspace": lay.draft_site(l, self.model)["workspace"],
                "bins": {c: b.point.tolist() for c, b in lay.bins_of(l).items()},
                "meshes": {"robot": self.model.name, "camera": "nano-gl"},
                "path": path, "bad": r["bad"],
                "marks": {"lines": [r["outline"]]} if r["outline"] else None,
                "log": list(self._logs), "frames": [], "camera": None}
        if q is not None:
            frames = kin.link_frames(self.model, q)
            X, sign = rv.reference_mount()
            snap["frames"] = [F.flatten().tolist() for F in frames]
            snap["camera"] = (vision.hand_T(frames[6], q[5], sign) @ X).flatten().tolist()
        return snap
