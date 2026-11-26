"""배치 검토 세션: 화면 서버가 명령(review, save)을 넘기고 snapshot으로 그린다. 장비에 연결하지 않는다."""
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
