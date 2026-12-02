"""배치 검토: 홈 자세, 카메라 거리, 홈 사진 범위, 집는 통 가운데·구석 → 담는 통 운영 경로."""
import math
import os
from types import SimpleNamespace
from typing import Optional

import numpy as np

from ..core import cell, vision
from ..core import geometry as hm
from ..core import grasp_plan as gp
from ..drivers.hcr3a import HCR3A_MODEL
from ..setup import checks, teach
from . import layout as lay

CAM_MIN, CAM_MAX = 300.0, 600.0          # 카메라 → 집는 통 바닥(mm)
PHOTO_MARGIN = 10.0                      # 사진 테두리 안쪽 여유(mm)
REFERENCE_K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])   # NANO-GL 2D
REFERENCE_SIZE = (1280, 1024)
OBJECT_Z = 32.0                          # 가상 물건 가운데 높이(바닥에서)
_MOUNT = None


def reference_mount():
    global _MOUNT
    if _MOUNT is None:
        _MOUNT = vision.load_mount(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_hand_eye.json"))
    return _MOUNT


def _inside(poly, p, margin) -> bool:
    """볼록 다각형(작업대 위, 순서 상관없음) 안에서 각 변까지 margin 이상."""
    P = np.array([q[:2] for q in poly])
    c = P.mean(axis=0)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n = np.array([-(b - a)[1], (b - a)[0]])
        n /= np.linalg.norm(n)
        if (c - a) @ n < 0:
            n = -n
        if (np.asarray(p[:2]) - a) @ n < margin:
            return False
    return True


def _item(key, label, ok, text):
    return {"key": key, "label": label, "ok": bool(ok), "text": text}


def review(l: lay.Layout, model=HCR3A_MODEL, mount=None) -> dict:
    mount = mount or reference_mount()
    c = cell.PickConfig(tip_offset=vision.TIP_OFFSET)
    labels = {"home": "홈 자세", "camera": "카메라 거리", "photo": "사진 범위",
              **{f"bin:{k}": f"{lay.NAMES[k]} 통" for k in lay.CLASSES}}
    pos, ori = lay.home_pose(l)
    q = lay.home_joint(l, model)
    if q is None:
        items = [_item("home", labels["home"], False, "홈 자세에 로봇이 닿지 않습니다")]
        items += [_item(k, labels[k], False, "홈을 먼저 고치세요") for k in labels if k != "home"]
        return {"passed": False, "items": items, "bad": [pos], "outline": [], "home_joint": None, "routes": {}}

    items, bad = [], []
    problems = teach.home_problems(model, SimpleNamespace(position=pos, orientation=ori, joint=q), mount)
    items.append(_item("home", labels["home"], not problems, problems[0] if problems else "문제 없음"))

    z = l.table["z"]
    sb = l.source_bin
    T_cam = vision.camera_T(pos, ori, q[5], mount)
    dist = float(np.linalg.norm(T_cam[:3, 3] - [sb["x"], sb["y"], z]))
    items.append(_item("camera", labels["camera"], CAM_MIN <= dist <= CAM_MAX,
                       f"카메라 → 집는 통 바닥 {dist:.0f}mm (허용 {CAM_MIN:.0f}–{CAM_MAX:.0f})"))

    outline = teach.photo_outline(REFERENCE_K, REFERENCE_SIZE, T_cam, z)
    corners = checks.source_corners(sb, z)
    out = [p for p in corners if not outline or not _inside(outline, p, PHOTO_MARGIN)]
    items.append(_item("photo", labels["photo"], not out,
                       "집는 통 전체가 홈 사진에 들어옵니다" if not out else
                       f"집는 통 모서리 {len(out)}곳이 홈 사진 밖(여유 {PHOTO_MARGIN:.0f}mm 포함)"))
    bad += [p.tolist() for p in out]

    home_T = hm.pose_to_T(pos, ori)
    bins = lay.bins_of(l)
    routes = {}
    names = ["가운데", "구석 1", "구석 2", "구석 3", "구석 4"]
    for cls in lay.CLASSES:
        first = None
        for name, p in zip(names, lay.source_points(l)):
            g = gp.Grasp(det=-1, cls=cls, center=np.array([p[0], p[1], z + OBJECT_Z]), yaw=0.0, open_w=60.0)
            steps, probs = cell.pick_sequence(g, home_T, bins, c, z + 2 * OBJECT_Z, mount, q[5], model, q_start=q)
            if name == "가운데":
                routes[cls] = steps
            if probs:
                bad.append([p[0], p[1], z + OBJECT_Z])
                first = first or f"{name}: {probs[0]}"
        items.append(_item(f"bin:{cls}", labels[f"bin:{cls}"], first is None,
                           "가운데·구석 4곳 모두 갈 수 있음" if first is None else first))
    return {"passed": all(i["ok"] for i in items), "items": items, "bad": bad, "outline": outline,
            "home_joint": q, "routes": routes}
