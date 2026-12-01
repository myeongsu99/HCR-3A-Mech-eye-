"""학습 데이터(YOLO 분할 형식) 저장 도우미.

폴더: <root>/images/<이름>.png, <root>/labels/<이름>.txt, <root>/data.yaml
라벨 한 줄 = 물건 하나: "종류번호 x1 y1 x2 y2 ..." (화면 크기로 나눈 0–1 좌표, 바깥 테두리 다각형)
"""
import os
from typing import List, Sequence

import cv2
import numpy as np

CLASSES = ("plastic_bottle", "can", "paper_cup")
MIXED = "mixed"           # 여러 종류가 섞이거나 겹친 장면(손으로 테두리 라벨, poly_label.py) 이름 앞머리
MIN_POLY_AREA = 200       # 이보다 작은 조각(화소)은 잡티로 버림
MIN_LABEL_AREA = 5000    # 학습 라벨로 쓸 최소 넓이(화소). 11-19 캔 한 개 약 8–10만, 어두운 캔 옆 뎁스 조각 600–4300
MERGE_GAP = 10.0          # 조각 합치기 거리(화소, 약 3mm). 따로 놓은 물건은 2cm 넘게(약 70화소) 떨어뜨림
APPROX_EPS = 1.5         # 테두리 단순화 허용 오차(화소). 1280×1024에서 물건 테두리 모양은 그대로, 점 수만 줄임


def mask_to_polygons(mask: np.ndarray, min_area: float = MIN_POLY_AREA) -> List[np.ndarray]:
    """bool 마스크 → 바깥 테두리 다각형들 [(N, 2) 화소 좌표]. 안쪽 구멍(뎁스 빈 곳)은 무시."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        p = cv2.approxPolyDP(c, APPROX_EPS, True).reshape(-1, 2)
        if len(p) >= 3:
            polys.append(p)
    return polys


def yolo_seg_line(cls_id: int, polygon: np.ndarray, w: int, h: int) -> str:
    xy = np.asarray(polygon, np.float64) / [w, h]
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in np.clip(xy, 0.0, 1.0).ravel())


def lines_from_scene(scene, cls_id: int, hull: bool = False, min_area: float = MIN_LABEL_AREA) -> List[str]:
    """뎁스로 찾은 물건마다 라벨 한 줄. 작은 잡티·조각은 빼고, 화면 가장자리에 걸린 물건(일부만 보임)은 넣는다.
    hull: 테두리를 볼록 껍질로(반짝이는 가장자리의 뎁스 빈 곳 메움). 위에서 본 캔·종이컵은 볼록, 병은 목이 오목해 끔."""
    h, w = scene.labels.shape
    polys = []
    for o in scene.objects:
        if any(r.startswith("작음") for r in o.reasons):
            continue
        polys += mask_to_polygons(scene.labels == o.label, min_area)
    if hull:
        polys = merge_overlapping_hulls(polys)
    return [yolo_seg_line(cls_id, p, w, h) for p in polys]


def _hull(p: np.ndarray) -> np.ndarray:
    return cv2.convexHull(np.asarray(p, np.int32).reshape(-1, 1, 2)).reshape(-1, 2)


def _hull_gap(a: np.ndarray, b: np.ndarray) -> float:
    """두 볼록 다각형 사이 거리(화소). 겹치면 0. 볼록끼리는 가장 가까운 곳이 한쪽 꼭짓점이므로 꼭짓점만 본다."""
    area, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    if area > 0:
        return 0.0
    d = [-cv2.pointPolygonTest(q.reshape(-1, 1, 2).astype(np.float32), (float(x), float(y)), True)
         for p, q in ((a, b), (b, a)) for x, y in p]
    return max(0.0, min(d))


def merge_overlapping_hulls(polys: List[np.ndarray], gap: float = MERGE_GAP) -> List[np.ndarray]:
    """볼록 껍질끼리 겹치거나 gap 화소 안으로 붙어 있으면 한 물건(반사로 갈라진 조각, 컵 입구 띠)으로 보고 합친다."""
    hulls = [_hull(p) for p in polys]
    merged = True
    while merged:
        merged = False
        for i in range(len(hulls)):
            for j in range(i + 1, len(hulls)):
                if _hull_gap(hulls[i], hulls[j]) <= gap:
                    hulls[i] = _hull(np.vstack([hulls[i], hulls[j]]))
                    del hulls[j]
                    merged = True
                    break
            if merged:
                break
    return hulls


def write_sample(root: str, name: str, img: np.ndarray, lines: Sequence[str], depth: np.ndarray = None):
    """depth를 주면 <root>/depth/<이름>.npz에 0.1mm 단위 uint16(0 = 뎁스 없음)으로 압축 저장."""
    if depth is not None:
        os.makedirs(os.path.join(root, "depth"), exist_ok=True)
        d = np.nan_to_num(np.asarray(depth, np.float64), nan=0.0)
        np.savez_compressed(os.path.join(root, "depth", name + ".npz"),
                            depth=np.clip(np.round(d * 10), 0, 65535).astype(np.uint16))
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    os.makedirs(os.path.join(root, "labels"), exist_ok=True)
    ip = os.path.join(root, "images", name + ".png")
    lp = os.path.join(root, "labels", name + ".txt")
    if not cv2.imwrite(ip, img):
        raise IOError(f"사진 저장 실패: {ip}")
    with open(lp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return ip, lp


def load_depth(root: str, name: str) -> np.ndarray:
    d = np.load(os.path.join(root, "depth", name + ".npz"))["depth"].astype(np.float32) / 10.0
    d[d == 0] = np.nan
    return d


def delete_sample(root: str, name: str) -> None:
    for p in (os.path.join(root, "images", name + ".png"), os.path.join(root, "labels", name + ".txt"),
              os.path.join(root, "depth", name + ".npz")):
        if os.path.exists(p):
            os.remove(p)


def split_names(names: Sequence[str], every: int = 5):
    """종류마다 이름(= 찍은 시각) 순으로 every장마다 1장을 검증으로. 나중에 찍은 사진은 뒤에 붙으므로
    사진을 더해도 기존 장의 학습/검증 배정이 바뀌지 않는다."""
    train, val = [], []
    for c in CLASSES + (MIXED,):
        mine = sorted(n for n in names if n.startswith(c + "_"))
        for i, n in enumerate(mine):
            (val if i % every == every // 2 else train).append(n)
    return train, val


def write_data_yaml(root: str) -> str:
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "data.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(root)}\ntrain: images\nval: images\nnames:\n")
        for i, name in enumerate(CLASSES):
            f.write(f"  {i}: {name}\n")
    return path
