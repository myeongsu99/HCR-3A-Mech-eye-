"""겹친 장면 미리 라벨: 학습된 모델로 물건·종류를 찾고, SAM 2(상자 프롬프트)로 테두리를 다듬고, 뎁스로 위·아래를 정해
보이는 부분만 남긴다. 결과는 data/mixed_raw/labels/에 쓰고, poly_label.py가 그것을 띄워 사람이 고친다.
로봇·카메라 안 씀. 집는 통 밖 검출(옆 통 물건)은 뺀다.

실행: .\\.venv\\Scripts\\python.exe spike/vision/auto_label.py [--model <best.pt, 기본: 현장 site.json의 모델>] [--sheet 미리보기.jpg]
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, REPO]
import collect  # noqa: E402
import dataset as ds  # noqa: E402
import poly_label as pl  # noqa: E402

K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
MIN_IOU = 0.3            # SAM 테두리가 모델 마스크와 이만큼도 안 겹치면 엉뚱한 것을 딴 것 → 모델 마스크를 씀
BIN_PAD = 15.0           # 집는 통 자리보다 이만큼 넓게(벽 위 걸친 물건 포함), 밖은 옆 통


def iou(a, b):
    u = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / u if u else 0.0


def prelabel(img, depth, yolo, sam, gate, conf=0.25, device=None):
    """→ [(종류, 테두리)] 위 물건부터, 보이는 부분만."""
    r = yolo(img, conf=conf, retina_masks=True, verbose=False, **({"device": device} if device else {}))[0]
    if r.masks is None:
        return []
    sam.set_image(img)
    found = []
    for box, c, m in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.masks.data.cpu().numpy() > 0.5):
        v, u = np.nonzero(m)
        if len(u) == 0 or not gate[int(v.mean()), int(u.mean())]:
            continue
        s = sam.box_mask(box)
        found.append((r.names[int(c)], s if s is not None and iou(s, m) >= MIN_IOU else m))
    out, earlier = [], []
    for i in pl.order_top_first([m for _, m in found], depth if depth is not None else np.full(img.shape[:2], np.nan)):
        p = pl.mask_polygon(pl.visible_part(found[i][1], earlier))
        if p is None:
            continue
        out.append((found[i][0], p))
        earlier.append(pl.poly_mask(p, img.shape[:2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="인식 모델(기본: 현장 site.json이 쓰는 모델)")
    ap.add_argument("--site", default=os.path.join(REPO, "sites", "demo"))
    ap.add_argument("--sheet", help="미리보기 한 장(모든 사진 축소)")
    ap.add_argument("--device", help="cpu 등(학습이 GPU를 쓰는 중일 때)")
    args = ap.parse_args()
    from trashsort import config
    from ultralytics import YOLO
    cfg = config.load_site(args.site, check_files=False)
    model = args.model or cfg.model
    print("모델:", model)
    yolo, sam = YOLO(model), pl.Sam(device=args.device)
    T_cam, _ = collect.site_view(args.site)
    ws = cfg.workspace
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(pl.RAW, "images", "*.png")))
    tiles = []
    for name in names:
        img = cv2.imread(os.path.join(pl.RAW, "images", name + ".png"))
        dp = os.path.join(pl.RAW, "depth", name + ".npz")
        depth = ds.load_depth(pl.RAW, name) if os.path.exists(dp) else None
        gate = collect.bin_floor_roi(img.shape[:2], K, T_cam, ws["source_bin"], float(ws["table"]["z"]), clear=-BIN_PAD)
        objs = prelabel(img, depth, yolo, sam, gate, device=args.device)
        with open(os.path.join(pl.RAW, "labels", name + ".txt"), "w", encoding="utf-8") as f:
            f.write("".join(l + "\n" for l in pl.label_lines(objs, img.shape[1], img.shape[0])))
        print(f"{name}: {len(objs)}개 " + ", ".join(c for c, _ in objs))
        if args.sheet:
            vis = cv2.convertScaleAbs(img, alpha=1.5)
            for c, p in objs:
                q = np.round(p).astype(np.int32)
                over = vis.copy()
                cv2.fillPoly(over, [q], pl.COLORS[c])
                vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
                cv2.polylines(vis, [q], True, pl.COLORS[c], 4)
            t = cv2.resize(vis, (480, 384))
            cv2.putText(t, name[-6:], (5, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles.append(t)
    if args.sheet and tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(args.sheet, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    main()
