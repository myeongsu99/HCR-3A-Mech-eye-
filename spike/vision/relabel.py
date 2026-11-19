"""저장된 뎁스(data/depth/*.npz)로 라벨을 다시 만든다. 라벨 규칙을 고친 뒤 다시 찍지 않고 쓰기 위함.
기존 라벨은 data/rejected/labels_<시각>/에 백업.
실행: .\.venv\Scripts\python.exe spike/vision/relabel.py [--root spike/vision/data] [--min-height 3]
"""
import argparse
import glob
import os
import shutil
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import collect  # noqa: E402
import dataset as ds  # noqa: E402

K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])   # 이 카메라 2D 내부 파라미터(collect --from과 같음)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=collect.DATA)
    ap.add_argument("--min-height", type=float, default=3.0)
    args = ap.parse_args()
    T_cam = collect.camera_pose()
    bak = os.path.join(args.root, "rejected", "labels_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(bak, exist_ok=True)
    for dp in sorted(glob.glob(os.path.join(args.root, "depth", "*.npz"))):
        name = os.path.basename(dp)[:-4]
        cls = next(c for c in ds.CLASSES if name.startswith(c + "_"))
        lp = os.path.join(args.root, "labels", name + ".txt")
        if not os.path.exists(lp):
            continue                                   # 지운 장
        old = sum(1 for l in open(lp, encoding="utf-8") if l.strip())
        shutil.copy(lp, bak)
        img = cv2.imread(os.path.join(args.root, "images", name + ".png"))
        _, lines = collect.label_shot(img, ds.load_depth(args.root, name), K, T_cam, ds.CLASSES.index(cls),
                                      args.min_height)
        ds.write_sample(args.root, name, img, lines)
        print(f"{name}: {old} -> {len(lines)}" + ("  <- 바뀜" if old != len(lines) else ""))
    print("기존 라벨 백업:", bak)


if __name__ == "__main__":
    main()
