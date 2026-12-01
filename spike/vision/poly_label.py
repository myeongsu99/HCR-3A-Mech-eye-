"""겹친·섞인 장면 손 라벨: 물건마다 보이는 부분의 테두리를 클릭해 YOLO 분할 라벨로 저장. 로봇·카메라 안 씀.

찍기: collect.py --raw (라벨 없이 data/mixed_raw/에 저장). 오늘 홈 사진 폴더도 --add <폴더>로 넣을 수 있음.
실행: .\\.venv\\Scripts\\python.exe spike/vision/poly_label.py [--add <image.png·depth.npy 폴더> ...]
키(창): 1 페트병 · 2 캔 · 3 종이컵 (지금 그릴 종류)
        왼쪽 클릭 = 꼭짓점 추가 · 오른쪽 클릭 = 마지막 꼭짓점 취소
        Space = 이 물건 테두리 닫기 · z = 마지막 물건 지우기
        Enter = 이 장 저장하고 다음 · s = 건너뛰기 · x = 이 장 버리기 · Esc = 끝
요령: 겹친 물건은 위에 있는 물건부터, 아래 물건은 보이는 부분만 두른다(가려진 곳은 넣지 않음).
저장: data/images/mixed_<이름>.png, labels/…txt, depth/…npz. 끝난 원본은 mixed_raw에서 지움.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset as ds  # noqa: E402

DATA = os.path.join(HERE, "data")
RAW = os.path.join(DATA, "mixed_raw")
WIN = "poly-label"
SCALE = 0.75
VIEW_GAIN = 1.4
COLORS = {"plastic_bottle": (255, 160, 0), "can": (0, 200, 255), "paper_cup": (80, 255, 80)}


def label_lines(objects, w, h):
    """[(종류, [(x, y) 화소 ...])] → YOLO 라벨 줄들. 꼭짓점 3개 미만은 버림."""
    return [ds.yolo_seg_line(ds.CLASSES.index(c), np.asarray(p, float), w, h) for c, p in objects if len(p) >= 3]


def add_folders(folders, raw=RAW):
    """image.png + depth.npy 폴더(운전 홈 사진)를 mixed_raw에 넣는다. → 넣은 이름들"""
    names = []
    for f in folders:
        name = f"{ds.MIXED}_{os.path.basename(os.path.normpath(f))}"
        img = cv2.imread(os.path.join(f, "image.png"))
        if img is None:
            raise SystemExit(f"사진 없음: {f}")
        dp = os.path.join(f, "depth.npy")
        ds.write_sample(raw, name, img, [], depth=np.load(dp) if os.path.exists(dp) else None)
        names.append(name)
    return names


def move_to_data(name, img, lines, raw=RAW, data=DATA):
    dp = os.path.join(raw, "depth", name + ".npz")
    depth = ds.load_depth(raw, name) if os.path.exists(dp) else None
    ds.write_sample(data, name, img, lines, depth=depth)
    ds.delete_sample(raw, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs="*", default=[], help="image.png·depth.npy 폴더들을 먼저 mixed_raw에 넣기")
    args = ap.parse_args()
    if args.add:
        print("넣음:", ", ".join(add_folders(args.add)))
    todo = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(RAW, "images", "*.png")))
    print(f"라벨할 장 {len(todo)}장")
    state = {"pts": [], "cls": "can"}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["pts"].append((x / SCALE, y / SCALE))
        elif ev == cv2.EVENT_RBUTTONDOWN and state["pts"]:
            state["pts"].pop()

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    k = 0
    while k < len(todo):
        name = todo[k]
        img = cv2.imread(os.path.join(RAW, "images", name + ".png"))
        objects = []
        state["pts"] = []
        while True:
            vis = cv2.convertScaleAbs(img, alpha=VIEW_GAIN)
            for c, p in objects:
                q = np.round(p).astype(np.int32)
                over = vis.copy()
                cv2.fillPoly(over, [q], COLORS[c])
                vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
                cv2.polylines(vis, [q], True, COLORS[c], 2)
            if state["pts"]:
                q = np.round(state["pts"]).astype(np.int32)
                cv2.polylines(vis, [q], False, COLORS[state["cls"]], 2)
                for x, y in q:
                    cv2.circle(vis, (int(x), int(y)), 5, COLORS[state["cls"]], -1)
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 50), (0, 0, 0), -1)
            cv2.putText(vis, f"{k + 1}/{len(todo)} [{state['cls']}] {len(objects)} done  1/2/3=class  "
                        f"Space=close  z=undo obj  Enter=save  s=skip  x=discard",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[state["cls"]], 2)
            cv2.imshow(WIN, cv2.resize(vis, None, fx=SCALE, fy=SCALE))
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                print("끝")
                return
            if key in (ord("1"), ord("2"), ord("3")):
                state["cls"] = ds.CLASSES[key - ord("1")]
            elif key == 32 and len(state["pts"]) >= 3:
                objects.append((state["cls"], list(state["pts"])))
                state["pts"] = []
            elif key == ord("z") and objects:
                objects.pop()
            elif key == ord("s"):
                k += 1
                break
            elif key == ord("x"):
                ds.delete_sample(RAW, name)
                print(f"{name}: 버림")
                k += 1
                break
            elif key in (13, 10) and objects:
                move_to_data(name, img, label_lines(objects, img.shape[1], img.shape[0]))
                print(f"{name}: 저장 ({len(objects)}개)")
                k += 1
                break
    print("끝")


if __name__ == "__main__":
    main()
