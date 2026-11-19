"""학습 사진 모으기: 한 종류만 떨어뜨려 놓고 찍으면 뎁스 물건 찾기 덩어리를 그 종류 라벨로 자동 저장한다.

로봇은 움직이지 않는다(연결도 안 함). 카메라는 새 홈 위치에 있어야 한다.
뎁스 높이만 쓰므로 6축 각도는 필요 없다: 홈에서 플랜지가 수직이라 6축 회전은 작업대 기울기를 바꾸지 않는다.

실행:
  .\\.venv\\Scripts\\python.exe spike/vision/collect.py --label can
  .\\.venv\\Scripts\\python.exe spike/vision/collect.py --label paper_cup
  저장된 촬영(image.png + depth.npy 폴더)으로 한 장:  --from <폴더>
키: Enter/Space 찍고 저장 · d 방금 저장한 장 지우기 · Esc 끝
요령: 한 장에 그 종류 1–3개, 서로 떨어뜨려(붙으면 한 덩어리가 됨). 장마다 위치·방향·굴린 면을 바꾼다.

저장: spike/vision/data/images/<종류>_<시각>.png, labels/<같은 이름>.txt, depth/<같은 이름>.npz(다시 라벨용), data.yaml
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "spike", "point"), os.path.join(REPO, "spike", "calib"), REPO]
import dataset as ds  # noqa: E402
import find_objects as fo  # noqa: E402

DATA = os.path.join(HERE, "data")
WIN = "collect"
SCALE = 0.6
HULL_CLASSES = {"can", "paper_cup"}   # 위에서 보면 볼록: 테두리 홈(뎁스 빈 곳)을 볼록 껍질로 메움
COLORS = {"plastic_bottle": (255, 160, 0), "can": (0, 200, 255), "paper_cup": (80, 255, 80)}


def camera_pose():
    import click_point as cp
    import handeye_math as hm
    import pointing as pt
    X, sign = pt.load_hand_eye(os.path.join(REPO, "spike", "calib", "hand_eye_result.json"))
    home = cp.load_home(cp.HOME_PATH)
    if home is None:
        raise SystemExit(f"홈이 없습니다: {cp.HOME_PATH}")
    return hm.wrist_T(hm.pose_to_T(*home), 0.0, sign) @ X


def label_shot(img, depth, K, T_cam, cls_id, min_height):
    scene = fo.find_objects(depth, K, T_cam, min_height=min_height)
    return scene, ds.lines_from_scene(scene, cls_id, hull=ds.CLASSES[cls_id] in HULL_CLASSES)


def draw(img, lines, label, counts, message):
    vis = img.copy()
    h, w = vis.shape[:2]
    color = COLORS[label]
    for line in lines:
        p = (np.array(line.split()[1:], np.float64).reshape(-1, 2) * [w, h]).astype(np.int32)
        over = vis.copy()
        cv2.fillPoly(over, [p], color)
        vis = cv2.addWeighted(over, 0.4, vis, 0.6, 0)
        cv2.polylines(vis, [p], True, color, 3)
    status = "  ".join(f"{n}:{counts.get(n, 0)}" for n in ds.CLASSES)
    cv2.rectangle(vis, (0, 0), (w, 95), (0, 0, 0), -1)
    cv2.putText(vis, f"[{label}] {message}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    cv2.putText(vis, status + "   Enter=shot  d=delete last  Esc=quit", (15, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis


def count_existing(root):
    counts = {}
    labels = os.path.join(root, "labels")
    if os.path.isdir(labels):
        for f in os.listdir(labels):
            for n in ds.CLASSES:
                if f.startswith(n + "_"):
                    counts[n] = counts.get(n, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=ds.CLASSES)
    ap.add_argument("--root", default=DATA)
    ap.add_argument("--min-height", type=float, default=3.0,
                    help="작업대보다 이만큼 높은 화소를 물건으로(mm). 낮을수록 테두리가 바닥까지 붙음")
    ap.add_argument("--from", dest="src", help="image.png + depth.npy 폴더로 한 장만 라벨")
    args = ap.parse_args()
    cls_id = ds.CLASSES.index(args.label)
    ds.write_data_yaml(args.root)
    T_cam = camera_pose()

    if args.src:
        img = cv2.imread(os.path.join(args.src, "image.png"))
        depth = np.load(os.path.join(args.src, "depth.npy"))
        K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])   # 이 카메라 2D 내부 파라미터
        scene, lines = label_shot(img, depth, K, T_cam, cls_id, args.min_height)
        name = f"{args.label}_{time.strftime('%Y%m%d_%H%M%S')}"
        ds.write_sample(args.root, name, img, lines, depth=depth)
        cv2.imwrite(os.path.join(args.root, "last_preview.png"),
                    cv2.resize(draw(img, lines, args.label, count_existing(args.root), f"{len(lines)} objects"),
                               None, fx=0.5, fy=0.5))
        print(f"{name}: 물건 {len(lines)}개 저장, 미리보기 {os.path.join(args.root, 'last_preview.png')}")
        return

    import click_point as cp
    cam = cp.RGBDCamera()
    counts = count_existing(args.root)
    last = None
    img = np.zeros((1024, 1280, 3), np.uint8)
    lines, message = [], "press Enter to shoot"
    cv2.namedWindow(WIN)
    try:
        while True:
            cv2.imshow(WIN, cv2.resize(draw(img, lines, args.label, counts, message), None, fx=SCALE, fy=SCALE))
            key = cv2.waitKey(50) & 0xFF
            if key == 27:
                break
            if key in (13, 10, 32):
                img, depth = cam.capture_rgbd()
                try:
                    _, lines = label_shot(img, depth, cam.K, T_cam, cls_id, args.min_height)
                except ValueError as exc:
                    lines, message = [], "failed (see console)"; print("실패:", exc)
                    continue
                if not lines:
                    message = "no object found - not saved"; print("물건을 못 찾음, 저장 안 함")
                    continue
                last = f"{args.label}_{time.strftime('%Y%m%d_%H%M%S')}"
                ds.write_sample(args.root, last, img, lines, depth=depth)
                counts[args.label] = counts.get(args.label, 0) + 1
                message = f"saved {last} ({len(lines)})"
                print(message)
            elif key == ord("d") and last:
                ds.delete_sample(args.root, last)
                counts[args.label] -= 1
                message = f"deleted {last}"
                print(message)
                last, lines = None, []
    finally:
        cam.close()
        cv2.destroyAllWindows()
    print("모은 장수:", counts)


if __name__ == "__main__":
    main()
