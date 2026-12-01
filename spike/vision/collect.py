"""학습 사진 모으기: 한 종류만 떨어뜨려 놓고 찍으면 뎁스 물건 찾기 덩어리를 그 종류 라벨로 자동 저장한다.

로봇은 움직이지 않는다(연결도 안 함). 카메라는 새 홈 위치에 있어야 한다.
뎁스 높이만 쓰므로 6축 각도는 필요 없다: 홈에서 플랜지가 수직이라 6축 회전은 작업대 기울기를 바꾸지 않는다.

실행:
  .\\.venv\\Scripts\\python.exe spike/vision/collect.py --label can
  .\\.venv\\Scripts\\python.exe spike/vision/collect.py --label paper_cup
  저장된 촬영(image.png + depth.npy 폴더)으로 한 장:  --from <폴더>
  집는 통 안에서 찍기(통 바닥 영역만 라벨, 로봇은 홈):  --site sites/demo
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


BIN_WALL_CLEAR = 5.0      # 집는 통 안에서 찍을 때 벽에서 이만큼 안쪽 바닥만 본다(mm). 벽·테두리가 물건으로 잡히지 않게


def bin_floor_roi(shape, K, T_cam, sb, floor_z, clear=BIN_WALL_CLEAR):
    """집는 통 안쪽 바닥(벽에서 clear 안쪽)이 화면에 비치는 영역 (H, W) bool. sb = site.json의 source_bin."""
    a = np.radians(float(sb["deg"]))
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    hw, hl = float(sb["w"]) / 2 - clear, float(sb["l"]) / 2 - clear
    c = np.array([float(sb["x"]), float(sb["y"])])
    px = []
    for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = np.r_[c + su * hw * u + sv * hl * v, floor_z]
        pc = T_cam[:3, :3].T @ (p - T_cam[:3, 3])
        px.append([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])
    roi = np.zeros(shape, np.uint8)
    cv2.fillPoly(roi, [np.round(px).astype(np.int32)], 1)
    return roi.astype(bool)


FLOOR_TOL = 3.0           # 통 바닥 높이 ± 이 안이면 바닥(mm)
SEARCH_PAD = 30.0         # 설정의 통 자리보다 이만큼 넓게 바닥을 찾는다(설정 오차·통 밀림)


def floor_roi_from_depth(depth, K, T_cam, sb, table_z, clear=BIN_WALL_CLEAR):
    """뎁스로 찾은 집는 통 바닥(가장 큰 바닥 높이 덩어리의 볼록 껍질 = 물건 자리 포함)에서 벽 쪽 clear만큼 깎은 영역.
    설정의 통 자리(sb)는 찾을 범위로만 쓴다."""
    gate = bin_floor_roi(depth.shape, K, T_cam, sb, table_z, clear=-SEARCH_PAD)
    P = fo.depth_to_base(depth, K, T_cam)
    z = P[..., 2]
    low = gate & np.isfinite(z) & (np.abs(np.nan_to_num(z, nan=1e9) - table_z) < 15.0)
    if np.count_nonzero(low) < 1000:
        raise ValueError("통 바닥 뎁스를 못 찾음(홈 자세·통 자리 확인)")
    floor_z = float(np.median(z[low]))
    near = (gate & (np.abs(np.nan_to_num(z, nan=1e9) - floor_z) < FLOOR_TOL)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    big = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    hull = cv2.convexHull(np.argwhere(big)[:, ::-1].astype(np.int32))
    roi = np.zeros(depth.shape, np.uint8)
    cv2.fillPoly(roi, [hull.reshape(-1, 2)], 1)
    dist = float(np.nanmedian(P[big] @ T_cam[:3, :3][:, 2] - T_cam[:3, 3] @ T_cam[:3, :3][:, 2]))  # 카메라 축 거리
    r = max(1, int(round(K[0, 0] * clear / dist)))
    roi = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return roi.astype(bool)


def site_view(site):
    """제품 현장 설정으로 홈 카메라 자세와 집는 통 바닥 영역 함수. → (T_cam, roi(shape, K))"""
    from trashsort import config
    from trashsort.core import vision
    from trashsort.drivers.hcr3a import HCR3A_MODEL
    cfg = config.load_site(site, check_files=False)
    q6 = (cfg.home_joint or HCR3A_MODEL.home_joint)[5]
    T_cam = vision.camera_T(cfg.home[0], cfg.home[1], q6, vision.load_mount(cfg.path(cfg.camera["hand_eye"])))
    ws = cfg.workspace
    return T_cam, lambda depth, K: floor_roi_from_depth(depth, K, T_cam, ws["source_bin"], float(ws["table"]["z"]))


def label_shot(img, depth, K, T_cam, cls_id, min_height, roi=None):
    """roi(화면 bool)가 있으면 그 밖의 뎁스를 지우고 찾는다: 작업대 면도 통 바닥에 맞춰지고 벽은 물건이 아님."""
    if roi is not None:
        depth = np.where(roi, depth, np.nan).astype(np.float32)
    scene = fo.find_objects(depth, K, T_cam, min_height=min_height)
    return scene, ds.lines_from_scene(scene, cls_id, hull=ds.CLASSES[cls_id] in HULL_CLASSES)


VIEW_GAIN = 1.4           # 창에 보이는 그림만 밝게(저장하는 사진·카메라 설정은 그대로)


def draw(img, lines, label, counts, message, gain=1.0):
    vis = cv2.convertScaleAbs(img, alpha=gain) if gain != 1.0 else img.copy()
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
    ap.add_argument("--label", choices=ds.CLASSES)
    ap.add_argument("--raw", action="store_true",
                    help="겹친·섞인 장면: 라벨 없이 data/mixed_raw/에 저장(poly_label.py로 손 라벨)")
    ap.add_argument("--root", default=DATA)
    ap.add_argument("--min-height", type=float, default=3.0,
                    help="작업대보다 이만큼 높은 화소를 물건으로(mm). 낮을수록 테두리가 바닥까지 붙음")
    ap.add_argument("--from", dest="src", help="image.png + depth.npy 폴더로 한 장만 라벨")
    ap.add_argument("--view-gain", type=float, default=VIEW_GAIN, help="창 그림 밝기 배수(저장 사진은 그대로)")
    ap.add_argument("--site", help="집는 통 안에서 찍기: 현장 폴더(예 sites/demo). 통 바닥 영역만 라벨, 카메라 자세도 현장 것")
    args = ap.parse_args()
    if not args.label and not args.raw:
        ap.error("--label 또는 --raw")
    if args.raw:
        args.label, args.root = "can", os.path.join(args.root, "mixed_raw")   # 색만 캔
    prefix = ds.MIXED if args.raw else args.label
    cls_id = ds.CLASSES.index(args.label)
    ds.write_data_yaml(args.root)
    T_cam, roi_of = site_view(args.site) if args.site else (camera_pose(), None)

    if args.src:
        img = cv2.imread(os.path.join(args.src, "image.png"))
        depth = np.load(os.path.join(args.src, "depth.npy"))
        K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])   # 이 카메라 2D 내부 파라미터
        scene, lines = label_shot(img, depth, K, T_cam, cls_id, args.min_height,
                                  roi_of(depth, K) if roi_of else None)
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
            cv2.imshow(WIN, cv2.resize(draw(img, lines, args.label, counts, message, args.view_gain), None,
                                       fx=SCALE, fy=SCALE))
            key = cv2.waitKey(50) & 0xFF
            if key == 27:
                break
            if key in (13, 10, 32):
                img, depth = cam.capture_rgbd()
                try:
                    _, lines = ([], []) if args.raw else label_shot(img, depth, cam.K, T_cam, cls_id, args.min_height,
                                                                     roi_of(depth, cam.K) if roi_of else None)
                except ValueError as exc:
                    lines, message = [], "failed (see console)"; print("실패:", exc)
                    continue
                if not lines and not args.raw and args.label != "plastic_bottle":   # 투명 병은 뎁스가 거의 없음 → bottle_label.py로 라벨
                    message = "no object found - not saved"; print("물건을 못 찾음, 저장 안 함")
                    continue
                last = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
                ds.write_sample(args.root, last, img, lines, depth=depth)
                counts[prefix] = counts.get(prefix, 0) + 1
                message = f"saved {last} ({len(lines)})"
                print(message)
            elif key == ord("d") and last:
                ds.delete_sample(args.root, last)
                counts[prefix] -= 1
                message = f"deleted {last}"
                print(message)
                last, lines = None, []
    finally:
        cam.close()
        cv2.destroyAllWindows()
    print("모은 장수:", counts)


if __name__ == "__main__":
    main()
