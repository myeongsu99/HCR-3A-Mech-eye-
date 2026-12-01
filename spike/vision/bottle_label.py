"""투명 페트병 라벨: 사진에서 뚜껑 끝·바닥 끝을 찍으면 병 치수로 위에서 본 테두리를 만들어 YOLO 라벨로 저장.
투명해서 뎁스가 거의 안 나와 collect.py 자동 라벨이 조각난다(11-24). 로봇·카메라 연결 없음(저장된 사진·뎁스만).

실행: .\\.venv\\Scripts\\python.exe spike/vision/bottle_label.py [--all]
  기본은 아직 손으로 안 한 plastic_bottle_* 장만. --all 이면 전부 다시.
키(창): 왼쪽 클릭 1번 = 뚜껑 끝, 2번 = 바닥 끝 → 테두리 미리보기
        a = 이 병 넣고 다음 병 찍기(한 장에 여러 병) · Enter = (지금 병까지) 저장하고 다음 장 · r = 다시 찍기 · s = 건너뛰기(기존 라벨 그대로) · x = 이 장 지우기 · Esc = 끝
자동 라벨 원본은 data/rejected/labels_bottle_auto/에 백업. 손으로 한 장 목록은 data/bottle_manual.txt.
"""
import argparse
import glob
import os
import shutil
import sys
from dataclasses import dataclass

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "spike", "point"), os.path.join(REPO, "spike", "calib"), REPO]
import dataset as ds  # noqa: E402

K_TEXTURE = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
WIN = "bottle-label"
SCALE = 0.75
VIEW_GAIN = 1.4


@dataclass
class BottleDims:
    """500mL 생수병 가정(11-24 사진으로 대략 길이 215, 지름 65). 실측 받으면 교체."""
    length: float = 215.0        # 뚜껑 포함 전체
    body_d: float = 65.0
    cap_d: float = 30.0
    cap_h: float = 20.0
    neck_d: float = 28.0
    neck_len: float = 12.0       # 뚜껑 아래 목(고리 포함)
    shoulder_len: float = 45.0   # 목 → 몸통 지름까지 넓어지는 길이
    base_round: float = 6.0      # 바닥 모서리 둥근 정도


def profile(d: BottleDims, length: float):
    """뚜껑 끝에서의 거리 → 반폭. 클릭 길이가 다르면 몸통만 늘리거나 줄인다."""
    t1 = d.cap_h
    t2 = t1 + d.neck_len
    t3 = t2 + d.shoulder_len
    end = max(length, t3 + d.base_round + 10.0)
    return [(0.0, d.cap_d / 2), (t1, d.cap_d / 2), (t1, d.neck_d / 2), (t2, d.neck_d / 2),
            (t3, d.body_d / 2), (end - d.base_round, d.body_d / 2), (end, d.body_d / 2 - d.base_round)]


def ray_to_z(uv, K, T_cam, z):
    r = T_cam[:3, :3] @ np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.0])
    o = T_cam[:3, 3]
    return o + (z - o[2]) / r[2] * r


def project(p, K, T_cam):
    pc = T_cam[:3, :3].T @ (np.asarray(p, float) - T_cam[:3, 3])
    return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])


def outline_px(cap_uv, bot_uv, K, T_cam, table_z: float, d: BottleDims) -> np.ndarray:
    """누운 병(축 높이 = 작업대 + 몸통 반지름)의 위에서 본 테두리를 화면 다각형 (N, 2)로.
    옆 테두리는 축 높이에서 가장 넓으므로 그 높이의 좌우 점을 투영한다."""
    z = table_z + d.body_d / 2
    a, b = ray_to_z(cap_uv, K, T_cam, z), ray_to_z(bot_uv, K, T_cam, z)
    axis = b - a
    length = float(np.linalg.norm(axis[:2]))
    u = np.array([axis[0], axis[1], 0.0]) / length
    n = np.array([-u[1], u[0], 0.0])
    prof = profile(d, length)
    left = [a + u * t + n * h for t, h in prof]
    right = [a + u * t - n * h for t, h in reversed(prof)]
    return np.array([project(p, K, T_cam) for p in left + right])


def label_line(poly_px: np.ndarray, w: int, h: int) -> str:
    return ds.yolo_seg_line(ds.CLASSES.index("plastic_bottle"), poly_px, w, h)


def camera_T():
    import click_point as cp
    import handeye_math as hm
    import pick_place as pp
    import pointing as pt
    X, sign = pt.load_hand_eye(os.path.join(REPO, "spike", "calib", "hand_eye_result.json"))
    return hm.wrist_T(hm.pose_to_T(*cp.load_home(cp.HOME_PATH)), pp.HOME_Q6, sign) @ X


def table_z(depth, K, T_cam) -> float:
    import find_objects as fo
    P = fo.depth_to_base(depth, K, T_cam)
    ok = np.isfinite(P[..., 2])
    n, off = fo.fit_table(P[ok][::7])
    return float(-off / n[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "data"))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    done_path = os.path.join(args.root, "bottle_manual.txt")
    done = set(open(done_path, encoding="utf-8").read().split()) if os.path.exists(done_path) else set()
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.root, "images", "plastic_bottle_*.png")))
    todo = [n for n in names if args.all or n not in done]
    print(f"병 사진 {len(names)}장, 할 것 {len(todo)}장")
    bak = os.path.join(args.root, "rejected", "labels_bottle_auto")
    os.makedirs(bak, exist_ok=True)
    T_cam, d = camera_T(), BottleDims()
    clicks = []
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, lambda ev, x, y, *_: clicks.append((x / SCALE, y / SCALE))
                         if ev == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2 else None)
    k = 0
    while k < len(todo):
        name = todo[k]
        img = cv2.imread(os.path.join(args.root, "images", name + ".png"))
        tz = table_z(ds.load_depth(args.root, name), K_TEXTURE, T_cam)
        clicks.clear()
        polys = []
        while True:
            vis = cv2.convertScaleAbs(img, alpha=VIEW_GAIN)        # 창에서만 밝게(저장 사진은 그대로)
            poly = outline_px(clicks[0], clicks[1], K_TEXTURE, T_cam, tz, d) if len(clicks) == 2 else None
            for q in polys + ([poly] if poly is not None else []):
                over = vis.copy()
                cv2.fillPoly(over, [q.astype(np.int32)], (255, 160, 0))
                vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
                cv2.polylines(vis, [q.astype(np.int32)], True, (255, 160, 0), 2)
            for i, c in enumerate(clicks):
                cv2.circle(vis, (int(c[0]), int(c[1])), 8, (0, 0, 255) if i == 0 else (0, 255, 0), -1)
            msg = ["click CAP end", "click BOTTOM end", "a=add+next bottle  Enter=save  r=redo"][len(clicks)]
            msg = f"[{len(polys)} added] " + msg if polys else msg
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 50), (0, 0, 0), -1)
            cv2.putText(vis, f"{k + 1}/{len(todo)} {name}  {msg}  s=skip x=delete Esc=quit", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(WIN, cv2.resize(vis, None, fx=SCALE, fy=SCALE))
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return
            if key == ord("r"):
                clicks.clear()
            elif key == ord("a") and poly is not None:
                polys.append(poly)
                clicks.clear()
            elif key == ord("s"):
                k += 1
                break
            elif key == ord("x"):
                ds.delete_sample(args.root, name)
                print(f"{name}: 지움")
                k += 1
                break
            elif key in (13, 10) and (poly is not None or polys):
                lp = os.path.join(args.root, "labels", name + ".txt")
                if os.path.exists(lp) and name not in done:
                    shutil.copy(lp, bak)
                with open(lp, "w", encoding="utf-8") as f:
                    for q in polys + ([poly] if poly is not None else []):
                        f.write(label_line(q, img.shape[1], img.shape[0]) + "\n")
                done.add(name)
                with open(done_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(sorted(done)) + "\n")
                print(f"{name}: 저장")
                k += 1
                break
    print("끝")


if __name__ == "__main__":
    main()
