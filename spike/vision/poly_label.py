"""겹친·섞인 장면 손 라벨: 물건마다 SAM 2 클릭(또는 꼭짓점 클릭)으로 보이는 부분 테두리 → YOLO 분할 라벨. 로봇·카메라 안 씀.

찍기: collect.py --raw (라벨 없이 data/mixed_raw/에 저장). 운전 홈 사진 폴더도 --add <폴더>로 넣을 수 있음.
실행: .\\.venv\\Scripts\\python.exe spike/vision/poly_label.py [--add <image.png·depth.npy 폴더> ...] [--manual]
키(창): 1 페트병 · 2 캔 · 3 종이컵 (지금 둘릴 종류)
  SAM 모드(기본): 왼쪽 클릭 = 물건 위 점(+) · 오른쪽 클릭 = 빼고 싶은 곳 점(−) → 테두리 자동
                  모자라면 + 점을 더, 넘치면 − 점을 찍는다. u = 마지막 점 취소
  손 모드(m으로 바꿈): 왼쪽 클릭 = 꼭짓점 추가 · 오른쪽 클릭 = 마지막 꼭짓점 취소
  Space = 이 물건 넣기(이미 있는 물건 아래로) · f = 이 물건을 맨 위로 넣기(기존 물건에서 그 자리를 뺌)
  d 다음 물건 클릭 = 그 물건 지우기 · z = 마지막 물건 지우기 · m = SAM/손 모드 바꾸기
  Enter = 이 장 저장하고 다음 · s = 건너뛰기 · x = 이 장 버리기 · Esc = 끝
미리 라벨(auto_label.py)이 있으면 그것을 띄운다: 틀린 것은 d로 지우고, 빠진 것은 클릭해서 Space(아래)/f(위)로 넣는다.
요령: 위에 있는 물건부터 넣는다. 나중에 넣는 물건에서 먼저 넣은 물건이 덮은 곳은 자동으로 빠진다(보이는 부분만).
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
SAM_WEIGHTS = os.path.join(HERE, "weights", "sam2.1_b.pt")
WIN = "poly-label"
SCALE = 0.75
VIEW_GAIN = 1.4
COLORS = {"plastic_bottle": (255, 160, 0), "can": (0, 200, 255), "paper_cup": (80, 255, 80)}


def label_lines(objects, w, h):
    """[(종류, [(x, y) 화소 ...])] → YOLO 라벨 줄들. 꼭짓점 3개 미만은 버림."""
    return [ds.yolo_seg_line(ds.CLASSES.index(c), np.asarray(p, float), w, h) for c, p in objects if len(p) >= 3]


def visible_part(mask, earlier):
    """먼저 넣은(위에 있는) 물건 마스크들이 덮은 곳을 뺀다."""
    out = mask.copy()
    for m in earlier:
        out &= ~m
    return out


MIN_PIECE = 500          # 이보다 작은 조각(화소)은 테두리 잡티로 버림. 큰 조각들은 한 물건으로 이음


def mask_polygon(mask):
    """마스크 → 테두리 (N, 2) 화소, 없으면 None. 위 물건에 갈려 여러 조각이면 폭 0의 다리로 이어 한 테두리로
    (YOLO 라벨은 물건 하나에 한 줄 — Ultralytics의 COCO 변환과 같은 방식)."""
    polys = ds.mask_to_polygons(mask, MIN_PIECE) or ds.mask_to_polygons(mask)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    from ultralytics.data.converter import merge_multi_segment
    return np.concatenate(merge_multi_segment([p.astype(np.float32) for p in polys]), 0)


def put_in_front(objects, mask, cls, shape):
    """빠뜨린 물건을 맨 위로 넣는다: 기존 물건들에서 그 자리를 빼고(다 가려진 것은 없앰) 새 물건은 통째로."""
    out = []
    for c, _, m in objects:
        p = mask_polygon(m & ~mask)
        if p is not None:
            out.append((c, p, poly_mask(p, shape)))
    p = mask_polygon(mask)
    if p is not None:
        out.append((cls, p, poly_mask(p, shape)))
    return out


def object_at(objects, x, y):
    """화소 (x, y)를 덮은 물건 번호, 없으면 None."""
    hits = [i for i, (_, _, m) in enumerate(objects) if m[int(round(y)), int(round(x))]]
    return hits[-1] if hits else None


def order_top_first(masks, depth, min_valid=0.2):
    """물건 순서(위 → 아래): 마스크 안 뎁스(카메라 거리) 중앙값이 작을수록 위.
    뎁스가 min_valid보다 적게 나온 물건(투명 병: 뎁스가 병을 뚫고 아래를 봄)은 맨 위로 친다."""
    keys = []
    for m in masks:
        d = depth[m]
        ok = np.isfinite(d) & (d > 0)
        keys.append(-np.inf if d.size == 0 or ok.mean() < min_valid else float(np.median(d[ok])))
    return sorted(range(len(masks)), key=lambda i: keys[i])


def load_objects(lines, shape):
    """YOLO 라벨 줄들 → [(종류, 테두리, 마스크)] (미리 라벨을 고칠 때)."""
    h, w = shape
    out = []
    for line in lines:
        v = line.split()
        if len(v) < 7:
            continue
        p = np.array(v[1:], float).reshape(-1, 2) * [w, h]
        out.append((ds.CLASSES[int(v[0])], p, poly_mask(p, shape)))
    return out


def poly_mask(poly, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m.astype(bool)


class Sam:
    """SAM 2 점 프롬프트. 사진마다 set_image 한 번(약 0.1초, 첫 장만 준비 30초), 클릭마다 약 0.05초."""

    def __init__(self, weights=SAM_WEIGHTS, device=None):
        from ultralytics.models.sam import SAM2Predictor
        o = dict(conf=0.0, task="segment", mode="predict", imgsz=1024, model=weights, save=False, verbose=False)
        if device is not None:
            o["device"] = device
        self.p = SAM2Predictor(overrides=o)

    def set_image(self, img):
        self.p.set_image(img)

    def mask(self, pts, labels):
        """→ bool 마스크, SAM이 아무것도 못 내면 None(점을 더 찍게)."""
        r = self.p(points=[[list(map(float, q)) for q in pts]], labels=[list(labels)])
        if r[0].masks is None or len(r[0].masks.data) == 0:
            return None
        return r[0].masks.data[0].cpu().numpy().astype(bool)

    def box_mask(self, box):
        """상자(x1 y1 x2 y2 화소) 하나 → bool 마스크 또는 None."""
        r = self.p(bboxes=[list(map(float, box))])
        if r[0].masks is None or len(r[0].masks.data) == 0:
            return None
        return r[0].masks.data[0].cpu().numpy().astype(bool)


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
    ap.add_argument("--manual", action="store_true", help="SAM 없이 꼭짓점 클릭만")
    args = ap.parse_args()
    if args.add:
        print("넣음:", ", ".join(add_folders(args.add)))
    todo = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(RAW, "images", "*.png")))
    print(f"라벨할 장 {len(todo)}장")
    sam = None if args.manual else Sam()
    st = {"pts": [], "lab": [], "cls": "can", "sam": sam is not None, "dirty": False, "delete": False, "kill": None}

    def on_mouse(ev, x, y, *_):
        p = (x / SCALE, y / SCALE)
        if ev == cv2.EVENT_LBUTTONDOWN and st["delete"]:
            st["kill"] = p
        elif ev == cv2.EVENT_LBUTTONDOWN:
            st["pts"].append(p)
            st["lab"].append(1)
            st["dirty"] = True
        elif ev == cv2.EVENT_RBUTTONDOWN:
            if st["sam"]:
                st["pts"].append(p)
                st["lab"].append(0)
                st["dirty"] = True
            elif st["pts"]:
                st["pts"].pop()
                st["lab"].pop()

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    k = 0
    while k < len(todo):
        name = todo[k]
        img = cv2.imread(os.path.join(RAW, "images", name + ".png"))
        shape = img.shape[:2]
        if sam is not None:
            print(f"{name}: 준비 중…")
            sam.set_image(img)
        lp = os.path.join(RAW, "labels", name + ".txt")
        objects = load_objects(open(lp, encoding="utf-8").read().splitlines(), shape) if os.path.exists(lp) else []
        # (종류, 테두리, 마스크). 미리 라벨(auto_label.py)이 있으면 그대로 띄워 고친다
        st.update(pts=[], lab=[], dirty=False)
        cur = None              # 지금 물건의 보이는 마스크(SAM)
        while True:
            if st["sam"] and st["dirty"]:
                st["dirty"] = False
                m = sam.mask(st["pts"], st["lab"]) if 1 in st["lab"] else None
                st["raw"] = m
                cur = None if m is None else visible_part(m, [om for _, _, om in objects])
                if m is None and 1 in st["lab"]:
                    print("  테두리 없음 — 물건 위에 점을 더 찍거나 u로 마지막 점 취소")
            if st["kill"] is not None:
                i = object_at(objects, *st["kill"])
                if i is not None:
                    print(f"  지움: {objects[i][0]}")
                    del objects[i]
                st.update(kill=None, delete=False)
            vis = cv2.convertScaleAbs(img, alpha=VIEW_GAIN)
            for c, p, _ in objects:
                q = np.round(p).astype(np.int32)
                over = vis.copy()
                cv2.fillPoly(over, [q], COLORS[c])
                vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
                cv2.polylines(vis, [q], True, COLORS[c], 2)
            color = COLORS[st["cls"]]
            if st["sam"]:
                if cur is not None:
                    over = vis.copy()
                    over[cur] = color
                    vis = cv2.addWeighted(over, 0.5, vis, 0.5, 0)
                for (x, y), lb in zip(st["pts"], st["lab"]):
                    cv2.circle(vis, (int(x), int(y)), 7, (0, 255, 0) if lb else (0, 0, 255), -1)
            elif st["pts"]:
                q = np.round(st["pts"]).astype(np.int32)
                cv2.polylines(vis, [q], False, color, 2)
                for x, y in q:
                    cv2.circle(vis, (int(x), int(y)), 5, color, -1)
            mode = "DELETE: click object" if st["delete"] else "SAM" if st["sam"] else "hand"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 50), (0, 0, 0), -1)
            cv2.putText(vis, f"{k + 1}/{len(todo)} {mode} [{st['cls']}] {len(objects)} done  1/2/3=class  "
                        f"Space=add(under) f=add(on top) d=delete u z m Enter s x",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
            cv2.imshow(WIN, cv2.resize(vis, None, fx=SCALE, fy=SCALE))
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                print("끝")
                return
            if key in (ord("1"), ord("2"), ord("3")):
                st["cls"] = ds.CLASSES[key - ord("1")]
            elif key == ord("u") and st["pts"]:
                st["pts"].pop()
                st["lab"].pop()
                st["dirty"] = True
                cur = None
            elif key == ord("m") and sam is not None:
                st.update(sam=not st["sam"], pts=[], lab=[], dirty=False)
                cur = None
            elif key == 32:
                if st["sam"] and cur is not None:
                    p = mask_polygon(cur)
                    if p is not None:
                        objects.append((st["cls"], p, poly_mask(p, shape)))
                elif not st["sam"] and len(st["pts"]) >= 3:
                    m = visible_part(poly_mask(st["pts"], shape), [m for _, _, m in objects])
                    p = mask_polygon(m)
                    if p is not None:
                        objects.append((st["cls"], p, poly_mask(p, shape)))
                st.update(pts=[], lab=[], dirty=False)
                cur = None
            elif key == ord("f") and st["sam"] and st.get("raw") is not None:
                objects = put_in_front(objects, st["raw"], st["cls"], shape)
                st.update(pts=[], lab=[], dirty=False, raw=None)
                cur = None
            elif key == ord("d"):
                st["delete"] = not st["delete"]
            elif key == ord("z") and objects:
                objects.pop()
                st["dirty"] = bool(st["pts"])
            elif key == ord("s"):
                k += 1
                break
            elif key == ord("x"):
                ds.delete_sample(RAW, name)
                print(f"{name}: 버림")
                k += 1
                break
            elif key in (13, 10) and objects:
                move_to_data(name, img, label_lines([(c, p) for c, p, _ in objects], shape[1], shape[0]))
                print(f"{name}: 저장 ({len(objects)}개)")
                k += 1
                break
    print("끝")


if __name__ == "__main__":
    main()
