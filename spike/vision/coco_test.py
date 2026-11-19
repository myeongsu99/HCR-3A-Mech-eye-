"""COCO로 학습된 YOLO 분할 모델이 병·캔·종이컵을 처음부터 얼마나 잡는지 본다(학습 없음, 로봇 안 움직임).

COCO 80종에는 bottle, cup은 있고 캔은 없다. 캔이 bottle/cup으로 잡히는지, 아예 안 잡히는지도 같이 본다.

실행:
  카메라로 한 장:   .\\.venv\\Scripts\\python.exe spike/vision/coco_test.py
  저장된 사진으로:  .\\.venv\\Scripts\\python.exe spike/vision/coco_test.py --image <사진.png>
  옵션: --model yolo11m-seg.pt (n/s/m/l/x)  --conf 0.25  --all (관심 없는 종류도 표시)  --show (창 띄우기)

결과: spike/vision/output/coco_<시각>/ 에 image.png(원본), result.png(마스크 표시), detections.json,
      카메라로 찍었으면 depth.npy도 저장(나중에 뎁스로 자동 라벨 만들 때 씀).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
WEIGHTS = os.path.join(HERE, "weights")
INTEREST = {"bottle", "cup", "wine glass", "vase", "bowl",       # 병·캔·컵이 잡힐 만한 COCO 종류
            "plastic_bottle", "can", "paper_cup"}                # 우리가 학습시킨 종류(--model runs/.../best.pt)
COLORS = {"bottle": (255, 160, 0), "cup": (0, 200, 255), "wine glass": (255, 0, 200),
          "plastic_bottle": (255, 160, 0), "can": (0, 200, 255), "paper_cup": (80, 255, 80)}


def capture():
    sys.path[:0] = [os.path.join(REPO, "spike", "point"), os.path.join(REPO, "spike", "calib"), REPO]
    import click_point as cp
    cam = cp.RGBDCamera()
    try:
        return cam.capture_rgbd()
    finally:
        cam.close()


def summarize(result, show_all):
    """ultralytics 결과 → [{class, conf, box, area}] (큰 순)."""
    names = result.names
    out = []
    if result.boxes is None or len(result.boxes) == 0:
        return out
    masks = result.masks.data.cpu().numpy() if result.masks is not None else None
    for i, (cls, conf, box) in enumerate(zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                             result.boxes.xyxy.tolist())):
        name = names[int(cls)]
        if not show_all and name not in INTEREST:
            continue
        area = int(masks[i].sum()) if masks is not None else None
        out.append({"index": i, "class": name, "conf": round(conf, 3),
                    "box": [round(v) for v in box], "mask_pixels": area})
    return sorted(out, key=lambda d: -(d["mask_pixels"] or 0))


def draw(img, result, dets):
    vis = img.copy()
    masks = result.masks.data.cpu().numpy() if result.masks is not None else None
    for d in dets:
        color = COLORS.get(d["class"], (0, 255, 0))
        if masks is not None:
            m = masks[d["index"]].astype(bool)
            if m.shape != vis.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), (vis.shape[1], vis.shape[0])) > 0
            vis[m] = (0.5 * vis[m] + 0.5 * np.array(color)).astype(np.uint8)
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
        cv2.putText(vis, f"{d['class']} {d['conf']:.2f}", (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--model", default="yolo11m-seg.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    try:
        import torch
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("torch/ultralytics가 없습니다. 설치(RTX 5050은 CUDA 12.8 빌드 필요):\n"
                         "  .\\.venv\\Scripts\\python.exe -m pip install torch torchvision "
                         "--index-url https://download.pytorch.org/whl/cu128\n"
                         "  .\\.venv\\Scripts\\python.exe -m pip install ultralytics")
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"장치: {torch.cuda.get_device_name(0) if device == 0 else 'CPU(느림)'}")

    depth = None
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"사진을 못 읽었습니다: {args.image}")
    else:
        img, depth = capture()

    os.makedirs(WEIGHTS, exist_ok=True)
    path = args.model if os.path.exists(args.model) else os.path.join(WEIGHTS, args.model)
    model = YOLO(path)                                         # 기본 모델 이름이면 처음 한 번 내려받음
    model.predict(img, device=device, verbose=False)          # 첫 추론은 GPU 준비로 약 20초 걸림(11-19 실측)
    t = time.perf_counter()
    result = model.predict(img, conf=args.conf, device=device, retina_masks=True, verbose=False)[0]
    ms = (time.perf_counter() - t) * 1000

    dets = summarize(result, args.all)
    every = summarize(result, True)
    print(f"추론 {ms:.0f}ms, 전체 {len(every)}개 중 표시 {len(dets)}개 (conf ≥ {args.conf})")
    for d in dets:
        print(f"  {d['class']:<11} {d['conf']:.2f}  box {d['box']}  마스크 {d['mask_pixels']}px")
    others = sorted({d["class"] for d in every} - {d["class"] for d in dets})
    if others:
        print("  그 밖에 잡힌 종류(--all로 표시):", ", ".join(others))

    out = os.path.join(HERE, "output", "coco_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "image.png"), img)
    vis = draw(img, result, dets)
    cv2.imwrite(os.path.join(out, "result.png"), vis)
    if depth is not None:
        np.save(os.path.join(out, "depth.npy"), depth)
    with open(os.path.join(out, "detections.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "conf": args.conf, "source": args.image or "camera",
                   "inference_ms": round(ms), "detections": every}, f, ensure_ascii=False, indent=1)
    print("저장:", out)
    if args.show:
        cv2.imshow("coco-test", cv2.resize(vis, None, fx=0.6, fy=0.6))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
