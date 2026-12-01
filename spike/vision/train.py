"""모은 사진(spike/vision/data)으로 YOLO 분할 모델 추가 학습. 카메라·로봇 안 씀.

1. 종류마다 찍은 순서로 5장에 1장을 검증으로 나눔(dataset.split_names: 사진을 더 찍어도 기존 배정 유지)
2. COCO로 학습된 yolo11m-seg에서 시작
3. 위에서 내려다보는 장면이라 회전 180°·상하/좌우 뒤집기, 작은 데이터라 copy-paste 증강

실행: .\\.venv\\Scripts\\python.exe spike/vision/train.py [--epochs 100] [--imgsz 640] [--batch 8] [--name first]
결과: spike/vision/runs/<이름>/weights/best.pt, 학습 곡선 results.png, 검증 그림 val_batch*_pred.jpg
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset as ds  # noqa: E402

DATA = os.path.join(HERE, "data")
RUNS = os.path.join(HERE, "runs")


def write_split(root: str):
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, "labels", "*.txt")))
    train, val = ds.split_names(names)
    os.makedirs(os.path.join(root, "splits"), exist_ok=True)
    for part, items in (("train", train), ("val", val)):
        with open(os.path.join(root, "splits", part + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(os.path.abspath(os.path.join(root, "images", n + ".png")) for n in items) + "\n")
    yaml = os.path.join(root, "train.yaml")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(root)}\ntrain: splits/train.txt\nval: splits/val.txt\nnames:\n")
        for i, n in enumerate(ds.CLASSES):
            f.write(f"  {i}: {n}\n")
    for c in ds.CLASSES + (ds.MIXED,):
        nt = sum(n.startswith(c + "_") for n in train)
        nv = sum(n.startswith(c + "_") for n in val)
        print(f"  {c:<15} 학습 {nt:3d}장, 검증 {nv:3d}장")
    return yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "weights", "yolo11m-seg.pt"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="first")
    ap.add_argument("--set", nargs="*", default=[], metavar="키=값",
                    help="ultralytics 학습 설정 덮어쓰기, 예: --set amp=False lr0=0.001")
    args = ap.parse_args()
    extra = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        extra[k] = {"True": True, "False": False}.get(v, v)
        try:
            extra[k] = float(v) if "." in v or "e" in v else int(v)
        except ValueError:
            pass

    from ultralytics import YOLO
    yaml = write_split(DATA)
    model = YOLO(args.model)
    model.train(data=yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0, workers=2,
                project=RUNS, name=args.name, exist_ok=False, patience=30, seed=0,
                degrees=180.0, flipud=0.5, fliplr=0.5, copy_paste=0.5, plots=True, **extra)

    best = os.path.join(model.trainer.save_dir, "weights", "best.pt")
    metrics = YOLO(best).val(data=yaml, imgsz=args.imgsz, device=0, split="val", plots=False, verbose=False)
    print("\n검증 결과 (마스크):")
    print(f"  전체  mAP50 {metrics.seg.map50:.3f}  mAP50-95 {metrics.seg.map:.3f}")
    for i, c in enumerate(metrics.seg.ap_class_index):
        print(f"  {ds.CLASSES[int(c)]:<15} mAP50-95 {metrics.seg.maps[int(c)]:.3f}")
    print("가중치:", best)


if __name__ == "__main__":
    main()
