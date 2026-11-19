"""잡을 자리 보기: 사진 한 장 → 학습 모델(종류·마스크) → 잡을 자리 계산 → 손가락 사각형·순서를 그려 저장. 로봇 안 움직임.

실행:
  카메라 + 로봇 자세(읽기만):  .\\.venv\\Scripts\\python.exe spike/vision/grasp_view.py
  저장된 촬영(image.png + depth.npy 폴더, 홈에서 찍은 것):
      .\\.venv\\Scripts\\python.exe spike/vision/grasp_view.py --from spike/vision/output/coco_20261119_201653 --q6 27.43
  옵션: --model <best.pt>  --conf 0.5
결과: spike/vision/output/grasp_<시각>/view.png, grasps.json
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "spike", "point"), os.path.join(REPO, "spike", "calib"), REPO]
import grasp_plan as gp  # noqa: E402

MODEL = os.path.join(HERE, "runs", "full_v1", "weights", "best.pt")
K_TEXTURE = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])   # 이 카메라 2D 내부 파라미터
COLORS = {"can": (0, 200, 255), "paper_cup": (80, 255, 80), "plastic_bottle": (255, 160, 0)}


def project(p, K, T_cam):
    pc = T_cam[:3, :3].T @ (np.asarray(p, float) - T_cam[:3, 3])
    return float(K[0, 0] * pc[0] / pc[2] + K[0, 2]), float(K[1, 1] * pc[1] / pc[2] + K[1, 2])


def finger_polygons_px(g, K, T_cam, spec):
    """두 손가락 발자국(잡는 높이)을 화면 다각형 2개 (4, 2)로."""
    t = math.radians(g.yaw)
    c = np.array([math.cos(t), math.sin(t)])
    a = np.array([-c[1], c[0]])
    out = []
    for side in (1.0, -1.0):
        fc = g.center[:2] + c * side * (g.open_w / 2 + spec.finger_thick / 2)
        corners = [fc + c * du * spec.finger_thick / 2 + a * dv * spec.finger_width / 2
                   for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        out.append(np.array([project([x, y, g.center[2]], K, T_cam) for x, y in corners]))
    return out


def draw_grasps(img, dets, grasps, rejected, K, T_cam, spec):
    vis = img.copy()
    for d in dets:
        color = COLORS.get(d.cls, (200, 200, 200))
        over = vis.copy()
        over[d.mask] = color
        vis = cv2.addWeighted(over, 0.25, vis, 0.75, 0)
    for n, g in enumerate(grasps, 1):
        color = (0, 255, 0) if g.state == "clear" else (0, 165, 255)
        for p in finger_polygons_px(g, K, T_cam, spec):
            cv2.polylines(vis, [p.astype(np.int32)], True, color, 4)
        cu, cv_ = project(g.center, K, T_cam)
        cv2.circle(vis, (int(cu), int(cv_)), 7, color, -1)
        cv2.putText(vis, f"{n} {g.cls} {g.state}", (int(cu) + 12, int(cv_) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    for i, _ in rejected:
        v, u = np.nonzero(dets[i].mask)
        cv2.putText(vis, "x", (int(u.mean()) - 10, int(v.mean()) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    return vis


_MODELS = {}


def detect(img, model_path, conf):
    """찍을 때마다 부르므로 모델은 한 번만 불러 둔다(첫 추론은 GPU 준비로 약 20초)."""
    if model_path not in _MODELS:
        from ultralytics import YOLO
        _MODELS[model_path] = YOLO(model_path)
    model = _MODELS[model_path]
    r = model.predict(img, conf=conf, retina_masks=True, verbose=False, device=0)[0]
    dets = []
    if r.masks is None:
        return dets
    masks = r.masks.data.cpu().numpy() > 0.5
    for m, c, k in zip(masks, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        if m.shape != img.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0])) > 0
        dets.append(gp.Detection(r.names[int(k)], float(c), m))
    return dets


def camera_T(pose_pos, pose_ori, q6):
    import handeye_math as hm
    import pointing as pt
    X, sign = pt.load_hand_eye(os.path.join(REPO, "spike", "calib", "hand_eye_result.json"))
    return hm.wrist_T(hm.pose_to_T(pose_pos, pose_ori), q6, sign) @ X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src")
    ap.add_argument("--q6", type=float, help="--from일 때 찍을 때의 6축 각도(홈 11-19: 27.43)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--conf", type=float, default=0.5)
    args = ap.parse_args()
    import click_point as cp
    import find_objects as fo

    if args.src:
        if args.q6 is None:
            raise SystemExit("--from에는 --q6가 필요합니다(카메라 XY가 6축 각도에 따라 달라짐)")
        img = cv2.imread(os.path.join(args.src, "image.png"))
        depth = np.load(os.path.join(args.src, "depth.npy"))
        pos, ori = cp.load_home(cp.HOME_PATH)
        T_cam, K = camera_T(pos, ori, args.q6), K_TEXTURE
    else:
        import hand_eye_collect as hc
        cam = cp.RGBDCamera()
        session = hc.connect_robot("192.168.10.100", 0.20)
        try:
            s = session.status()
            img, depth = cam.capture_rgbd()
            T_cam, K = camera_T(s.position, s.orientation, s.joint[5]), cam.K
        finally:
            session.shutdown()
            session.close()
            cam.close()

    valid = np.isfinite(depth) & (depth > 0)
    P = fo.depth_to_base(depth, K, T_cam)
    table = fo.fit_table(P[valid][::7])
    dets = detect(img, args.model, args.conf)
    spec = gp.GripperSpec()
    t0 = time.perf_counter()
    grasps, rejected = gp.plan(dets, depth, K, T_cam, table, spec)
    print(f"검출 {len(dets)}개, 잡기 {len(grasps)}개, 못 잡음 {len(rejected)}개 ({time.perf_counter() - t0:.1f}초)")
    for n, g in enumerate(grasps, 1):
        print(f"  {n}. {g.cls:<14} {g.state:<5} 점수 {g.score:.2f}  잡을 점 {np.round(g.center, 1).tolist()}  "
              f"닫는 방향 {g.yaw:.0f}°  벌림 {g.open_w:.0f}mm  (각도 {g.ang_off:+.0f}°, 위치 {g.axis_off:+.0f}mm)")
    for i, why in rejected:
        print(f"  x {dets[i].cls} {dets[i].conf:.2f}: {why}")

    out = os.path.join(HERE, "output", "grasp_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "view.png"), draw_grasps(img, dets, grasps, rejected, K, T_cam, spec))
    with open(os.path.join(out, "grasps.json"), "w", encoding="utf-8") as f:
        json.dump({"grasps": [{"cls": g.cls, "state": g.state, "score": g.score, "center": g.center.tolist(),
                               "yaw": g.yaw, "open_w": g.open_w} for g in grasps],
                   "rejected": [{"cls": dets[i].cls, "reason": r} for i, r in rejected]}, f, ensure_ascii=False, indent=1)
    print("저장:", out)


if __name__ == "__main__":
    main()
