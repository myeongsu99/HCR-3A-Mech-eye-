"""후보 생성기 A(계산) vs B(GR-ConvNet, Cornell) 비교: 같은 사진·같은 걸림 확인에서 물건마다 닫는 방향과 상태.

실행: .\\.venv\\Scripts\\python.exe spike/vision/compare_ab.py --from <image.png+depth.npy 폴더> --q6 27.43
결과: spike/vision/output/compare_<시각>/view.png (A 초록·주황, B 분홍), 표는 화면에
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grasp_plan as gp  # noqa: E402
import grasp_view as gv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--q6", type=float, required=True)
    ap.add_argument("--model", default=gv.MODEL)
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()
    import click_point as cp
    import find_objects as fo
    import grconv

    img = cv2.imread(os.path.join(args.src, "image.png"))
    depth = np.load(os.path.join(args.src, "depth.npy"))
    pos, ori = cp.load_home(cp.HOME_PATH)
    K, T_cam = gv.K_TEXTURE, gv.camera_T(pos, ori, args.q6)
    valid = np.isfinite(depth) & (depth > 0)
    table = fo.fit_table(fo.depth_to_base(depth, K, T_cam)[valid][::7])
    dets = gv.detect(img, args.model, 0.5)
    spec = gp.GripperSpec()

    ga, ra = gp.plan(dets, depth, K, T_cam, table, spec)
    model = grconv.GRConv(args.weights or grconv.WEIGHTS)
    gb, rb = gp.plan(dets, depth, K, T_cam, table, spec, candidates=model.generator(img, dets, K, T_cam))
    by_a, by_b = {g.det: g for g in ga}, {g.det: g for g in gb}
    why_a, why_b = dict(ra), dict(rb)
    print(f"{'물건':<16}{'A 방향':>8}{'A 상태':>10}{'B 방향':>8}{'B 상태':>10}{'차이':>7}")
    for i, d in enumerate(dets):
        a, b = by_a.get(i), by_b.get(i)
        sa = f"{a.yaw:6.0f}°{a.state:>10}" if a else f"{'-':>7}{why_a.get(i, '')[:8]:>10}"
        sb = f"{b.yaw:6.0f}°{b.state:>10}" if b else f"{'-':>7}{why_b.get(i, '')[:8]:>10}"
        diff = f"{abs((a.yaw - b.yaw + 90) % 180 - 90):6.0f}°" if a and b else ""
        print(f"{d.cls + f' {d.conf:.2f}':<16}{sa}{sb}{diff}")

    vis = gv.draw_grasps(img, dets, ga, [], K, T_cam, spec)
    for g in gb:
        for p in gv.finger_polygons_px(g, K, T_cam, spec):
            cv2.polylines(vis, [p.astype(np.int32)], True, (255, 0, 255), 3)
    out = os.path.join(HERE, "output", "compare_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "view.png"), vis)
    print("저장:", out)


if __name__ == "__main__":
    main()
