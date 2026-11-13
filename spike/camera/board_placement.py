"""Capture the work surface and draw where a calibration board should sit, at true scale.

Fits a plane to the depth map, places a board-sized rectangle on that plane where the optical
axis hits it, projects it back into the 2D image, and marks the zone the board must stay inside.
Read-only: it does not change any camera parameter.

Usage: python spike/camera/board_placement.py [--board-w 185] [--board-h 145] [--out PATH]
"""
import argparse
import os

import cv2
import numpy as np

from camera_group import use_group
from mecheye.area_scan_3d_camera import (Camera, CameraIntrinsics, ColorTypeOf2DCamera_Color,
                                         Frame2DAnd3D)

MARGIN = 0.10  # keep the board this fraction away from every image edge


def ok(err, what):
    if not err.is_ok():
        raise SystemExit(f"{what} failed: {err.error_description}")


def fit_plane(points, iters=300, tol=3.0, seed=0):
    """RANSAC plane fit. Returns unit normal n and d with n.p + d = 0 (n points toward camera)."""
    rng = np.random.default_rng(seed)
    best, best_count = None, 0
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        count = np.sum(np.abs(points @ n - n @ a) < tol)
        if count > best_count:
            best, best_count = (n, a), count
    n, a = best
    inliers = points[np.abs(points @ n - n @ a) < tol]
    centroid = inliers.mean(axis=0)
    n = np.linalg.svd(inliers - centroid)[2][2]  # refine on inliers
    if n[2] > 0:
        n = -n
    return n, -n @ centroid, len(inliers) / len(points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board-w", type=float, default=185.0, help="board width in mm (CGB-020: 185)")
    ap.add_argument("--board-h", type=float, default=145.0, help="board height in mm (CGB-020: 145)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "output", "board_placement.png"))
    args = ap.parse_args()

    cam = Camera()
    infos = Camera.discover_cameras()
    if not infos:
        raise SystemExit("no camera found")
    ok(cam.connect(infos[0]), "connect")
    use_group(cam)
    intr = CameraIntrinsics()
    ok(cam.get_camera_intrinsics(intr), "intrinsics")
    k = intr.depth.camera_matrix
    fx, fy, cx, cy = k.fx, k.fy, k.cx, k.cy
    frame = Frame2DAnd3D()
    ok(cam.capture_2d_and_3d(frame), "capture")
    f2 = frame.frame_2d()
    img = (f2.get_color_image() if f2.color_type() == ColorTypeOf2DCamera_Color
           else f2.get_gray_scale_image()).data().copy()
    depth = frame.frame_3d().get_depth_map().data().copy()
    cam.disconnect()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = depth.shape

    # depth map -> 3D points (camera frame, mm)
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    sample = pts[np.random.default_rng(1).choice(len(pts), min(20000, len(pts)), replace=False)]
    n, d, inlier_ratio = fit_plane(sample)

    # where the optical axis meets the plane, and in-plane axes aligned with the image
    ray = np.array([0.0, 0.0, 1.0])
    center = ray * (-d / (n @ ray))
    ax_u = np.array([1.0, 0, 0]) - n * n[0]
    ax_u /= np.linalg.norm(ax_u)
    ax_v = np.cross(n, ax_u)
    if ax_v[1] < 0:
        ax_v = -ax_v

    def project(p):
        return int(round(fx * p[0] / p[2] + cx)), int(round(fy * p[1] / p[2] + cy))

    hw, hh = args.board_w / 2, args.board_h / 2
    corners = [center + sx * hw * ax_u + sy * hh * ax_v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    poly = np.array([project(p) for p in corners], np.int32)
    tilt = np.degrees(np.arccos(abs(n[2])))
    dist = float(np.linalg.norm(center))
    fov_w = w * center[2] / fx
    fov_h = h * center[2] / fy

    # draw
    out = img.copy()
    overlay = out.copy()
    cv2.fillPoly(overlay, [poly], (0, 200, 0))
    out = cv2.addWeighted(overlay, 0.30, out, 0.70, 0)
    cv2.polylines(out, [poly], True, (0, 255, 0), 3)
    mx, my = int(w * MARGIN), int(h * MARGIN)
    for x0, y0, x1, y1 in ((mx, my, w - mx, my), (w - mx, my, w - mx, h - my),
                           (w - mx, h - my, mx, h - my), (mx, h - my, mx, my)):
        length = int(np.hypot(x1 - x0, y1 - y0))
        for s in range(0, length, 30):  # dashed yellow line
            a, b = s / length, min(s + 15, length) / length
            cv2.line(out, (int(x0 + (x1 - x0) * a), int(y0 + (y1 - y0) * a)),
                     (int(x0 + (x1 - x0) * b), int(y0 + (y1 - y0) * b)), (0, 220, 255), 2)
    c = project(center)
    cv2.drawMarker(out, c, (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    lines = [f"Board {args.board_w:.0f} x {args.board_h:.0f} mm at true scale (green)",
             f"Distance to surface at center: {dist:.0f} mm   tilt: {tilt:.1f} deg",
             f"Field of view here: {fov_w:.0f} x {fov_h:.0f} mm",
             "Yellow dashed: keep the whole board inside at every robot pose"]
    banner = np.zeros((20 + 34 * len(lines), w, 3), np.uint8)  # text above the photo, not over it
    for i, t in enumerate(lines):
        cv2.putText(banner, t, (14, 36 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    out = np.vstack([banner, out])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, out)
    print(f"saved {args.out}")
    print(f"distance {dist:.0f} mm, tilt {tilt:.1f} deg, plane inliers {inlier_ratio * 100:.0f}%, "
          f"FOV {fov_w:.0f} x {fov_h:.0f} mm, board corners px {poly.tolist()}")


if __name__ == "__main__":
    main()
