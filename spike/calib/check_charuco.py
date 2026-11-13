"""Capture once and check that the printed ChArUco board is detected.

Reports detected markers/corners, the board pose from the 2D image (solvePnP), and compares the
board distance from PnP with the depth map at the same corners. If the print scale is wrong, the two
disagree by roughly the scale error. It selects parameter group 123 (camera_group.py) and changes nothing else.

Usage: python spike/calib/check_charuco.py [--out PATH]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "camera"))
from camera_group import use_group  # noqa: E402
from mecheye.area_scan_3d_camera import (Camera, CameraIntrinsics, ColorTypeOf2DCamera_Color,
                                         Frame2DAnd3D)

HERE = os.path.dirname(__file__)


def ok(err, what):
    if not err.is_ok():
        raise SystemExit(f"{what} failed: {err.error_description}")


def load_board():
    with open(os.path.join(HERE, "board", "board.json"), encoding="utf-8") as f:
        b = json.load(f)
    board = cv2.aruco.CharucoBoard((b["cols"], b["rows"]), b["square_mm"], b["marker_mm"],
                                   cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dictionary"])))
    return board, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "output", "charuco_check.png"))
    args = ap.parse_args()
    board, spec = load_board()
    total_corners = (spec["cols"] - 1) * (spec["rows"] - 1)
    total_markers = len(board.getIds())

    cam = Camera()
    infos = Camera.discover_cameras()
    if not infos:
        raise SystemExit("no camera found")
    ok(cam.connect(infos[0]), "connect")
    use_group(cam)
    intr = CameraIntrinsics()
    ok(cam.get_camera_intrinsics(intr), "intrinsics")
    m, d = intr.texture.camera_matrix, intr.texture.camera_distortion
    K = np.array([[m.fx, 0, m.cx], [0, m.fy, m.cy], [0, 0, 1]], np.float64)
    dist = np.array([d.k1, d.k2, d.p1, d.p2, d.k3], np.float64)
    frame = Frame2DAnd3D()
    ok(cam.capture_2d_and_3d(frame), "capture")
    f2 = frame.frame_2d()
    img = (f2.get_color_image() if f2.color_type() == ColorTypeOf2DCamera_Color
           else f2.get_gray_scale_image()).data().copy()
    depth = frame.frame_3d().get_depth_map().data().copy()
    cam.disconnect()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"image mean {gray.mean():.0f}/255, saturated {np.mean(gray >= 250) * 100:.1f}%")

    cc, ci, mc, mi = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    n_m = 0 if mi is None else len(mi)
    n_c = 0 if ci is None else len(ci)
    if n_c:  # OpenCV 5 returns (N, 2) / (N,); drawing and matching expect (N, 1, 2) / (N, 1)
        cc, ci = cc.reshape(-1, 1, 2).astype(np.float32), ci.reshape(-1, 1)
    print(f"markers {n_m}/{total_markers}, corners {n_c}/{total_corners}")
    out = img.copy()
    if n_m:
        cv2.aruco.drawDetectedMarkers(out, mc, mi)
    lines = [f"markers {n_m}/{total_markers}   corners {n_c}/{total_corners}"]

    if n_c >= 6:
        cv2.aruco.drawDetectedCornersCharuco(out, cc, ci, (0, 0, 255))
        obj, imgp = board.matchImagePoints(cc, ci)
        good, rvec, tvec = cv2.solvePnP(obj, imgp, K, dist)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, axis=1))))
        R, _ = cv2.Rodrigues(rvec)
        tilt = float(np.degrees(np.arccos(abs(R[2, 2]))))
        cv2.drawFrameAxes(out, K, dist, rvec, tvec, 40, 3)

        # PnP depth of each corner vs measured depth map
        cam_pts = (R @ obj.reshape(-1, 3).T + tvec).T
        diffs = []
        for (u, v), p in zip(imgp.reshape(-1, 2), cam_pts):
            ui, vi = int(round(u)), int(round(v))
            win = depth[max(vi - 3, 0):vi + 4, max(ui - 3, 0):ui + 4]
            win = win[np.isfinite(win) & (win > 0)]
            if win.size:
                diffs.append(float(np.median(win)) - p[2])
        dist_mm = float(np.linalg.norm(tvec))
        print(f"reprojection RMS {rms:.2f} px, board distance {dist_mm:.0f} mm, tilt {tilt:.1f} deg")
        lines.append(f"reproj RMS {rms:.2f} px   distance {dist_mm:.0f} mm   tilt {tilt:.1f} deg")
        if diffs:
            med = float(np.median(diffs))
            scale_err = med / float(np.median(cam_pts[:, 2])) * 100
            print(f"depth map - PnP depth: median {med:+.1f} mm over {len(diffs)} corners "
                  f"(~{scale_err:+.1f}% -> print scale check)")
            lines.append(f"depth - PnP: {med:+.1f} mm (~{scale_err:+.1f}% scale)")
    else:
        print("not enough corners for a pose (need >= 6)")

    banner = np.zeros((20 + 34 * len(lines), out.shape[1], 3), np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(banner, t, (14, 36 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, np.vstack([banner, out]))
    print("saved", args.out)


if __name__ == "__main__":
    main()
