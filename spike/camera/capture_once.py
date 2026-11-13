"""Spike (throwaway): capture 2D + depth + point cloud once and save them.
Does not change camera parameters."""
import os
import sys
import time

import cv2
import numpy as np
from mecheye.area_scan_3d_camera import (Camera, CameraIntrinsics, ColorTypeOf2DCamera_Color,
                                         Frame2DAnd3D)
from mecheye.shared import FileFormat_PLY
from camera_group import use_group

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(out, exist_ok=True)


def check(err, what):
    if not err.is_ok():
        raise SystemExit(f"{what} failed: {err.error_code} {err.error_description}")


infos = Camera.discover_cameras()
if not infos:
    raise SystemExit("no camera found")
camera = Camera()
check(camera.connect(infos[0]), "connect")
use_group(camera)

frame = Frame2DAnd3D()
t0 = time.perf_counter()
check(camera.capture_2d_and_3d(frame), "capture")
t1 = time.perf_counter()
print(f"capture_2d_and_3d: {t1 - t0:.2f} s")

f2d, f3d = frame.frame_2d(), frame.frame_3d()
is_color = f2d.color_type() == ColorTypeOf2DCamera_Color
print("2D camera type:", "COLOR" if is_color else "MONOCHROME")
image = (f2d.get_color_image() if is_color else f2d.get_gray_scale_image()).data()
print("2D image:", image.shape, image.dtype)
cv2.imwrite(os.path.join(out, "image_2d.png"), image)

depth = f3d.get_depth_map().data()  # float32, mm, nan = invalid
valid = np.isfinite(depth) & (depth > 0)
print(f"depth map: {depth.shape}, valid {valid.mean() * 100:.1f}%")
if valid.any():
    d = depth[valid]
    print(f"depth range (valid): min {d.min():.1f} mm, median {np.median(d):.1f} mm, max {d.max():.1f} mm")
    vis = np.zeros(depth.shape, np.uint8)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    vis[valid] = np.clip((depth[valid] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    vis[~valid] = 0
    cv2.imwrite(os.path.join(out, "depth_vis.png"), vis)
np.save(os.path.join(out, "depth_mm.npy"), depth)

t2 = time.perf_counter()
check(frame.save_textured_point_cloud(FileFormat_PLY, os.path.join(out, "cloud.ply"), False), "save ply")
print(f"save PLY: {time.perf_counter() - t2:.2f} s")

intr = CameraIntrinsics()
check(camera.get_camera_intrinsics(intr), "intrinsics")
k = intr.texture.camera_matrix
print(f"texture intrinsics fx={k.fx:.1f} fy={k.fy:.1f} cx={k.cx:.1f} cy={k.cy:.1f}")
camera.disconnect()
