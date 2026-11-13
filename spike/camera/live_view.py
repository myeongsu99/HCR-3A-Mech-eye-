"""확인용 라이브 뷰 (임시 코드). 카메라 설정은 바꾸지 않는다.

키: d = 2D/뎁스 전환, s = 현재 화면 저장, q 또는 Esc = 종료 (창 X 버튼도 종료)
뎁스 모드는 3D 촬영이라 느리고(약 1.7초/장) 매번 프로젝터가 번쩍인다.
"""
import argparse
import os
import time

import cv2
import numpy as np

from camera_group import use_group
from mecheye.area_scan_3d_camera import (Camera, ColorTypeOf2DCamera_Color, Frame2D,
                                         Frame2DAnd3D)

WINDOW = "Mech-Eye live"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def depth_to_color(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    vis = np.zeros(depth.shape, np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth[valid], (1, 99))
        vis[valid] = np.clip((depth[valid] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    color[~valid] = 0
    return color


def grab(camera: Camera, mode: str):
    """한 장 촬영해서 (영상, 오류) 를 돌려준다."""
    if mode == "2d":
        frame = Frame2D()
        err = camera.capture_2d(frame)
        if not err.is_ok():
            return None, err
        if frame.color_type() == ColorTypeOf2DCamera_Color:
            return frame.get_color_image().data().copy(), err
        return cv2.cvtColor(frame.get_gray_scale_image().data(), cv2.COLOR_GRAY2BGR), err
    frame = Frame2DAnd3D()
    err = camera.capture_2d_and_3d(frame)
    if not err.is_ok():
        return None, err
    return depth_to_color(frame.frame_3d().get_depth_map().data()), err


def label(image: np.ndarray, text: str) -> np.ndarray:
    view = image.copy()
    for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(view, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thickness, cv2.LINE_AA)
    return view


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--depth", action="store_true", help="뎁스 모드로 시작")
    parser.add_argument("--frames", type=int, default=0, help="이 장수만 보고 종료 (0 = 계속)")
    args = parser.parse_args()

    infos = Camera.discover_cameras()
    if not infos:
        raise SystemExit("카메라를 찾지 못했습니다. 랜 연결과 Mech-Eye Viewer에서 보이는지 확인하세요.")
    camera = Camera()
    err = camera.connect(infos[0])
    if not err.is_ok():
        raise SystemExit(f"연결 실패: {err.error_description}")
    use_group(camera)
    print(f"연결됨: {infos[0].model} {infos[0].serial_number} ({infos[0].ip_address})")
    print("키: d = 2D/뎁스 전환, s = 저장, q/Esc = 종료")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 768)
    mode = "depth" if args.depth else "2d"
    count, last = 0, time.perf_counter()
    try:
        while True:
            image, err = grab(camera, mode)
            if image is None:
                print(f"촬영 실패: {err.error_description}")
                break
            now = time.perf_counter()
            fps, last = 1.0 / max(now - last, 1e-6), now
            cv2.imshow(WINDOW, label(image, f"{mode.upper()}  {fps:.1f} fps   [d] switch  [s] save  [q] quit"))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("d"):
                mode = "depth" if mode == "2d" else "2d"
                print("모드:", mode)
            elif key == ord("s"):
                os.makedirs(OUT_DIR, exist_ok=True)
                path = os.path.join(OUT_DIR, time.strftime(f"live_{mode}_%Y%m%d_%H%M%S.png"))
                cv2.imwrite(path, image)
                print("저장:", path)

            count += 1
            if args.frames and count >= args.frames:
                break
    finally:
        camera.disconnect()
        cv2.destroyAllWindows()
    print(f"종료 ({count}장)")


if __name__ == "__main__":
    main()
