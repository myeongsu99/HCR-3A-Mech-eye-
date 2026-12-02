"""Mech-Eye 카메라 드라이버(검증 구성: NANO-GL). Mech-Eye API(파이썬 mecheye 패키지)가 필요하다.

연결 직후 파라미터 그룹(user set)을 고른다: 카메라를 다시 연결하면 다른 그룹으로 돌아가 있을 수 있다.
K = 2D(텍스처) 영상의 내부 행렬. NANO-GL은 뎁스가 2D 영상과 같은 화소에 맞춰져 나온다.
"""
from typing import Optional

import numpy as np

from .base import Frame


class MechEyeCamera:
    def __init__(self, user_set: str = "123", serial: Optional[str] = None):
        from mecheye.area_scan_3d_camera import Camera, CameraIntrinsics
        infos = Camera.discover_cameras()
        if serial:
            infos = [i for i in infos if i.serial_number == serial]
        if not infos:
            raise ConnectionError("카메라를 찾지 못했습니다" + (f"(serial {serial})" if serial else ""))
        self.cam = Camera()
        self._ok(self.cam.connect(infos[0]), "카메라 연결")
        self._use_user_set(user_set)
        intr = CameraIntrinsics()
        self._ok(self.cam.get_camera_intrinsics(intr), "내부 파라미터")
        m, d = intr.texture.camera_matrix, intr.texture.camera_distortion
        self.K = np.array([[m.fx, 0, m.cx], [0, m.fy, m.cy], [0, 0, 1]], np.float64)
        self.dist = np.array([d.k1, d.k2, d.p1, d.p2, d.k3], np.float64)   # 보정판 자세 계산용(선택 속성)

    @staticmethod
    def _ok(err, what):
        if not err.is_ok():
            raise ConnectionError(f"{what} 실패: {err.error_description}")

    def _use_user_set(self, name: str) -> None:
        current = self.cam.current_user_set().get_name()[1]
        if current != name:
            self._ok(self.cam.user_set_manager().select_user_set(name), f"파라미터 그룹 {name} 선택")

    def capture(self) -> Frame:
        import cv2
        from mecheye.area_scan_3d_camera import ColorTypeOf2DCamera_Color, Frame2DAnd3D
        frame = Frame2DAnd3D()
        self._ok(self.cam.capture_2d_and_3d(frame), "2D+3D 촬영")
        f2 = frame.frame_2d()
        img = (f2.get_color_image() if f2.color_type() == ColorTypeOf2DCamera_Color
               else f2.get_gray_scale_image()).data().copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return Frame(img, frame.frame_3d().get_depth_map().data().copy())

    def close(self) -> None:
        self.cam.disconnect()
