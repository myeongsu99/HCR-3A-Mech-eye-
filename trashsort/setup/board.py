"""ChArUco 보정판(7×5, A4): 규격, 사진에서 찾아 자세 구하기, 합성 영상(장비 없이 시험·시뮬레이터).

보정판 좌표: 원점 = 체스판 한 모서리, x = 열 방향, y = 행 방향, z = 보정판 뒤쪽(카메라 반대쪽).
"""
import json
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..core import vision
from ..drivers.base import Frame

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "charuco", "board.json"), encoding="utf-8") as _f:
    BOARD = json.load(_f)
PAPER_MARGIN_MM = 12.0       # 합성 영상: 보정판 둘레 흰 종이


@dataclass(frozen=True)
class BoardSpec:
    square_mm: float
    marker_mm: float
    cols: int = BOARD["cols"]
    rows: int = BOARD["rows"]
    dictionary: str = BOARD["dictionary"]

    @property
    def size_mm(self):
        return self.cols * self.square_mm, self.rows * self.square_mm


def spec_from_six(six_mm: float) -> BoardSpec:
    """칸 6개 길이(자로 잰 값, mm) → 칸·마커 크기."""
    square = float(six_mm) / 6.0
    return BoardSpec(round(square, 4), round(square * BOARD["marker_ratio"], 4))


def _board(spec: BoardSpec):
    return cv2.aruco.CharucoBoard((spec.cols, spec.rows), spec.square_mm, spec.marker_mm,
                                  cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary)))


def detect(img, spec: BoardSpec, K, dist=None) -> dict:
    """→ {"corners": n} 또는 {"corners", "T_cam_board"(4×4), "rms"(px), "px"(코너 픽셀)}. 코너 6개 미만이면 자세 없음."""
    b = _board(spec)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    cc, ci, _, _ = cv2.aruco.CharucoDetector(b).detectBoard(gray)
    n = 0 if ci is None else len(ci)
    if n < 6:
        return {"corners": n}
    dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64)
    cc, ci = cc.reshape(-1, 1, 2).astype(np.float32), ci.reshape(-1, 1)
    obj, imgp = b.matchImagePoints(cc, ci)
    ok, rvec, tvec = cv2.solvePnP(obj, imgp, np.asarray(K, np.float64), dist)
    if not ok:
        return {"corners": n}
    proj, _ = cv2.projectPoints(obj, rvec, tvec, np.asarray(K, np.float64), dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3], _ = cv2.Rodrigues(rvec)
    T[:3, 3] = tvec.ravel()
    return {"corners": n, "T_cam_board": T, "rms": rms, "px": imgp.reshape(-1, 2).tolist()}


_PATTERN = {}


def _pattern(spec: BoardSpec, ppm: float):
    key = (spec, ppm)
    if key not in _PATTERN:
        w, h = spec.size_mm
        m = PAPER_MARGIN_MM
        inner = _board(spec).generateImage((int(round(w * ppm)), int(round(h * ppm))), marginSize=0, borderBits=1)
        paper = np.full((int(round((h + 2 * m) * ppm)), int(round((w + 2 * m) * ppm))), 255, np.uint8)
        o = int(round(m * ppm))
        paper[o:o + inner.shape[0], o:o + inner.shape[1]] = inner
        _PATTERN[key] = paper
    return _PATTERN[key]


def render(spec: BoardSpec, K, size, T_cam_board, background: int = 120, ppm: float = 8.0) -> np.ndarray:
    """보정판을 카메라(K, size=(w, h))로 본 합성 영상(BGR). 종이 밖은 회색 바탕."""
    paper = _pattern(spec, ppm)
    m = PAPER_MARGIN_MM
    R, t = T_cam_board[:3, :3], T_cam_board[:3, 3]
    H = np.asarray(K, np.float64) @ np.column_stack([R[:, 0], R[:, 1], t])        # 보정판 (x, y, 1) mm → 영상
    S = np.array([[1 / ppm, 0, -m], [0, 1 / ppm, -m], [0, 0, 1]])                 # 종이 픽셀 → 보정판 mm
    gray = cv2.warpPerspective(paper, H @ S, tuple(size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=background)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def plane_depth(K, size, T_base_cam, z: float) -> np.ndarray:
    """카메라에서 베이스 평면 z까지의 깊이(mm, 카메라 z). 평면을 못 보는 픽셀은 nan."""
    w, h = size
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    Ki = np.linalg.inv(np.asarray(K, np.float64))
    rays = np.stack([u, v, np.ones_like(u)], -1).astype(np.float64) @ Ki.T      # 카메라 좌표, z = 1
    dz = rays @ T_base_cam[:3, :3].T[:, 2]                                       # 베이스 z 성분
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - T_base_cam[2, 3]) / dz
    t[~np.isfinite(t) | (t <= 0)] = np.nan
    return t.astype(np.float32)


class SimSetupCamera:
    """장비 없이 현장 설정: 평소엔 재생 사진, set_board(True)면 로봇 지금 자세에서 본 보정판 합성 영상.
    truth = {"hand_eye": 4×4, "mount": "wrist+", "board_T": 4×4(베이스), "six_mm", "table_z"}."""

    def __init__(self, replay_folder: str, robot, truth: dict):
        from ..core import geometry as geo
        from ..drivers.sim import ReplayCamera
        self.replay = ReplayCamera(replay_folder)
        self.K = self.replay.K
        self.size = (self.replay.rgb.shape[1], self.replay.rgb.shape[0])
        self.robot = robot
        self.mount = (np.array(truth["hand_eye"], np.float64), geo.MOUNTS[truth["mount"]])
        self.board_T = np.array(truth["board_T"], np.float64)
        self.spec = spec_from_six(truth["six_mm"])
        self.table_z = float(truth["table_z"])
        self.board_on = False

    def set_board(self, on: bool) -> None:
        self.board_on = bool(on)

    def camera_pose(self) -> np.ndarray:
        s = self.robot.state()
        return vision.camera_T(s.position, s.orientation, s.joint[5], self.mount)

    def capture(self) -> Frame:
        if not self.board_on:
            return self.replay.capture()
        T_cam = self.camera_pose()
        img = render(self.spec, self.K, self.size, np.linalg.inv(T_cam) @ self.board_T)
        return Frame(img, plane_depth(self.K, self.size, T_cam, self.table_z))

    def close(self) -> None:
        pass


def load_truth(replay_folder: str) -> Optional[dict]:
    path = os.path.join(replay_folder, "sim_truth.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
