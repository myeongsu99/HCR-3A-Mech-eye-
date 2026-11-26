"""화면 메시: 링크별 STL(tools/step_to_mesh.py)이 관절 좌표계에, 카메라 STL(tools/camera_to_mesh.py)이 카메라 좌표계에 맞게 놓였는지."""
import json
import os
import struct
import unittest

import numpy as np

from trashsort.core import kin
from trashsort.drivers.hcr3a import HCR3A_MODEL as M

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trashsort", "app", "static", "models")
MESHES = os.path.join(MODELS, "hcr3a")
CAMERA = os.path.join(MODELS, "nano-gl")


def read_stl(path):
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        data = np.frombuffer(f.read(n * 50), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return data["v"].reshape(-1, 3).astype(float)


class MeshTests(unittest.TestCase):
    def test_files_exist_and_small(self):
        for i in range(7):
            p = os.path.join(MESHES, f"link{i}.stl")
            self.assertTrue(os.path.exists(p), p)
            self.assertLessEqual(os.path.getsize(p), 1_048_576, p)

    def test_cad_fit_residual_small(self):
        with open(os.path.join(MESHES, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertLess(meta["residual_mm"], 2.0)
        self.assertEqual(len(meta["q_cad"]), 6)

    def test_tool_end_near_flange_at_home(self):
        v = read_stl(os.path.join(MESHES, "link6.stl"))
        F6 = kin.link_frames(M, M.home_joint)[6]
        c = F6[:3, :3] @ v.mean(axis=0) + F6[:3, 3]
        self.assertLess(np.linalg.norm(c - kin.fk(M, M.home_joint)[:3, 3]), 80.0)

    def test_camera_mesh_in_optical_frame(self):
        """camera.stl(tools/camera_to_mesh.py)은 카메라 좌표계 기준: z = 보는 방향, 원점 = 보는 축과 앞유리 면이 만나는 점.
        (점구름 원점 = 앞유리 면, 제조사 시야 거리의 기준면)"""
        p = os.path.join(CAMERA, "camera.stl")
        self.assertLessEqual(os.path.getsize(p), 1_048_576)
        v = read_stl(p)
        front = v[np.hypot(v[:, 0], v[:, 1]) < 15.0, 2].max()          # 보는 축 근처 앞면(축이 7° 기울어 모서리는 더 나옴)
        self.assertGreater(front, -5.0)
        self.assertLess(front, 5.0)
        lo, hi = v.min(axis=0), v.max(axis=0)
        self.assertTrue(lo[0] < 0 < hi[0] and lo[1] < 0 < hi[1])       # 렌즈가 몸통 앞면 안에
        self.assertLess(hi[0] - lo[0], 200.0)                           # 몸통 폭 약 154mm(+선)

    def test_base_bottom_at_zero(self):
        v = read_stl(os.path.join(MESHES, "link0.stl"))
        self.assertGreaterEqual(v[:, 2].min(), -5.0)
        self.assertLessEqual(v[:, 2].min(), 5.0)


if __name__ == "__main__":
    unittest.main()
