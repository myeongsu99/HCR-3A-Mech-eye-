"""실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s spike/gui -t spike/gui -p "test_meshes.py"

CAD(Body HCR3A R00 3D.stp)에서 만든 링크별 STL(tools/step_to_mesh.py 결과)이 관절 좌표계에 맞게 놓였는지.
"""
import json
import os
import struct
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kin  # noqa: E402

MESHES = os.path.join(HERE, "static", "meshes")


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
        meta = json.load(open(os.path.join(MESHES, "meta.json"), encoding="utf-8"))
        self.assertLess(meta["residual_mm"], 2.0)
        self.assertEqual(len(meta["q_cad"]), 6)

    def test_tool_end_near_flange_at_home(self):
        v = read_stl(os.path.join(MESHES, "link6.stl"))
        F6 = kin.link_frames(kin.HOME_JOINT)[6]
        c = F6[:3, :3] @ v.mean(axis=0) + F6[:3, 3]
        self.assertLess(np.linalg.norm(c - kin.fk(kin.HOME_JOINT)[:3, 3]), 80.0)

    def test_base_bottom_at_zero(self):
        v = read_stl(os.path.join(MESHES, "link0.stl"))
        self.assertGreaterEqual(v[:, 2].min(), -5.0)
        self.assertLessEqual(v[:, 2].min(), 5.0)


if __name__ == "__main__":
    unittest.main()
