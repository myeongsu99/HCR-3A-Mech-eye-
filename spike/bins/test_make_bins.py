"""실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s spike/bins -t spike/bins -p "test_*.py"

3D 프린트용 통 메시: 닫힌 면(구멍 없음), 바깥쪽을 향한 면, 치수, 프린터 바닥(256mm) 안.
"""
import math
import os
import struct
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_bins as mb  # noqa: E402


def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


class MeshTests(unittest.TestCase):
    def test_closed_and_consistent(self):
        """모든 모서리가 정확히 두 면에 반대 방향으로 한 번씩 → 슬라이서가 고칠 것 없는 닫힌 몸체."""
        V, F = mb.bin_mesh(mb.SOURCE)
        edges = Counter()
        for f in F:
            for i in range(3):
                edges[(f[i], f[(i + 1) % 3])] += 1
        self.assertTrue(all(n == 1 for n in edges.values()))
        self.assertTrue(all(edges[(b, a)] == 1 for a, b in edges))

    def test_volume_matches_box_minus_cavity(self):
        """모따기 없는 통: 부피 = 바깥 둥근 사각기둥 − 안쪽 공간(양수 = 면이 바깥을 향함)."""
        s = mb.BinSpec("t", 100.0, 80.0, 50.0, wall=2.0, floor=3.0, radius=8.0, chamfer=0.0, fillet=0.0, k=64)
        V, F = mb.bin_mesh(s)

        def area(w, l, r):
            return w * l - (4 - math.pi) * r * r
        H = s.floor + s.depth
        expect = area(104, 84, 8) * H - area(100, 80, 6) * s.depth
        self.assertAlmostEqual(volume(V, F), expect, delta=expect * 2e-3)

    def test_inner_size_and_height(self):
        for s in (mb.SOURCE, mb.TARGET):
            V, _ = mb.bin_mesh(s)
            size = V.max(axis=0) - V.min(axis=0)
            np.testing.assert_allclose(size, [s.inner_w + 2 * s.wall, s.inner_l + 2 * s.wall, s.floor + s.depth],
                                       atol=1e-6)
            self.assertAlmostEqual(V[:, 2].min(), 0.0)

    def test_fits_bambu_bed(self):
        for s in (mb.SOURCE, mb.TARGET):
            V, _ = mb.bin_mesh(s)
            self.assertTrue(((V.max(axis=0) - V.min(axis=0)) <= mb.BED - 2 * mb.BED_MARGIN).all(), s.name)

    def test_stl_file(self):
        V, F = mb.bin_mesh(mb.TARGET)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.stl")
            mb.write_stl(p, V, F)
            with open(p, "rb") as f:
                f.read(80)
                n = struct.unpack("<I", f.read(4))[0]
            self.assertEqual(n, len(F))
            self.assertEqual(os.path.getsize(p), 84 + 50 * len(F))


if __name__ == "__main__":
    unittest.main()
