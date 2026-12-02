"""배치 입력: 데모·화면 JSON·현장 설정 초안, 놓는 점·홈 관절·집는 통 구석."""
import json
import math
import os
import tempfile
import unittest

import numpy as np

from trashsort import config
from trashsort.drivers.hcr3a import HCR3A_MODEL as M
from trashsort.plan import layout


class LayoutTests(unittest.TestCase):
    def test_demo_matches_site(self):
        l = layout.demo()
        self.assertEqual(l.bins["plastic_bottle"], (522.8, -63.2))
        self.assertAlmostEqual(layout.bins_of(l)["can"].point[2], 139.6)
        self.assertAlmostEqual(l.table["z"], -8.4)

    def test_dict_round_trip(self):
        self.assertEqual(layout.from_dict(layout.to_dict(layout.demo())), layout.demo())

    def test_from_dict_rejects_bad_input(self):
        d = layout.to_dict(layout.demo())
        d["source_bin"]["w"] = "abc"
        with self.assertRaises(ValueError) as cm:
            layout.from_dict(d)
        self.assertIn("집는 통", str(cm.exception))
        d = layout.to_dict(layout.demo())
        d["bin_size"] = 0
        with self.assertRaises(ValueError) as cm:
            layout.from_dict(d)
        self.assertIn("담는 통 크기", str(cm.exception))

    def test_home_joint_demo(self):
        site = config.load_site(layout.DEMO_SITE, check_files=False)
        np.testing.assert_allclose(layout.home_joint(layout.demo(), M), site.home_joint, atol=0.5)   # 현장에 저장한 홈 관절

    def test_rotated_source_bin_corners(self):
        l = layout.demo()
        l.source_bin.update(deg=90.0, w=200.0, l=300.0)
        pts = layout.source_points(l)
        self.assertEqual(len(pts), 5)
        a = math.radians(90.0)
        ex, ey = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        c = np.array([l.source_bin["x"], l.source_bin["y"]])
        for p in pts:
            u, v = (p[:2] - c) @ ex, (p[:2] - c) @ ey
            self.assertLessEqual(abs(u), 100.0 - 34.9)
            self.assertLessEqual(abs(v), 150.0 - 34.9)

    def test_draft_site_loads_partial(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "site.json"), "w", encoding="utf-8") as f:
                json.dump(dict(site="x", **layout.draft_site(layout.demo(), M)), f)
            cfg = config.load_site(d, partial=True)
        self.assertEqual(len(cfg.home_joint), 6)
        self.assertEqual(set(cfg.bins), {"can", "paper_cup", "plastic_bottle"})
        self.assertIn("source_bin", cfg.workspace)
        self.assertEqual(cfg.workspace["bin_h"], 100.0)


if __name__ == "__main__":
    unittest.main()
