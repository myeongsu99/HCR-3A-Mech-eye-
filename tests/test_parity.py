"""데모 현장을 장비 없이(--sim) 돌렸을 때 첫 계획이 시제품(spike/)과 같은지. 인식 모델이 없거나 시제품이 없으면 건너뜀."""
import os
import sys
import unittest

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SITE = os.path.join(REPO, "sites", "demo")
REPLAY = os.path.join(SITE, "replay")


def _model_path():
    from trashsort import config
    return config.load_site(SITE, check_files=False).model


@unittest.skipUnless(os.path.isfile(_model_path()) and os.path.isdir(os.path.join(REPO, "spike", "vision")),
                     "인식 모델 또는 시제품 없음")
class SimParityTests(unittest.TestCase):
    def test_sim_first_plan_matches_prototype(self):
        from trashsort.app import server
        runner, _ = server.build(server.parse_args(["--site", SITE, "--sim", REPLAY]))
        new = runner.cell
        new_shot = new.shoot()
        new_steps, new_problems = new.plan(new_shot.grasps[0], new_shot.top)

        sys.path[:0] = [os.path.join(REPO, "spike", d) for d in ("gui", "vision", "point", "calib")] + [REPO]
        import pick_place as opp
        import sim as osim
        import gripper as ogr
        import grasp_view as ogv
        old = opp.PickCell(osim.FakeSession(), osim.FakeCamera(REPLAY), ogr.FakeGripper(0.0),
                           opp.PickConfig(air=100.0, tip_offset=tuple(new.c.tip_offset)), opp.load_bins(), new.model_path,
                           0.5, log=lambda *a: None)
        old_shot = old.shoot()
        old_steps, old_problems = old.plan(old_shot.grasps[0], old_shot.top)

        self.assertEqual([g.cls for g in new_shot.grasps], [g.cls for g in old_shot.grasps])
        for a, b in zip(new_shot.grasps, old_shot.grasps):
            np.testing.assert_allclose(a.center, b.center, atol=0.01)
        self.assertEqual(new_problems, old_problems)
        pa = [T[:3, 3] for s in new_steps if s.kind == "move" for T in s.poses]
        pb = [T[:3, 3] for s in old_steps if s.kind == "move" for T in s.poses]
        self.assertEqual(len(pa), len(pb))
        np.testing.assert_allclose(np.array(pa), np.array(pb), atol=0.01)


if __name__ == "__main__":
    unittest.main()
