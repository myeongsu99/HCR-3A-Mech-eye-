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
        from trashsort.core import grasp_plan as gp
        from trashsort.core import geometry as hm
        from trashsort.drivers.hcr3a import HCR3A_MODEL
        from trashsort.drivers.sim import SimRobot
        sys.path[:0] = [os.path.join(REPO, "spike", d) for d in ("gui", "vision", "point", "calib")] + [REPO]
        import pick_place as opp
        import sim as osim
        import gripper as ogr
        import grasp_view as ogv

        runner, _ = server.build(server.parse_args(["--site", SITE, "--sim", REPLAY]))
        new = runner.cell
        new.out_dir = None                       # 현장 output/에 시험 사진을 남기지 않음
        new.source_bin = None                    # 시험 사진은 예전 집는 통 자리에서 찍음(시제품엔 통 밖 거르기 없음)
        old = opp.PickCell(osim.FakeSession(), osim.FakeCamera(REPLAY), ogr.FakeGripper(0.0),
                           opp.PickConfig(air=new.c.air, tip_offset=tuple(new.c.tip_offset)),
                           {k: opp.Bin(np.array(b.point, float), float(b.rz)) for k, b in new.bins.items()},  # 현장 통 위치
                           new.model_path,
                           0.5, log=lambda *a: None,
                           detect=lambda img, m, c: gp.keep_largest_part(ogv.detect(img, m, c)))  # 제품은 마스크 정리
        st = old.session.status()                # 같은 사진을 같은 자세에서 본다: 시제품의 홈(현장 홈은 옮겨짐)
        new.robot = SimRobot(HCR3A_MODEL, joint=list(st.joint))
        new.home = (list(old.home[0]), list(old.home[1]))
        new.home_T = hm.pose_to_T(*new.home)
        from unittest import mock
        fixed_r = lambda xy, cls: gp.SHAPES[cls].radius if cls in gp.SHAPES else 30.0   # noqa: E731
        with mock.patch.object(gp, "measured_radius", fixed_r):    # 시제품은 종류별 고정 반지름(제품은 사진에서 잼)
            new_shot = new.shoot()
        new_steps, new_problems = new.plan(new_shot.grasps[0], new_shot.top)
        old_shot = old.shoot()
        old_steps, old_problems = old.plan(old_shot.grasps[0], old_shot.top)

        self.assertEqual([g.cls for g in new_shot.grasps], [g.cls for g in old_shot.grasps])
        for a, b in zip(new_shot.grasps, old_shot.grasps):
            np.testing.assert_allclose(a.center, b.center, atol=0.01)
        self.assertEqual(new_problems, old_problems)
        self.assertEqual([s.label for s in new_steps], [s.label for s in old_steps])
        for sa, sb in zip(new_steps, old_steps):
            if sa.kind != "move":
                continue
            if sa.label in ("하강", "상승"):   # 수직 잡기: 하강 끝은 잡기 계획대로 TIP_BELOW 아래(시제품은 잡는 높이), 중간 점 수 다름
                shift = [0, 0, gp.TIP_BELOW] if sa.label == "하강" and new_shot.grasps[0].tilt == 0.0 else [0, 0, 0]
                np.testing.assert_allclose(sa.poses[-1][:3, 3], sb.poses[-1][:3, 3] - shift, atol=0.01)
                continue
            self.assertEqual(len(sa.poses), len(sb.poses), sa.label)
            np.testing.assert_allclose(np.array([T[:3, 3] for T in sa.poses]), np.array([T[:3, 3] for T in sb.poses]),
                                       atol=0.01)


if __name__ == "__main__":
    unittest.main()
