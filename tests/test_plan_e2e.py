"""배치 검토 초안 → 현장 설정(장비 없이) 1–6단계 → 운영 한 사이클."""
import os
import tempfile
import unittest

from tests.test_setup_e2e import DEMO, REPLAY, run_cycle, run_setup
from trashsort.plan import layout
from trashsort.plan.session import PlanSession
from trashsort.setup.session import SetupSession


@unittest.skipUnless(os.path.isfile(DEMO.model), "인식 모델 파일 없음")
class PlanToSetupEndToEnd(unittest.TestCase):
    def test_plan_draft_to_running_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "newsite")
            ok, msg = PlanSession(layout.demo()).command("save", {"folder": folder})
            self.assertTrue(ok, msg)
            s = SetupSession(folder, sim=REPLAY)
            s.settle = 0.0
            try:
                self.assertEqual(s.snapshot()["steps"]["connect"], "열림")
                run_setup(self, s, folder, draft=True)
            finally:
                s.close()
            run_cycle(self, folder)


if __name__ == "__main__":
    unittest.main()
