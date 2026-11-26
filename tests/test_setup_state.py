"""현장 설정 단계 상태: 순서대로 열림, 다시 저장하면 기대는 단계가 다시 확인 필요, 기존 설정 열기."""
import json
import os
import shutil
import tempfile
import unittest

from trashsort.setup import state

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class StateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_open_steps_in_order(self):
        st = state.load_state(self.folder)
        self.assertEqual(state.open_steps(st), ["connect"])
        st = state.mark_saved(st, "connect", "t1")
        self.assertEqual(state.open_steps(st), ["connect", "handeye"])

    def test_redoing_step_marks_dependents_stale(self):
        st = state.load_state(self.folder)
        for s in state.STEPS:
            st = state.mark_saved(st, s, "t1")
        st = state.mark_saved(st, "handeye", "t2")
        self.assertEqual(sorted(st["stale"]), ["verify", "workspace"])
        self.assertEqual(state.open_steps(st), ["connect", "handeye", "home", "bins", "workspace"])
        st = state.mark_saved(st, "workspace", "t3")
        self.assertEqual(st["stale"], ["verify"])

    def test_save_and_load_round_trip(self):
        st = state.mark_saved(state.load_state(self.folder), "connect", "t1")
        state.save_state(self.folder, st)
        self.assertEqual(state.load_state(self.folder), st)

    def test_draft_label(self):
        st = state.load_state(self.folder)
        st["draft"] = ["home", "bins", "workspace"]
        st = state.mark_saved(state.mark_saved(st, "connect", "t"), "handeye", "t")
        self.assertEqual(state.label(st, "home"), "초안")
        self.assertEqual(state.label(st, "bins"), "잠김")          # 앞 단계가 안 끝나면 잠김 그대로
        st = state.mark_saved(st, "home", "t")
        self.assertEqual(st["draft"], ["bins", "workspace"])
        self.assertEqual(state.label(st, "bins"), "초안")
        state.save_state(self.folder, st)
        self.assertEqual(state.load_state(self.folder)["draft"], ["bins", "workspace"])

    def test_existing_complete_site_opens_as_saved(self):
        for name in ("site.json", "hand_eye.json"):
            shutil.copy(os.path.join(REPO, "sites", "demo", name), self.folder)
        st = state.load_state(self.folder)
        self.assertEqual(sorted(st["saved"]), sorted(["connect", "handeye", "home", "bins", "workspace"]))
        self.assertEqual(st["stale"], [])
        self.assertIn("verify", state.open_steps(st))
        self.assertNotIn("verify", st["saved"])


if __name__ == "__main__":
    unittest.main()
