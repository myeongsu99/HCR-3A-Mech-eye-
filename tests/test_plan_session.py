"""배치 검토 세션: 시작 검토, 다시 검토, 잘못된 입력, 명령행."""
import json
import os
import shutil
import tempfile
import unittest

from trashsort.app import server
from trashsort.plan import layout
from trashsort.plan.session import PlanSession


class PlanSessionTests(unittest.TestCase):
    def test_starts_with_demo_review(self):
        snap = PlanSession(layout.demo()).snapshot()
        self.assertTrue(snap["result"]["passed"])
        self.assertEqual(len(snap["frames"]), 7)
        self.assertGreater(snap["result"]["timing"]["mean"], 0)
        self.assertEqual(snap["state"], "준비")
        self.assertEqual(len(snap["marks"]["lines"][0]), 4)
        self.assertTrue(snap["path"])

    def test_review_command_updates(self):
        s = PlanSession(layout.demo())
        d = layout.to_dict(layout.demo())
        d["bins"]["plastic_bottle"] = [900, 0]
        self.assertEqual(s.command("review", {"layout": d}), (True, "불합격 1개"))
        snap = s.snapshot()
        self.assertFalse(snap["result"]["passed"])
        self.assertTrue(snap["bad"])
        self.assertEqual(snap["layout"]["bins"]["plastic_bottle"], [900.0, 0.0])

    def test_review_bad_input_message(self):
        s = PlanSession(layout.demo())
        d = layout.to_dict(layout.demo())
        d["source_bin"]["w"] = "x"
        ok, msg = s.command("review", {"layout": d})
        self.assertFalse(ok)
        self.assertIn("집는 통", msg)
        self.assertTrue(s.snapshot()["result"]["passed"])

    def test_save_writes_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "new")
            ok, msg = PlanSession(layout.demo()).command("save", {"folder": folder})
            self.assertTrue(ok, msg)
            site = json.load(open(os.path.join(folder, "site.json"), encoding="utf-8"))
            self.assertEqual(site["site"], "new")
            self.assertEqual(len(site["home"]["joint"]), 6)
            st = json.load(open(os.path.join(folder, "setup_state.json"), encoding="utf-8"))
            self.assertEqual((st["saved"], st["draft"]), ({}, ["home", "bins", "workspace"]))
            rep = json.load(open(os.path.join(folder, "layout_report.json"), encoding="utf-8"))
            self.assertTrue(rep["result"]["passed"])

    def test_save_refuses_configured_site(self):
        repo = os.path.join(os.path.dirname(__file__), "..")
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("site.json", "hand_eye.json"):
                shutil.copy(os.path.join(repo, "sites", "demo", name), tmp)
            before = open(os.path.join(tmp, "site.json"), "rb").read()
            self.assertEqual(PlanSession(layout.demo()).command("save", {"folder": tmp}),
                             (False, "이미 설정된 현장입니다"))
            self.assertEqual(open(os.path.join(tmp, "site.json"), "rb").read(), before)

    def test_save_needs_folder(self):
        self.assertFalse(PlanSession(layout.demo()).command("save", {"folder": ""})[0])

    def test_plan_args(self):
        a = server.parse_plan_args(["--from", "sites/demo"])
        self.assertEqual((a.port, a.source), (8766, "sites/demo"))


if __name__ == "__main__":
    unittest.main()
