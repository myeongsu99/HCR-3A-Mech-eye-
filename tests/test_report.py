"""설정 보고서: 합격/불합격, 운영 시작 때 경고."""
import json
import os
import shutil
import tempfile
import time
import unittest

from trashsort import config
from trashsort.setup import report, state

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOOD = {"a": "맞음", "b_mm": 1.0, "c": {"can": "도착", "paper_cup": "도착", "plastic_bottle": "도착"}}


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = self.tmp.name
        for name in ("site.json", "hand_eye.json"):
            shutil.copy(os.path.join(REPO, "sites", "demo", name), self.folder)
        self.cfg = config.load_site(self.folder, check_files=False)
        self.st = state.load_state(self.folder)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, results, st=None):
        return report.build(self.folder, self.cfg, st or self.st, results, "0.1.0")

    def test_report_passed_and_failed(self):
        r = self.build(GOOD)
        self.assertTrue(r["passed"], r["reasons"])
        self.assertEqual(r["hand_eye"]["mount"], "wrist+")
        bad = self.build(dict(GOOD, b_mm=4.0))
        self.assertFalse(bad["passed"])
        self.assertIn("확인 b", bad["reasons"][0])
        bad = self.build(dict(GOOD, c=dict(GOOD["c"], plastic_bottle="거부: 특이점")))
        self.assertFalse(bad["passed"])
        stale = dict(self.st, stale=["workspace"])
        self.assertFalse(self.build(GOOD, stale)["passed"])

    def test_run_warning_cases(self):
        self.assertIn("설정 보고서가 없습니다", report.run_warning(self.folder))
        report.write(self.folder, self.build(dict(GOOD, b_mm=4.0)))
        self.assertIn("불합격", report.run_warning(self.folder))
        report.write(self.folder, self.build(GOOD))
        self.assertIsNone(report.run_warning(self.folder))
        time.sleep(0.05)
        config.save_site(self.cfg)
        os.utime(os.path.join(self.folder, "site.json"))
        self.assertIn("보고서 뒤에 바뀌었", report.run_warning(self.folder))


if __name__ == "__main__":
    unittest.main()
