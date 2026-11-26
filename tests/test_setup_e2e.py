"""장비 없이 빈 폴더에서 현장 설정 1–6단계를 명령만으로 끝내고, 그 폴더로 운영 사이클이 도는지."""
import json
import os
import tempfile
import time
import unittest

import numpy as np

from trashsort import config
from trashsort.app import server
from trashsort.core import cell, vision
from trashsort.setup import checks, report
from trashsort.setup.session import SetupSession

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPLAY = os.path.join(REPO, "sites", "demo", "replay")
DEMO = config.load_site(os.path.join(REPO, "sites", "demo"), check_files=False)


def wait_for(cond, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


@unittest.skipUnless(os.path.isfile(DEMO.model), "인식 모델 파일 없음")
class SetupEndToEnd(unittest.TestCase):
    def test_empty_folder_to_running_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "newsite")
            s = SetupSession(folder, sim=REPLAY)
            s.settle = 0.0
            try:
                self._setup(s, folder)
            finally:
                s.close()
            self._run_cycle(folder)

    def ok(self, s, cmd, args=None, wait=0.0):
        ok, msg = s.command(cmd, args or {})
        self.assertTrue(ok, f"{cmd}: {msg}")
        if wait:
            self.assertTrue(wait_for(lambda: s.snapshot()["state"] != "실행", wait), cmd)
            snap = s.snapshot()
            self.assertEqual(snap["state"], "준비", f"{cmd}: {snap['reason']}")
        return msg

    def _setup(self, s, folder):
        cam = {k: v for k, v in DEMO.camera.items() if k not in ("mount", "hand_eye")}
        self.ok(s, "connect", {"site": "newsite", "robot": DEMO.robot, "camera": cam, "model": DEMO.model})
        s.robot.move_time = 0.0
        home = s.robot.state()                                   # 시뮬레이터는 데모 홈에서 시작
        # 2 손눈 보정
        self.ok(s, "handeye_start", {"six_mm": 145.5}, wait=120.0)
        self.assertTrue(s.snapshot()["handeye"]["result"]["passed"])
        self.ok(s, "handeye_save")
        # 3 홈
        self.ok(s, "set_home")
        # 4 담는 통: 조그 대신 시뮬레이터 로봇을 그 자리에 둔다
        for cls, b in DEMO.bins.items():
            pos, ori = vision.pointing_pose(b["point"], s.c.tool_len, b["rz"], s.c.tip_offset)
            s.robot.place(pos, ori)
            self.ok(s, "teach_bin", {"cls": cls})
        self.ok(s, "bin_dims", {"bin_size": 164, "bin_h": 100})
        self.ok(s, "go_home", wait=60.0)
        # 5 작업대·집는 통
        self.ok(s, "workspace_photo")
        st = s.robot.state()
        T = vision.camera_T(st.position, st.orientation, st.joint[5], s.mount)
        sb = DEMO.workspace["source_bin"]
        px = [list(vision.project(p, s.camera.K, T)) for p in checks.source_corners(sb, s.snapshot()["table_z"])]
        self.ok(s, "workspace_save", {"corners": px, "source_h": 80, "table": DEMO.workspace["table"]})
        # 6 확인
        self.ok(s, "verify_a_photo", wait=120.0)
        self.assertIsNotNone(s.image("verify_a"))
        self.ok(s, "verify_a", {"ok": True})
        self.ok(s, "verify_b_start", {"six_mm": 145.5}, wait=60.0)
        self.ok(s, "verify_b", {"error_mm": 1.0})
        self.ok(s, "go_home", wait=60.0)
        self.ok(s, "verify_c_start", wait=180.0)
        r = report.read(folder)
        self.assertIsNotNone(r)
        self.assertTrue(r["passed"], r["reasons"])
        self.assertEqual(set(s.snapshot()["steps"].values()), {"저장됨"})
        cfg = config.load_site(folder)                           # 부분이 아닌 완성 설정으로 읽힘
        self.assertEqual(len(cfg.home_joint), 6)
        self.assertLess(np.linalg.norm(np.array(cfg.home[0]) - home.position), 0.5)

    def _run_cycle(self, folder):
        rn, closers = server.build(server.parse_args(["--site", folder, "--sim", REPLAY]))
        try:
            self.assertFalse(any("설정 보고서" in line for line in rn.snapshot()["log"]), rn.snapshot()["log"])
            ok, msg = rn.start()
            self.assertTrue(ok, msg)
            self.assertTrue(wait_for(lambda: any("치운 것으로" in line for line in rn.snapshot()["log"]), 180.0),
                            rn.snapshot()["log"])
        finally:
            rn.estop()
            rn.join(10.0)
            for c in closers:
                c.close()


if __name__ == "__main__":
    unittest.main()
