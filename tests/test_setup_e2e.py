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


def _ok(test, s, cmd, args=None, wait=0.0):
    ok, msg = s.command(cmd, args or {})
    test.assertTrue(ok, f"{cmd}: {msg}")
    if wait:
        test.assertTrue(wait_for(lambda: s.snapshot()["state"] != "실행", wait), cmd)
        snap = s.snapshot()
        test.assertEqual(snap["state"], "준비", f"{cmd}: {snap['reason']}")
    return msg


def run_setup(test, s, folder, draft=False):
    """명령만으로 현장 설정 1–6단계(데모 배치 값). draft면 3·4·5단계가 초안으로 시작하는지도 본다."""
    cam = {k: v for k, v in DEMO.camera.items() if k not in ("mount", "hand_eye")}
    _ok(test, s, "connect", {"site": "newsite", "robot": DEMO.robot, "camera": cam, "model": DEMO.model,
                             "gripper": {"driver": "robot_io"}})
    _ok(test, s, "gripper_open", {})
    _ok(test, s, "gripper_close", {})
    s.robot.move_time = 0.0
    home = s.robot.state()                                   # 시뮬레이터는 데모 홈에서 시작
    # 2 손눈 보정
    _ok(test, s, "handeye_start", {"six_mm": 145.5}, wait=120.0)
    test.assertTrue(s.snapshot()["handeye"]["result"]["passed"])
    _ok(test, s, "handeye_save")
    if draft:
        test.assertEqual(s.snapshot()["steps"]["home"], "초안")
    # 3 홈
    _ok(test, s, "set_home")
    # 4 담는 통: 조그 대신 시뮬레이터 로봇을 그 자리에 둔다
    for cls, b in DEMO.bins.items():
        pos, ori = vision.pointing_pose(b["point"], s.c.tool_len, b["rz"], s.c.tip_offset)
        s.robot.place(pos, ori)
        _ok(test, s, "teach_bin", {"cls": cls})
    _ok(test, s, "bin_dims", {"bin_size": 164, "bin_h": 100})
    _ok(test, s, "go_home", wait=60.0)
    if draft:
        test.assertEqual(s.snapshot()["steps"]["workspace"], "초안")
    # 5 작업대·집는 통
    _ok(test, s, "workspace_photo")
    st = s.robot.state()
    T = vision.camera_T(st.position, st.orientation, st.joint[5], s.mount)
    sb = DEMO.workspace["source_bin"]
    px = [list(vision.project(p, s.camera.K, T)) for p in checks.source_corners(sb, s.snapshot()["table_z"])]
    _ok(test, s, "workspace_save", {"corners": px, "source_h": 80, "table": DEMO.workspace["table"]})
    # 6 확인
    _ok(test, s, "verify_a_photo", wait=120.0)
    test.assertIsNotNone(s.image("verify_a"))
    _ok(test, s, "verify_a", {"ok": True})
    _ok(test, s, "verify_b_start", {"six_mm": 145.5}, wait=60.0)
    _ok(test, s, "verify_b", {"error_mm": 1.0})
    _ok(test, s, "go_home", wait=60.0)
    _ok(test, s, "verify_c_start", wait=180.0)
    r = report.read(folder)
    test.assertIsNotNone(r)
    test.assertTrue(r["passed"], r["reasons"])
    test.assertEqual(set(s.snapshot()["steps"].values()), {"저장됨"})
    cfg = config.load_site(folder)                           # 부분이 아닌 완성 설정으로 읽힘
    test.assertEqual(len(cfg.home_joint), 6)
    test.assertLess(np.linalg.norm(np.array(cfg.home[0]) - home.position), 0.5)


def run_cycle(test, folder):
    rn, closers = server.build(server.parse_args(["--site", folder, "--sim", REPLAY]))
    try:
        test.assertFalse(any("설정 보고서" in line for line in rn.snapshot()["log"]), rn.snapshot()["log"])
        ok, msg = rn.start()
        test.assertTrue(ok, msg)
        test.assertTrue(wait_for(lambda: any("치운 것으로" in line for line in rn.snapshot()["log"]), 180.0),
                        rn.snapshot()["log"])
        log = rn.snapshot()["log"]
        for name in ("열림", "닫힘"):                       # 로봇 I/O 그리퍼: 사이클 중 램프 확인
            test.assertTrue(any(line.endswith(f" 그리퍼 {name} 확인") for line in log), log)
    finally:
        rn.estop()
        rn.join(120.0)                                   # 분석 중이면 끝날 때까지(남은 스레드가 다음 시험과 겹치지 않게)
        test.assertFalse(rn._worker is not None and rn._worker.is_alive(), "사이클 스레드가 끝나지 않음")
        for c in closers:
            c.close()


@unittest.skipUnless(os.path.isfile(DEMO.model), "인식 모델 파일 없음")
class SetupEndToEnd(unittest.TestCase):
    def test_empty_folder_to_running_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "newsite")
            s = SetupSession(folder, sim=REPLAY)
            s.settle = 0.0
            try:
                run_setup(self, s, folder)
            finally:
                s.close()
            run_cycle(self, folder)


if __name__ == "__main__":
    unittest.main()
