"""현장 설정 세션: 장비 연결·단계 저장·명령. 시뮬레이터 로봇과 재생 카메라를 주입해 시험."""
import json
import os
import tempfile

import numpy as np
import time
import unittest

from trashsort.drivers.hcr3a import HCR3A_MODEL
from trashsort.drivers.sim import ReplayCamera, SimRobot
from trashsort.setup.session import SetupSession

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPLAY = os.path.join(REPO, "sites", "demo", "replay")


def wait_for(cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


class SessionBase(unittest.TestCase):
    move_time = 0.2

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.join(self.tmp.name, "newsite")
        self.model = os.path.join(self.tmp.name, "best.pt")
        open(self.model, "w").close()
        self.robots = []

        def connect(cfg, sim):
            r = SimRobot(HCR3A_MODEL, move_time=self.move_time)
            self.robots.append(r)
            return r, ReplayCamera(REPLAY)
        self.s = SetupSession(self.folder, sim=REPLAY, connect=connect)

    def tearDown(self):
        self.s.close()
        self.tmp.cleanup()

    @property
    def robot(self):
        return self.robots[-1]

    def connect_args(self, **over):
        a = {"site": "newsite", "robot": {"driver": "hcr3a", "host": "192.168.10.100", "speed": 0.2, "sdk_path": "sdk"},
             "camera": {"driver": "mecheye", "user_set": "123"}, "model": self.model}
        a.update(over)
        return a

    def site_json(self):
        with open(os.path.join(self.folder, "site.json"), encoding="utf-8") as f:
            return json.load(f)


class ConnectTests(SessionBase):
    def test_new_folder_starts_unconnected(self):
        snap = self.s.snapshot()
        self.assertEqual(snap["state"], "연결 안 됨")
        self.assertEqual(snap["steps"]["connect"], "열림")
        self.assertEqual(snap["steps"]["handeye"], "잠김")
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "site.json")))

    def test_connect_saves_and_opens_next(self):
        ok, msg = self.s.command("connect", self.connect_args())
        self.assertTrue(ok, msg)
        self.assertEqual(self.site_json()["robot"]["host"], "192.168.10.100")
        self.assertEqual(self.site_json()["gripper"], {"driver": "fake"})
        snap = self.s.snapshot()
        self.assertEqual(snap["state"], "준비")
        self.assertEqual(snap["steps"]["connect"], "저장됨")
        self.assertEqual(snap["steps"]["handeye"], "열림")
        self.assertIsNotNone(self.s.image("camera"))
        self.assertEqual(len(snap["frames"]), 7)

    def test_connect_rejects_fast_speed(self):
        a = self.connect_args()
        a["robot"]["speed"] = 0.3
        self.assertEqual(self.s.command("connect", a), (False, "속도 배율은 0.25 이하"))
        self.assertNotIn("robot", {k: v for k, v in self.site_json().items() if v})
        self.assertEqual(self.robots, [])

    def test_connect_failure_message(self):
        def fail(cfg, sim):
            raise ConnectionError("로봇이 이동 가능한 상태가 아닙니다: 서보(모터)가 꺼져 있습니다")
        self.s._connect = fail
        ok, msg = self.s.command("connect", self.connect_args())
        self.assertFalse(ok)
        self.assertIn("서보(모터)가 꺼져 있습니다", msg)
        self.assertEqual(self.s.snapshot()["state"], "연결 안 됨")

    def test_sim_connect_uses_board_camera(self):
        from trashsort.setup.board import SimSetupCamera
        s = SetupSession(os.path.join(self.tmp.name, "simsite"), sim=REPLAY)
        try:
            ok, msg = s.command("connect", self.connect_args())
            self.assertTrue(ok, msg)
            self.assertIsInstance(s.camera, SimSetupCamera)
        finally:
            s.close()

    def test_unknown_command(self):
        self.assertFalse(self.s.command("jump", {})[0])

    def test_estop_and_reset(self):
        self.s.command("connect", self.connect_args())
        self.assertTrue(self.s.estop()[0])
        self.assertEqual(self.s.snapshot()["state"], "긴급정지")
        self.assertGreaterEqual(self.robot.stop_calls, 1)
        self.assertTrue(self.s.reset()[0])
        self.assertEqual(self.s.snapshot()["state"], "준비")


class GripperSessionTests(SessionBase):
    IO = {"driver": "robot_io", "open_do": 0, "close_do": 1, "open_di": 0, "close_di": 1}

    def test_robot_io_gripper_saved_and_checked_by_buttons(self):
        ok, msg = self.s.command("connect", self.connect_args(gripper=dict(self.IO)))
        self.assertTrue(ok, msg)
        self.assertEqual(self.site_json()["gripper"]["driver"], "robot_io")
        self.assertEqual(self.s.snapshot()["gripper"]["state"], "모름")
        self.assertEqual(self.s.snapshot()["site"]["gripper"], self.IO)          # 화면 입력란을 채운다
        ok, msg = self.s.command("gripper_open", {})
        self.assertTrue(ok, msg)
        self.assertIn("열림 확인", msg)
        g = self.s.snapshot()["gripper"]
        self.assertEqual((g["state"], g["do"][:2], g["di"][:2]), ("열림", [1, 0], [1, 0]))
        ok, msg = self.s.command("gripper_close", {})
        self.assertTrue(ok, msg)
        self.assertEqual(self.s.snapshot()["gripper"]["state"], "닫힘")

    def test_connect_saves_virtual_flag(self):
        ok, msg = self.s.command("connect", self.connect_args(gripper=dict(self.IO, virtual=True)))
        self.assertTrue(ok, msg)
        self.assertIs(self.site_json()["gripper"]["virtual"], True)

    def test_connect_refuses_virtual_with_fake_on_real(self):
        s = SetupSession(os.path.join(self.tmp.name, "realsite"), sim=None,
                         connect=lambda cfg, sim: self.fail("검사 전에 연결하면 안 됨"))
        self.addCleanup(s.close)
        ok, msg = s.command("connect", self.connect_args(gripper={"driver": "fake", "virtual": True}))
        self.assertFalse(ok)
        self.assertIn("로봇 I/O", msg)
        import json
        path = os.path.join(self.tmp.name, "realsite", "site.json")
        saved = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        self.assertNotIn("virtual", saved.get("gripper", {}))      # 거절한 설정은 저장되지 않는다

    def test_gripper_buttons_need_connection(self):
        ok, msg = self.s.command("gripper_open", {})
        self.assertFalse(ok)
        self.assertIn("연결", msg)

    def test_bad_io_numbers_refuse_connect(self):
        ok, msg = self.s.command("connect", self.connect_args(gripper=dict(self.IO, close_do=0)))
        self.assertFalse(ok)
        self.assertIn("DO", msg)
        self.assertEqual(self.s.snapshot()["state"], "연결 안 됨")

    def test_gripper_failure_closes_robot_and_reports(self):
        def bad(cfg, sim):
            raise ConnectionError("로봇 I/O 연결 실패(192.168.10.100:20001)")
        self.s._make_gripper = bad
        ok, msg = self.s.command("connect", self.connect_args(gripper=dict(self.IO)))
        self.assertFalse(ok)
        self.assertIn("I/O", msg)
        self.assertIsNone(self.s.robot)
        self.assertEqual(self.s.snapshot()["state"], "연결 안 됨")

    def test_lamp_check_failure_is_reported(self):
        self.s.command("connect", self.connect_args(gripper=dict(self.IO, timeout=0.1)))
        self.s.gripper.io.set_do = lambda n, on: None              # PLC 응답 없음
        ok, msg = self.s.command("gripper_open", {})
        self.assertFalse(ok)
        self.assertIn("확인 실패", msg)
        self.assertEqual(self.s.snapshot()["state"], "준비")

    def test_changing_gripper_keeps_later_steps(self):
        self.s.command("connect", self.connect_args())
        self.s.st["saved"]["handeye"] = "2026-11-27T10:00:00"
        self.s.command("connect", self.connect_args(gripper=dict(self.IO)))
        self.assertEqual(self.s.snapshot()["steps"]["handeye"], "저장됨")
        self.assertEqual(self.site_json()["gripper"]["driver"], "robot_io")

    def test_fake_gripper_snapshot(self):
        self.s.command("connect", self.connect_args())
        self.assertEqual(self.s.snapshot()["gripper"]["driver"], "fake")
        ok, msg = self.s.command("gripper_open", {})
        self.assertTrue(ok, msg)
        self.assertIn("가짜", msg)


class JogSessionTests(SessionBase):
    def setUp(self):
        super().setUp()
        ok, msg = self.s.command("connect", self.connect_args())
        assert ok, msg

    def idle(self, timeout=10.0):
        return wait_for(lambda: self.s.snapshot()["state"] != "실행", timeout)

    def test_jog_moves_one_step(self):
        z0 = self.robot.state().position[2]
        ok, msg = self.s.command("jog", {"kind": "linear", "axis": "z", "step": 10})
        self.assertTrue(ok, msg)
        self.assertTrue(self.idle())
        self.assertAlmostEqual(self.robot.state().position[2], z0 + 10.0, delta=0.5)
        self.assertEqual(len(self.robot.moves), 1)
        self.assertEqual(self.s.snapshot()["state"], "준비")

    def test_joint_jog(self):
        q0 = self.robot.state().joint[5]
        self.assertTrue(self.s.command("jog", {"kind": "joint", "axis": 5, "step": 5})[0])
        self.assertTrue(self.idle())
        self.assertAlmostEqual(self.robot.state().joint[5], q0 + 5.0, delta=0.3)

    def test_jog_rejects_unknown_step(self):
        ok, _ = self.s.command("jog", {"kind": "linear", "axis": "x", "step": 7})
        self.assertFalse(ok)
        self.assertEqual(self.robot.moves, [])

    def test_jog_refused_while_moving(self):
        self.assertTrue(self.s.command("jog", {"kind": "linear", "axis": "z", "step": 10})[0])
        ok, msg = self.s.command("jog", {"kind": "linear", "axis": "z", "step": 10})
        self.assertFalse(ok)
        self.assertIn("이동 중", msg)
        self.assertTrue(self.idle())
        self.assertEqual(len(self.robot.moves), 1)

    def test_blocked_jog_sends_nothing(self):
        self.robot.place([300.0, -100.0, 85.0], [180.0, 0.0, -110.65])
        ok, msg = self.s.command("jog", {"kind": "linear", "axis": "z", "step": -10})
        self.assertFalse(ok)
        self.assertIn("바닥", msg)
        self.assertEqual(self.robot.moves, [])

    def test_estop_latches_jog(self):
        self.s.estop()
        self.assertFalse(self.s.command("jog", {"kind": "linear", "axis": "z", "step": 1})[0])
        self.s.reset()
        self.assertTrue(self.s.command("jog", {"kind": "linear", "axis": "z", "step": 1})[0])
        self.assertTrue(self.idle())

    def test_watchdog_pause_stops_motion(self):
        self.robot.move_time = 2.0
        self.assertTrue(self.s.command("jog", {"kind": "linear", "axis": "z", "step": 50})[0])
        time.sleep(0.3)
        self.assertTrue(self.s.pause("화면 연결 끊김")[0])
        self.assertTrue(self.idle(5.0))
        snap = self.s.snapshot()
        self.assertGreaterEqual(self.robot.stop_calls, 1)
        self.assertEqual(snap["state"], "준비")
        self.assertEqual(snap["reason"], "화면 연결 끊김")

    def test_estop_during_joint_jog_is_quick(self):
        self.robot.move_time = 3.0
        self.assertTrue(self.s.command("jog", {"kind": "joint", "axis": 5, "step": 5})[0])
        time.sleep(0.2)
        t0 = time.monotonic()
        self.s.estop()
        self.assertTrue(self.idle(5.0))
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertEqual(self.s.snapshot()["state"], "긴급정지")


class HandEyeSessionTests(SessionBase):
    move_time = 0.0

    def setUp(self):
        self.robots = []
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.join(self.tmp.name, "newsite")
        self.model = os.path.join(self.tmp.name, "best.pt")
        open(self.model, "w").close()
        self.s = SetupSession(self.folder, sim=REPLAY)     # 기본 연결: SimRobot + 합성 보정판 카메라
        self.s.settle = 0.0
        ok, msg = self.s.command("connect", self.connect_args())
        assert ok, msg
        self.s.robot.move_time = self.move_time

    @property
    def robot(self):
        return self.s.robot

    def idle(self, timeout=60.0):
        return wait_for(lambda: self.s.snapshot()["state"] != "실행", timeout)

    def test_preview_counts_corners(self):
        ok, msg = self.s.command("board_preview", {"six_mm": 145.5})
        self.assertTrue(ok, msg)
        self.assertIn("코너", msg)
        self.assertIsNotNone(self.s.image("preview"))
        self.assertFalse(self.s.camera.board_on)

    def test_start_refused_without_board(self):
        self.s.camera.set_board = lambda on: None          # 보정판이 안 보이는 현장
        ok, msg = self.s.command("handeye_start", {"six_mm": 145.5})
        self.assertFalse(ok)
        self.assertIn("코너", msg)
        self.assertEqual(self.robot.moves, [])

    def test_collect_then_save(self):
        ok, msg = self.s.command("handeye_start", {"six_mm": 145.5})
        self.assertTrue(ok, msg)
        self.assertTrue(self.idle())
        he = self.s.snapshot()["handeye"]
        self.assertTrue(he["result"]["passed"], he)
        self.assertEqual(he["done"], he["total"])
        self.assertFalse(self.s.camera.board_on)
        ok, msg = self.s.command("handeye_save", {})
        self.assertTrue(ok, msg)
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "hand_eye.json")))
        site = self.site_json()
        self.assertEqual(site["camera"]["mount"], "wrist+")
        self.assertEqual(site["camera"]["hand_eye"], "hand_eye.json")
        self.assertEqual(self.s.snapshot()["steps"]["handeye"], "저장됨")
        self.assertIsNotNone(self.s.snapshot()["camera"])

    def test_jog_refused_during_collection(self):
        self.robot.move_time = 0.2
        self.assertTrue(self.s.command("handeye_start", {"six_mm": 145.5})[0])
        ok, msg = self.s.command("jog", {"kind": "linear", "axis": "z", "step": 1})
        self.assertFalse(ok)
        self.assertIn("이동 중", msg)
        self.s.estop()
        self.assertTrue(self.idle(10.0))

    def test_warning_mid_collection_aborts_without_result(self):
        r = self.robot
        r.on_move = lambda i, target: r.set_warning("연결 경고: 상태가 늦게 옵니다") if i == 4 else None
        self.assertTrue(self.s.command("handeye_start", {"six_mm": 145.5})[0])
        self.assertTrue(self.idle())
        snap = self.s.snapshot()
        self.assertEqual(snap["state"], "준비")
        self.assertIn("연결 경고", snap["reason"])
        self.assertIsNone(snap["handeye"]["result"])
        self.assertFalse(self.s.command("handeye_save", {})[0])
        self.assertFalse(os.path.isfile(os.path.join(self.folder, "hand_eye.json")))


class TeachSessionTests(SessionBase):
    """손눈 보정까지 끝난 현장(데모 보정 파일)에서 시작."""
    move_time = 0.0

    def setUp(self):
        import shutil
        from trashsort.setup import state as st_mod
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.join(self.tmp.name, "newsite")
        os.makedirs(self.folder)
        self.model = os.path.join(self.tmp.name, "best.pt")
        open(self.model, "w").close()
        shutil.copy(os.path.join(REPO, "sites", "demo", "hand_eye.json"), self.folder)
        with open(os.path.join(self.folder, "site.json"), "w", encoding="utf-8") as f:
            a = self.connect_args()
            json.dump({"site": a["site"], "robot": a["robot"], "gripper": {"driver": "fake"}, "model": a["model"],
                       "camera": dict(a["camera"], mount="wrist+", hand_eye="hand_eye.json")}, f)
        st = st_mod.mark_saved(st_mod.mark_saved(st_mod.load_state(self.folder), "connect", "t"), "handeye", "t")
        st_mod.save_state(self.folder, st)
        self.robots = []

        def connect(cfg, sim):
            r = SimRobot(HCR3A_MODEL, move_time=self.move_time)
            self.robots.append(r)
            return r, ReplayCamera(REPLAY)
        self.s = SetupSession(self.folder, sim=REPLAY, connect=connect)
        ok, msg = self.s.command("connect", self.connect_args())
        assert ok, msg

    def idle(self, timeout=30.0):
        return wait_for(lambda: self.s.snapshot()["state"] != "실행", timeout)

    def test_reconnect_same_settings_keeps_later_steps(self):
        self.assertEqual(self.s.snapshot()["steps"]["handeye"], "저장됨")
        a = self.connect_args()
        a["robot"]["host"] = "192.168.10.101"
        self.assertTrue(self.s.command("connect", a)[0])
        self.assertEqual(self.s.snapshot()["steps"]["handeye"], "다시 확인 필요")

    def test_set_home_saves_joint(self):
        ok, msg = self.s.command("set_home", {})
        self.assertTrue(ok, msg)
        home = self.site_json()["home"]
        self.assertEqual(len(home["joint"]), 6)
        self.assertEqual(self.s.snapshot()["steps"]["bins"], "열림")

    def teach_bins(self):
        from trashsort.core import cell, vision
        c = cell.PickConfig(tip_offset=vision.TIP_OFFSET)
        home = self.robot.state()
        for cls, p in (("can", [240.0, -360.0, 135.0]), ("paper_cup", [80.0, -280.0, 135.0]),
                       ("plastic_bottle", [548.4, -41.4, 135.0])):
            pos, ori = vision.pointing_pose(p, c.tool_len, -110.65, c.tip_offset)
            self.robot.place(pos, ori)
            ok, msg = self.s.command("teach_bin", {"cls": cls})
            self.assertTrue(ok, msg)
            np.testing.assert_allclose(self.site_json()["bins"][cls]["point"], p, atol=0.05)
        self.robot.place(home.position, home.orientation)

    def test_teach_bin_and_dims_complete_step(self):
        self.s.command("set_home", {})
        self.teach_bins()
        self.assertNotEqual(self.s.snapshot()["steps"]["bins"], "저장됨")
        self.assertTrue(self.s.command("bin_dims", {"bin_size": 164, "bin_h": 100})[0])
        self.assertEqual(self.s.snapshot()["steps"]["bins"], "저장됨")

    def test_teach_bin_refused_when_unreachable(self):
        from unittest import mock
        from trashsort.setup import teach
        self.s.command("set_home", {})
        with mock.patch.object(teach, "bin_problems", lambda *a, **k: ["닿지 않음"]):
            self.assertEqual(self.s.command("teach_bin", {"cls": "can"}), (False, "닿지 않음"))
        self.assertNotIn("can", self.site_json().get("bins", {}))

    def test_workspace_photo_requires_home(self):
        self.s.command("set_home", {})
        self.teach_bins()
        self.s.command("bin_dims", {"bin_size": 164, "bin_h": 100})
        p = list(self.robot.state().position)
        self.robot.place([p[0] + 50.0, p[1], p[2]])
        self.assertEqual(self.s.command("workspace_photo", {}), (False, "먼저 홈으로 옮기세요"))

    def test_go_home_then_workspace(self):
        self.s.command("set_home", {})
        self.teach_bins()
        self.s.command("bin_dims", {"bin_size": 164, "bin_h": 100})
        p = list(self.robot.state().position)
        self.robot.place([p[0] + 50.0, p[1], p[2]])
        self.assertTrue(self.s.command("go_home", {})[0])
        self.assertTrue(self.idle())
        ok, msg = self.s.command("workspace_photo", {})
        self.assertTrue(ok, msg)
        self.assertIn("작업대", msg)
        self.assertIsNotNone(self.s.image("workspace"))


class VerifySessionTests(SessionBase):
    """1–5단계가 끝난 현장(데모 설정·보정)에서 6단계 확인."""
    move_time = 0.0

    def setUp(self):
        import shutil
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.join(self.tmp.name, "demo_copy")
        os.makedirs(self.folder)
        self.model = os.path.join(self.tmp.name, "best.pt")
        open(self.model, "w").close()
        shutil.copy(os.path.join(REPO, "sites", "demo", "hand_eye.json"), self.folder)
        with open(os.path.join(REPO, "sites", "demo", "site.json"), encoding="utf-8") as f:
            site = json.load(f)
        site["model"] = self.model
        with open(os.path.join(self.folder, "site.json"), "w", encoding="utf-8") as f:
            json.dump(site, f)
        self.site = site
        self.s = SetupSession(self.folder, sim=REPLAY)      # 합성 보정판 카메라
        self.s.settle = 0.0
        cam = {k: v for k, v in site["camera"].items() if k not in ("mount", "hand_eye")}
        ok, msg = self.s.command("connect", {"site": site["site"], "robot": site["robot"], "camera": cam,
                                             "model": self.model})
        assert ok, msg
        self.s.robot.move_time = 0.0

    @property
    def robot(self):
        return self.s.robot

    def idle(self, timeout=60.0):
        return wait_for(lambda: self.s.snapshot()["state"] != "실행", timeout)

    def test_verify_open_after_steps_1_to_5(self):
        self.assertEqual(self.s.snapshot()["steps"]["verify"], "열림")

    def test_verify_b_points_and_records(self):
        ok, msg = self.s.command("verify_b_start", {"six_mm": 145.5})
        self.assertTrue(ok, msg)
        self.assertTrue(self.idle())
        self.assertEqual(self.s.snapshot()["state"], "준비", self.s.snapshot()["reason"])
        truth = json.load(open(os.path.join(REPLAY, "sim_truth.json"), encoding="utf-8"))
        from trashsort.setup import teach
        s = self.robot.state()
        tip = teach.tool_tip(s.position, s.orientation, self.s.c)
        o = np.array(truth["board_T"])[:3, 3]
        self.assertLess(np.linalg.norm(tip[:2] - o[:2]), 1.5)
        self.assertAlmostEqual(tip[2], o[2] + 50.0, delta=1.5)
        self.assertTrue(self.s.command("verify_b", {"error_mm": 1.0})[0])
        self.assertEqual(self.s.snapshot()["verify"]["b_mm"], 1.0)

    def test_verify_b_refused_without_board(self):
        self.s.camera.set_board = lambda on: None
        ok, msg = self.s.command("verify_b_start", {"six_mm": 145.5})
        self.assertFalse(ok)
        self.assertIn("보정판", msg)
        self.assertEqual(self.robot.moves, [])

    def test_verify_c_rejected_bin_recorded(self):
        self.robot.fail_next("move_linear 거부: singular point")
        ok, msg = self.s.command("verify_c_start", {})
        self.assertTrue(ok, msg)
        self.assertTrue(self.idle(120.0))
        c = self.s.snapshot()["verify"]["c"]
        self.assertTrue(c["can"].startswith("거부"), c)
        self.assertEqual(c["paper_cup"], "도착")
        self.assertEqual(c["plastic_bottle"], "도착")
        self.assertLess(np.linalg.norm(np.array(self.robot.state().position) - self.site["home"]["position"]), 2.0)

    def test_redoing_earlier_step_clears_check_results(self):
        self.s._verify["a"] = "맞음"
        self.assertTrue(self.s.command("verify_b", {"error_mm": 1.0})[0])
        self.assertTrue(self.s.command("set_home", {})[0])          # 앞 단계를 다시 저장
        v = self.s.snapshot()["verify"]
        self.assertIsNone(v["a"])
        self.assertIsNone(v["b_mm"])

    def test_check_a_needs_photo_first(self):
        ok, msg = self.s.command("verify_a", {"ok": True})
        self.assertFalse(ok)
        self.assertIn("사진", msg)
        self.assertIsNone(self.s.snapshot()["verify"]["a"])

    def test_all_checks_write_report(self):
        from trashsort.setup import report
        self.s._verify["summary"] = {"can": 1}               # a는 인식 모델이 필요 — 분석 결과가 있는 것으로
        self.assertTrue(self.s.command("verify_a", {"ok": True})[0])
        self.assertTrue(self.s.command("verify_b", {"error_mm": 1.0})[0])
        self.assertTrue(self.s.command("verify_c_start", {})[0])
        self.assertTrue(self.idle(120.0))
        r = report.read(self.folder)
        self.assertIsNotNone(r)
        self.assertTrue(r["passed"], r["reasons"])
        self.assertEqual(self.s.snapshot()["steps"]["verify"], "저장됨")
        self.assertIsNone(report.run_warning(self.folder))


class DraftSessionTests(SessionBase):
    """배치 검토 초안 폴더에서 현장 설정."""
    move_time = 0.0

    def setUp(self):
        import shutil
        from trashsort.plan import layout
        from trashsort.plan.session import PlanSession
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.join(self.tmp.name, "drafted")
        ok, msg = PlanSession(layout.demo()).command("save", {"folder": self.folder})
        assert ok, msg
        self.model = os.path.join(self.tmp.name, "best.pt")
        open(self.model, "w").close()
        self.robots = []

        def connect(cfg, sim):
            r = SimRobot(HCR3A_MODEL, move_time=0.0)
            self.robots.append(r)
            return r, ReplayCamera(REPLAY)
        self.s = SetupSession(self.folder, sim=REPLAY, connect=connect)
        ok, msg = self.s.command("connect", self.connect_args())
        assert ok, msg
        shutil.copy(os.path.join(REPO, "sites", "demo", "hand_eye.json"), self.folder)
        self.s.cfg.camera.update(mount="wrist+", hand_eye="hand_eye.json")
        self.s.mount = self.s._load_mount()
        self.s._save("handeye")

    def test_draft_steps_shown(self):
        steps = self.s.snapshot()["steps"]
        self.assertEqual(steps["home"], "초안")
        self.assertEqual(steps["bins"], "잠김")
        self.assertEqual(len(self.s.snapshot()["bins"]), 3)        # 초안의 통 자리를 3D에 안내

    def test_draft_bins_need_teaching(self):
        from trashsort.core import cell, vision
        self.assertTrue(self.s.command("set_home", {})[0])
        self.assertEqual(self.s.snapshot()["steps"]["bins"], "초안")
        c = cell.PickConfig(tip_offset=vision.TIP_OFFSET)
        home = self.robot.state()
        taught = []
        for cls, b in json.load(open(os.path.join(self.folder, "site.json"), encoding="utf-8"))["bins"].items():
            pos, ori = vision.pointing_pose(b["point"], c.tool_len, b["rz"], c.tip_offset)
            self.robot.place(pos, ori)
            self.assertTrue(self.s.command("teach_bin", {"cls": cls})[0])
            taught.append(cls)
            self.assertTrue(self.s.command("bin_dims", {"bin_size": 164, "bin_h": 100})[0])
            want = "저장됨" if len(taught) == 3 else "초안"
            self.assertEqual(self.s.snapshot()["steps"]["bins"], want, taught)
        self.robot.place(home.position, home.orientation)


if __name__ == "__main__":
    unittest.main()
