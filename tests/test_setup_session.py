"""현장 설정 세션: 장비 연결·단계 저장·명령. 시뮬레이터 로봇과 재생 카메라를 주입해 시험."""
import json
import os
import tempfile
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

    def test_unknown_command(self):
        self.assertFalse(self.s.command("jump", {})[0])

    def test_estop_and_reset(self):
        self.s.command("connect", self.connect_args())
        self.assertTrue(self.s.estop()[0])
        self.assertEqual(self.s.snapshot()["state"], "긴급정지")
        self.assertGreaterEqual(self.robot.stop_calls, 1)
        self.assertTrue(self.s.reset()[0])
        self.assertEqual(self.s.snapshot()["state"], "준비")


if __name__ == "__main__":
    unittest.main()
