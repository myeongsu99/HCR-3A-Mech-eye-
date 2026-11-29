"""로컬 HTTP 서버: 화면 파일, 상태 흐름(SSE), 버튼 명령, 화면 연결 감시. 가짜 Runner로 시험."""
import json
import struct
import threading
import time
import unittest
import urllib.error
import urllib.request

from trashsort.app import server


class FakeRunner:
    def __init__(self, state="준비"):
        self.state = state
        self.calls = []

    def _rec(self, name):
        self.calls.append((name, threading.current_thread().name))
        return True, name

    def start(self): return self._rec("start")
    def pause(self, reason="사람이 정지"): return self._rec(f"pause:{reason}")
    def resume(self): return self._rec("resume")
    def go_home(self): return self._rec("home")
    def estop(self): return self._rec("estop")
    def reset(self): return self._rec("reset")

    def snapshot(self):
        return {"state": self.state, "reason": "", "log": []}

    def image(self, name):
        return b"\xff\xd8jpeg" if name == "home" else None


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.runner = FakeRunner()
        self.httpd, self.app = server.make_server(self.runner, port=0, watchdog_sec=0.3)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.app.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):
        req = urllib.request.Request(self.base + "/cmd", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def test_index_served(self):
        with urllib.request.urlopen(self.base + "/", timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertIn("text/html", r.headers["Content-Type"])

    def test_events_stream_json(self):
        with urllib.request.urlopen(self.base + "/events", timeout=5) as r:
            self.assertIn("text/event-stream", r.headers["Content-Type"])
            line = r.readline().decode()
            self.assertTrue(line.startswith("data: "), line)
            self.assertEqual(json.loads(line[6:])["state"], "준비")

    def test_cmd_routes_and_returns_ok(self):
        for cmd, name in (("start", "start"), ("pause", "pause:사람이 정지"), ("resume", "resume"),
                          ("home", "home"), ("reset", "reset")):
            self.assertEqual(self.post({"cmd": cmd}), {"ok": True, "message": name})
        self.assertEqual([c for c, _ in self.runner.calls],
                         ["start", "pause:사람이 정지", "resume", "home", "reset"])

    def test_estop_bypasses_queue(self):
        """긴급정지는 요청을 받은 스레드에서 바로 runner.estop() — 응답이 오기 전에 이미 불렸어야 한다."""
        self.assertTrue(self.post({"cmd": "estop"})["ok"])
        self.assertEqual(self.runner.calls[0][0], "estop")
        self.assertNotEqual(self.runner.calls[0][1], threading.main_thread().name)

    def test_no_client_pauses_running(self):
        self.runner.state = "실행"
        time.sleep(1.0)
        self.assertIn("pause:화면 연결 끊김", [c for c, _ in self.runner.calls])

    def test_connected_client_keeps_running(self):
        with urllib.request.urlopen(self.base + "/events", timeout=5) as r:
            r.readline()                                    # 화면이 먼저 붙은 뒤 실행
            self.runner.state = "실행"
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.0:
                r.readline()
            self.assertNotIn("pause:화면 연결 끊김", [c for c, _ in self.runner.calls])

    def test_unknown_cmd_400(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.post({"cmd": "jump"})
        self.assertEqual(cm.exception.code, 400)

    def test_cloud_endpoint_404_then_bytes(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(self.base + "/cloud.bin", timeout=5)
        self.assertEqual(cm.exception.code, 404)
        self.runner.cloud = lambda: struct.pack("<I", 1) + bytes(15)
        with urllib.request.urlopen(self.base + "/cloud.bin", timeout=5) as r:
            self.assertEqual(r.headers["Content-Type"], "application/octet-stream")
            self.assertEqual(len(r.read()), 19)

    def test_image_and_missing_image(self):
        with urllib.request.urlopen(self.base + "/img/home.jpg", timeout=5) as r:
            self.assertEqual(r.headers["Content-Type"], "image/jpeg")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(self.base + "/img/check.jpg", timeout=5)
        self.assertEqual(cm.exception.code, 404)

    def test_server_serves_models(self):
        for path in ("/static/models/hcr3a/link0.stl", "/static/models/nano-gl/camera.stl", "/static/app.js"):
            with urllib.request.urlopen(self.base + path, timeout=5) as r:
                self.assertEqual(r.status, 200, path)

    def test_static_path_traversal_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(self.base + "/static/../server.py", timeout=5)
        self.assertEqual(cm.exception.code, 404)


if __name__ == "__main__":
    unittest.main()


class BuildTests(unittest.TestCase):
    def test_robot_closed_when_camera_fails(self):
        """로봇에 연결한 뒤 카메라 연결이 실패하면 로봇 연결을 닫고 오류를 낸다(연결이 남아 프로그램이 안 끝나지 않게)."""
        import os
        from unittest import mock
        from trashsort.drivers import registry
        closed = []
        robot = type("R", (), {"close": lambda self: closed.append(True), "set_speed": lambda self, f: None})()
        site = os.path.join(os.path.dirname(__file__), "..", "sites", "demo")
        args = server.parse_args(["--site", site])
        from trashsort import config
        real_load = config.load_site
        with mock.patch.object(registry, "make_robot", return_value=robot), \
                mock.patch.object(registry, "make_camera", side_effect=ConnectionError("카메라를 찾지 못했습니다")), \
                mock.patch.object(config, "load_site", lambda p, check_files=True: real_load(p, check_files=False)):
            with self.assertRaises(ConnectionError):
                server.build(args)
        self.assertEqual(closed, [True])

    def test_main_prints_run_warning(self):
        """보고서가 없는 현장으로 운영을 켜면 경고 한 줄이 러너 기록에 남는다."""
        import os
        from unittest import mock
        from trashsort.drivers import registry
        from trashsort.drivers.hcr3a import HCR3A_MODEL
        from trashsort.drivers.gripper import FakeGripper
        from trashsort.drivers.sim import ReplayCamera, SimRobot
        from trashsort import config
        site = os.path.join(os.path.dirname(__file__), "..", "sites", "demo")
        replay = os.path.join(site, "replay")
        args = server.parse_args(["--site", site])
        real_load = config.load_site
        with mock.patch.object(registry, "make_robot", return_value=SimRobot(HCR3A_MODEL)), \
                mock.patch.object(registry, "make_camera", return_value=ReplayCamera(replay)), \
                mock.patch.object(registry, "make_gripper", return_value=FakeGripper()), \
                mock.patch.object(config, "load_site", lambda p, check_files=True: real_load(p, check_files=False)):
            rn, _ = server.build(args)
        self.assertTrue(any("설정 보고서가 없습니다" in line for line in rn.snapshot()["log"]), rn.snapshot()["log"])

    def test_sim_build_with_robot_io_gripper_uses_simulated_plc(self):
        """gripper.driver = robot_io인 현장을 --sim으로 켜면 PLC 흉내 그리퍼를 쓰고, 끝낼 때 닫을 목록에 I/O가 들어간다."""
        import json
        import os
        import shutil
        import tempfile
        from unittest import mock
        from trashsort import config
        from trashsort.drivers.gripper import IoGripper
        from trashsort.drivers.sim import SimPlcIo
        demo = os.path.join(os.path.dirname(__file__), "..", "sites", "demo")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with open(os.path.join(demo, "site.json"), encoding="utf-8") as f:
            raw = json.load(f)
        raw["gripper"] = {"driver": "robot_io"}
        for name in ("hand_eye", "mount"):
            if name in raw["camera"]:
                raw["camera"][name] = os.path.abspath(os.path.join(demo, raw["camera"][name]))
        raw["model"] = os.path.abspath(os.path.join(demo, raw["model"]))
        with open(os.path.join(tmp, "site.json"), "w", encoding="utf-8") as f:
            json.dump(raw, f)
        real_load = config.load_site
        with mock.patch.object(config, "load_site", lambda p, check_files=True: real_load(p, check_files=False)):
            rn, closers = server.build(server.parse_args(["--site", tmp, "--sim", os.path.join(demo, "replay")]))
        try:
            self.assertIsInstance(rn.cell.gripper, IoGripper)
            self.assertIn(rn.cell.gripper.io, closers)
            self.assertIsInstance(rn.cell.gripper.io, SimPlcIo)
        finally:
            for c in closers:
                c.close()

    def _temp_site(self, gripper):
        import json
        import os
        import shutil
        import tempfile
        demo = os.path.join(os.path.dirname(__file__), "..", "sites", "demo")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with open(os.path.join(demo, "site.json"), encoding="utf-8") as f:
            raw = json.load(f)
        raw["gripper"] = gripper
        for name in ("hand_eye", "mount"):
            if name in raw["camera"]:
                raw["camera"][name] = os.path.abspath(os.path.join(demo, raw["camera"][name]))
        raw["model"] = os.path.abspath(os.path.join(demo, raw["model"]))
        with open(os.path.join(tmp, "site.json"), "w", encoding="utf-8") as f:
            json.dump(raw, f)
        return tmp, os.path.join(demo, "replay")

    def test_sim_build_with_virtual_gripper_goes_down(self):
        """gripper.virtual = true인 현장을 --sim으로 켜면 잡는 높이까지(air 0), 가상 그리퍼가 PLC 흉내 그리퍼를 감싼다."""
        from unittest import mock
        from trashsort import config
        from trashsort.drivers.sim import SimPlcIo
        tmp, replay = self._temp_site({"driver": "robot_io", "virtual": True})
        real_load = config.load_site
        with mock.patch.object(config, "load_site", lambda p, check_files=True: real_load(p, check_files=False)):
            rn, closers = server.build(server.parse_args(["--site", tmp, "--sim", replay]))
        try:
            self.assertEqual(rn.cell.c.air, 0.0)
            self.assertTrue(rn.cell.virtual)
            self.assertTrue(getattr(rn.cell.gripper, "virtual", False))
            self.assertIsInstance(rn.cell.gripper.io, SimPlcIo)
            self.assertIn(rn.cell.gripper.io, closers)
        finally:
            for c in closers:
                c.close()

    def test_real_build_virtual_with_fake_refuses(self):
        """실물 + 가상 그리퍼 + fake 그리퍼: 켜지 않고, 이미 연 로봇·카메라를 닫는다."""
        from unittest import mock
        from trashsort import config
        from trashsort.config import ConfigError
        from trashsort.drivers import registry
        closed = []
        robot = type("R", (), {"close": lambda self: closed.append("robot"), "set_speed": lambda self, f: None})()
        cam = type("C", (), {"close": lambda self: closed.append("camera")})()
        tmp, _ = self._temp_site({"driver": "fake", "virtual": True})
        real_load = config.load_site
        with mock.patch.object(registry, "make_robot", return_value=robot), \
                mock.patch.object(registry, "make_camera", return_value=cam), \
                mock.patch.object(config, "load_site", lambda p, check_files=True: real_load(p, check_files=False)):
            with self.assertRaises(ConfigError) as ctx:
                server.build(server.parse_args(["--site", tmp]))
        self.assertIn("로봇 I/O", str(ctx.exception))
        self.assertEqual(sorted(closed), ["camera", "robot"])

    def test_robot_and_camera_closed_when_gripper_fails(self):
        """그리퍼(로봇 I/O) 연결이 실패하면 이미 연 로봇·카메라를 닫는다."""
        import os
        from unittest import mock
        from trashsort import config
        from trashsort.drivers import registry
        closed = []
        robot = type("R", (), {"close": lambda self: closed.append("robot"), "set_speed": lambda self, f: None})()
        cam = type("C", (), {"close": lambda self: closed.append("camera")})()
        site = os.path.join(os.path.dirname(__file__), "..", "sites", "demo")
        real_load = config.load_site
        with mock.patch.object(registry, "make_robot", return_value=robot),                 mock.patch.object(registry, "make_camera", return_value=cam),                 mock.patch.object(registry, "make_gripper", side_effect=ConnectionError("로봇 I/O 연결 실패")),                 mock.patch.object(config, "load_site", lambda p, check_files=True: real_load(p, check_files=False)):
            with self.assertRaises(ConnectionError):
                server.build(server.parse_args(["--site", site]))
        self.assertEqual(sorted(closed), ["camera", "robot"])
