"""설정 화면 서버: setup.html, /setup/cmd, 긴급정지는 요청 스레드에서 바로."""
import json
import threading
import unittest
import urllib.request

from trashsort.app import server


class FakeSession:
    def __init__(self):
        self.calls = []

    def command(self, name, args):
        self.calls.append((name, args, threading.current_thread().name))
        return True, name

    def estop(self):
        self.calls.append(("estop", {}, threading.current_thread().name))
        return True, "긴급정지"

    def pause(self, reason="사람이 정지"):
        return True, reason

    def snapshot(self):
        return {"state": "준비", "steps": {}}

    def image(self, name):
        return b"\xff\xd8jpeg" if name == "camera" else None


class SetupServerTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.httpd, self.app = server.make_server(self.session, port=0, watchdog_sec=0.3, page="setup.html")
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.app.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):
        req = urllib.request.Request(self.base + "/setup/cmd", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def test_setup_page_served(self):
        with urllib.request.urlopen(self.base + "/", timeout=5) as r:
            self.assertIn("현장 설정", r.read().decode("utf-8"))

    def test_setup_cmd_routes(self):
        self.assertEqual(self.post({"cmd": "connect", "args": {"site": "x"}}), {"ok": True, "message": "connect"})
        self.assertEqual(self.session.calls[0][:2], ("connect", {"site": "x"}))

    def test_estop_answered_in_request_thread(self):
        self.assertTrue(self.post({"cmd": "estop"})["ok"])
        self.assertEqual(self.session.calls[0][0], "estop")
        self.assertNotEqual(self.session.calls[0][2], threading.main_thread().name)

    def test_any_image_name(self):
        with urllib.request.urlopen(self.base + "/img/camera.jpg", timeout=5) as r:
            self.assertEqual(r.headers["Content-Type"], "image/jpeg")

    def test_plan_cmd_route(self):
        req = urllib.request.Request(self.base + "/plan/cmd", data=json.dumps({"cmd": "review", "args": {"a": 1}}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            self.assertEqual(json.loads(r.read()), {"ok": True, "message": "review"})
        self.assertEqual(self.session.calls[-1][:2], ("review", {"a": 1}))

    def test_setup_args_parse(self):
        a = server.parse_setup_args(["--site", "sites/new", "--sim", "sites/demo/replay"])
        self.assertEqual((a.site, a.sim, a.port), ("sites/new", "sites/demo/replay", 8765))


if __name__ == "__main__":
    unittest.main()
