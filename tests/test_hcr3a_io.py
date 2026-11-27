"""로봇 I/O 연결(HCR3AIo): 가짜 게이트웨이(127.0.0.1)와 주고받는다."""
import json
import os
import socket
import tempfile
import threading
import time
import unittest

from trashsort.drivers.hcr3a_io import HCR3AIo, IoError, encode


class FakeGateway:
    """게이트웨이 흉내: JSON 한 줄 요청 → ACK, monitoring_on이면 MON을 주기적으로 보낸다."""

    def __init__(self, di=None, fail_set=False, send_mon=True, mon_key="monitor"):
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.di = list(di if di is not None else [0] * 16)
        self.do = [0] * 16
        self.fail_set = fail_set
        self.send_mon = send_mon
        self.mon_key = mon_key
        self.requests = []
        self.conn = None
        self._mon = False
        self._stop = False
        threading.Thread(target=self._serve, daemon=True).start()

    def _send(self, obj):
        try:
            self.conn.sendall((json.dumps(obj) + "\n").encode())
        except OSError:
            pass

    def _serve(self):
        self.conn, _ = self.srv.accept()
        threading.Thread(target=self._mon_loop, daemon=True).start()
        buf = b""
        while not self._stop:
            try:
                data = self.conn.recv(4096)
            except OSError:
                return
            if not data:
                return
            buf += data
            *lines, buf = buf.split(b"\n")
            for line in lines:
                req = json.loads(line)
                self.requests.append(req)
                cmd, p = req["command"], req.get("param", {})
                ok = True
                if cmd == "monitoring_on":
                    self._mon = True
                elif cmd == "monitoring_off":
                    self._mon = False
                elif cmd == "set_io_digital":
                    ok = not self.fail_set
                    if ok:
                        self.do[p["io_number"]] = p["value"]
                self._send({"type": "ACK", "isSuccess": ok, "message": "SUCCESS_SET" if ok else "FAIL_SET",
                            "detail": {}, "request": line.decode()})

    def _mon_loop(self):
        while not self._stop:
            if self._mon and self.send_mon:
                self._send({"type": "MON", "message": "SUCCESS_GET",
                            "detail": {self.mon_key: {"robot": None, "io": {
                                "digital": {"input": list(self.di), "output": list(self.do)}}}}})
            time.sleep(0.02)

    def drop(self):
        self._stop = True
        self.conn.close()

    def close(self):
        self._stop = True
        for s in (self.conn, self.srv):
            try:
                s.close()
            except Exception:
                pass


class EncodeTest(unittest.TestCase):
    def test_only_io_commands_are_sent(self):
        self.assertEqual(json.loads(encode("set_io_digital", {"io_number": 0, "type": "GEN", "value": 1})),
                         {"command": "set_io_digital", "param": {"io_number": 0, "type": "GEN", "value": 1}})
        for name in ("auth_control", "script", "move_joint", "robot_stop", "servo_off"):
            with self.assertRaises(IoError):
                encode(name)


class HCR3AIoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def connect(self, gw, **kw):
        io = HCR3AIo.connect("127.0.0.1", port=gw.port, log_dir=self.tmp, **kw)
        self.addCleanup(io.close)
        self.addCleanup(gw.close)
        return io

    def test_connect_subscribes_to_io_state(self):
        gw = FakeGateway(di=[1, 0] + [0] * 14)
        io = self.connect(gw)
        self.assertEqual(gw.requests[0], {"command": "monitoring_on", "param": {"interval": 100, "target": ["monitor"]}})
        self.assertEqual(io.di()[:2], [1, 0])
        self.assertNotIn("auth_control", [r["command"] for r in gw.requests])

    def test_set_do_sends_general_output_and_waits_ack(self):
        gw = FakeGateway()
        io = self.connect(gw)
        io.set_do(1, True)
        self.assertEqual(gw.requests[-1], {"command": "set_io_digital",
                                           "param": {"io_number": 1, "type": "GEN", "value": 1}})
        io.set_do(1, False)
        self.assertEqual(gw.requests[-1]["param"]["value"], 0)

    def test_set_do_rejected_raises(self):
        gw = FakeGateway(fail_set=True)
        io = self.connect(gw)
        with self.assertRaisesRegex(IoError, "DO0"):
            io.set_do(0, True)

    def test_bad_output_number_is_not_sent(self):
        gw = FakeGateway()
        io = self.connect(gw)
        n = len(gw.requests)
        for bad in (-1, 16, 1.5, True):
            with self.assertRaises(IoError):
                io.set_do(bad, True)
        self.assertEqual(len(gw.requests), n)

    def test_bool_values_in_monitor_are_read_as_bits(self):
        gw = FakeGateway(di=[True, False, True])
        io = self.connect(gw)
        self.assertEqual(io.di(), [1, 0, 1])

    def test_no_io_state_fails_connect(self):
        gw = FakeGateway(send_mon=False)
        self.addCleanup(gw.close)
        with self.assertRaisesRegex(IoError, "I/O 상태"):
            HCR3AIo.connect("127.0.0.1", port=gw.port, log_dir=self.tmp, wait_sec=0.5)

    def test_nothing_listening_fails_connect(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with self.assertRaisesRegex(IoError, "연결"):
            HCR3AIo.connect("127.0.0.1", port=port, log_dir=self.tmp, wait_sec=0.5)

    def test_lost_link_is_reported(self):
        gw = FakeGateway()
        io = self.connect(gw)
        gw.drop()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                io.di()
            except IoError as exc:
                self.assertIn("끊", str(exc))
                return
            time.sleep(0.02)
        self.fail("연결이 끊겨도 오류가 나지 않음")

    def test_commands_are_logged(self):
        gw = FakeGateway()
        io = self.connect(gw)
        io.set_do(0, True)
        io.close()
        files = [f for f in os.listdir(self.tmp) if f.startswith("io_")]
        self.assertEqual(len(files), 1)
        with open(os.path.join(self.tmp, files[0]), encoding="utf-8") as f:
            kinds = [json.loads(line)["kind"] for line in f]
        self.assertIn("send", kinds)
        self.assertIn("ack", kinds)


if __name__ == "__main__":
    unittest.main()
