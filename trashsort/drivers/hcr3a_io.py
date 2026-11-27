"""HCR-3A 일반 디지털 I/O(제어기 DO·DI). 로봇 이동과 따로 게이트웨이(포트 20001)에 두 번째로 연결한다.

- 쓰기: set_io_digital {io_number, type: "GEN", value: 0|1} → ACK.
- 읽기: monitoring_on {target: ["monitor"]} → MON의 detail.monitor.io.digital.input / output.
- 보내는 명령은 I/O 셋뿐이다. auth_control은 보내지 않는다(다른 연결에 '제어권 잃음'이 간다).
"""
import json
import os
import socket
import threading
import time
from datetime import datetime
from typing import List, Optional

PORT = 20001
IO_COUNT = 16              # 제어기 일반 DO·DI 개수(0–15)
MON_INTERVAL_MS = 100      # 게이트웨이 최소 주기
ALLOWED = frozenset({"monitoring_on", "monitoring_off", "set_io_digital"})


class IoError(RuntimeError):
    pass


def encode(command: str, param: Optional[dict] = None) -> bytes:
    if command not in ALLOWED:
        raise IoError(f"I/O 연결에서 보낼 수 없는 명령: {command}")
    body = {"command": command}
    if param is not None:
        body["param"] = param
    return (json.dumps(body) + "\n").encode("utf-8")


def _bits(values) -> List[int]:
    return [1 if v else 0 for v in values]


class HCR3AIo:
    def __init__(self, sock: socket.socket, log_dir: Optional[str], ack_timeout: float):
        self._sock = sock
        self._ack_timeout = ack_timeout
        self._send_lock = threading.Lock()          # 한 번에 한 명령(ACK를 순서대로 맞춘다)
        self._cv = threading.Condition()
        self._acks: List[dict] = []
        self._di: Optional[List[int]] = None
        self._do: Optional[List[int]] = None
        self._lost: Optional[str] = None
        self._closed = False
        self._log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            name = f"io_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
            self._log = open(os.path.join(log_dir, name), "a", encoding="utf-8")
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    @classmethod
    def connect(cls, host: str, port: int = PORT, log_dir: Optional[str] = None, ack_timeout: float = 3.0,
                wait_sec: float = 3.0) -> "HCR3AIo":
        try:
            sock = socket.create_connection((host, port), timeout=wait_sec)
        except OSError as exc:
            raise IoError(f"로봇 I/O 연결 실패({host}:{port}): {exc}") from None
        sock.settimeout(None)
        io = cls(sock, log_dir, ack_timeout)
        io._write_log("connect", host=host, port=port)
        try:
            io._request("monitoring_on", {"interval": MON_INTERVAL_MS, "target": ["monitor"]})
            deadline = time.monotonic() + wait_sec
            with io._cv:
                while io._di is None and io._lost is None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise IoError("로봇 I/O 상태를 받지 못했습니다(게이트웨이 상태 메시지에 I/O 값 없음)")
                    io._cv.wait(left)
            io._check_link()
        except Exception:
            io.close()
            raise
        return io

    # ---------- 읽기 ----------
    def di(self) -> List[int]:
        with self._cv:
            self._check_link()
            return list(self._di or [])

    def do(self) -> List[int]:
        with self._cv:
            self._check_link()
            return list(self._do or [])

    # ---------- 쓰기 ----------
    def set_do(self, n, on: bool) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n < IO_COUNT:
            raise IoError(f"DO 번호는 0–{IO_COUNT - 1}의 정수: {n!r}")
        ack = self._request("set_io_digital", {"io_number": n, "type": "GEN", "value": 1 if on else 0})
        if not ack.get("isSuccess"):
            raise IoError(f"DO{n} {'켜기' if on else '끄기'} 실패: {ack.get('message')}")

    def close(self) -> None:
        if self._closed:
            return
        if self._lost is None:
            try:
                self._sock.sendall(encode("monitoring_off"))
            except OSError:
                pass
        self._closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()
        self._reader.join(1.0)
        if self._log:
            self._log.close()
            self._log = None

    # ---------- 내부 ----------
    def _check_link(self) -> None:
        if self._lost is not None:
            raise IoError(f"로봇 I/O 연결이 끊겼습니다: {self._lost}")

    def _request(self, command: str, param: Optional[dict] = None) -> dict:
        data = encode(command, param)
        with self._send_lock:
            with self._cv:
                self._check_link()
                self._acks.clear()
            self._write_log("send", request=data.decode().strip())
            try:
                self._sock.sendall(data)
            except OSError as exc:
                raise IoError(f"로봇 I/O 연결이 끊겼습니다: {exc}") from None
            deadline = time.monotonic() + self._ack_timeout
            with self._cv:
                while not self._acks:
                    self._check_link()
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise IoError(f"로봇 I/O 응답 없음({command}, {self._ack_timeout:g}초)")
                    self._cv.wait(left)
                return self._acks.pop(0)

    def _read_loop(self) -> None:
        buf = b""
        reason = "연결 닫힘"
        while True:
            try:
                data = self._sock.recv(65536)
            except OSError as exc:
                reason = str(exc)
                break
            if not data:
                break
            buf += data
            *lines, buf = buf.split(b"\n")
            for line in lines:
                self._handle(line)
        with self._cv:
            if not self._closed:
                self._lost = reason
            self._cv.notify_all()

    def _handle(self, line: bytes) -> None:
        try:
            msg = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(msg, dict):
            return
        if msg.get("type") == "ACK":
            self._write_log("ack", ok=bool(msg.get("isSuccess")), message=msg.get("message"))
            with self._cv:
                self._acks.append(msg)
                self._cv.notify_all()
        elif msg.get("type") == "MON":
            try:
                dig = msg["detail"]["monitor"]["io"]["digital"]
                di, do = _bits(dig["input"]), _bits(dig["output"])
            except (KeyError, TypeError):
                return
            with self._cv:
                self._di, self._do = di, do
                self._cv.notify_all()

    def _write_log(self, kind: str, **fields) -> None:
        if self._log is None:
            return
        rec = {"time": datetime.now().isoformat(timespec="milliseconds"), "kind": kind, **fields}
        try:
            self._log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._log.flush()
        except (OSError, ValueError):
            pass
