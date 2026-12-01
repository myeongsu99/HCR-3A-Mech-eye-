"""운영 화면 서버(이 PC 안에서만, 127.0.0.1).

실행(실물):        python -m trashsort --site sites/demo
실행(장비 없이):   python -m trashsort --site sites/demo --sim sites/demo/replay
→ 브라우저 http://127.0.0.1:8765. 켜기만 해서는 로봇이 움직이지 않는다(시작·홈으로 버튼을 눌러야 함).

GET /            화면       GET /static/…  화면 파일      GET /events  상태(SSE, 0.1초마다 JSON)
POST /cmd        {"cmd": "start|pause|resume|home|estop|reset"} → {"ok", "message"}
GET /img/<이름>.jpg  사진(운영: home·check, 설정: camera·preview 등)
현장 설정:         python -m trashsort setup --site <폴더> [--sim <재생 폴더>]
배치 검토:         python -m trashsort plan [--from <현장 폴더>] (포트 8766, 장비 연결 없음), POST /plan/cmd
                   GET / = 설정 화면, POST /setup/cmd {"cmd", "args"} → {"ok", "message"}
화면 연결(SSE)이 3초 넘게 없으면 실행·대기 중이던 사이클을 일시정지한다.
이 화면은 안전 장치가 아니다. 비상 시 로봇 펜던트의 비상정지를 쓴다.
"""
import argparse
import json
import mimetypes
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
COMMANDS = {"start": "start", "pause": "pause", "resume": "resume", "home": "go_home", "estop": "estop",
            "reset": "reset"}
EVENT_SEC = 0.1


class App:
    def __init__(self, runner, watchdog_sec: float = 3.0):
        self.runner = runner
        self.watchdog_sec = watchdog_sec
        self.last_sse = time.monotonic()
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while not self._stop.wait(0.1):
            if time.monotonic() - self.last_sse > self.watchdog_sec:
                if self.runner.snapshot().get("state") in ("실행", "대기"):
                    self.runner.pause("화면 연결 끊김")
                self.last_sse = time.monotonic()        # 한 번 알리고 다시 셈

    def stop(self) -> None:
        self._stop.set()


class Handler(BaseHTTPRequestHandler):
    server_version = "HCR3A-GUI"

    def log_message(self, fmt, *args):                 # 0.1초마다 오는 요청을 콘솔에 찍지 않음
        pass

    @property
    def app(self) -> App:
        return self.server.app

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _file(self, rel: str) -> None:
        path = os.path.realpath(os.path.join(STATIC, rel))
        if not path.startswith(os.path.realpath(STATIC) + os.sep) or not os.path.isfile(path):
            self._send(404, b"not found", "text/plain")
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        with open(path, "rb") as f:
            self._send(200, f.read(), ctype)

    def do_GET(self):
        p = self.path.split("?", 1)[0]
        if p in ("/", "/index.html"):
            self._file(self.server.page)
        elif p.startswith("/static/"):
            self._file(p[len("/static/"):])
        elif p == "/events":
            self._events()
        elif p == "/cloud.bin":                                     # 가상 그리퍼 운전: 홈 사진 점구름
            data = getattr(self.app.runner, "cloud", lambda: None)()
            if data is None:
                self._send(404, b"no cloud", "text/plain")
            else:
                self._send(200, data, "application/octet-stream")
        elif re.fullmatch(r"/img/[a-z_]+\.jpg", p):
            data = self.app.runner.image(p[5:-4])
            if data is None:
                self._send(404, b"no image", "text/plain")
            else:
                self._send(200, data, "image/jpeg")
        else:
            self._send(404, b"not found", "text/plain")

    def _events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                data = json.dumps(self.app.runner.snapshot(), ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
                self.app.last_sse = time.monotonic()
                time.sleep(EVENT_SEC)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def do_POST(self):
        if self.path not in ("/cmd", "/setup/cmd", "/plan/cmd"):
            self._send(404, b"not found", "text/plain")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            cmd = body.get("cmd")
        except (ValueError, json.JSONDecodeError, AttributeError):
            self._json(400, {"ok": False, "message": "잘못된 요청"})
            return
        if self.path in ("/setup/cmd", "/plan/cmd"):                   # 설정 세션: 모든 명령을 이 요청 스레드에서 바로(긴 동작은 세션이 스레드로)
            if not hasattr(self.app.runner, "command"):
                self._send(404, b"not found", "text/plain")
                return
            ok, msg = (self.app.runner.estop() if cmd == "estop"
                       else self.app.runner.command(str(cmd), body.get("args") or {}))
            self._json(200, {"ok": bool(ok), "message": msg})
            return
        if cmd not in COMMANDS:
            self._json(400, {"ok": False, "message": f"모르는 명령: {cmd}"})
            return
        ok, msg = getattr(self.app.runner, COMMANDS[cmd])()   # 긴급정지 포함 모두 이 요청 스레드에서 바로
        self._json(200, {"ok": bool(ok), "message": msg})


def make_server(runner, port: int = 8765, host: str = "127.0.0.1", watchdog_sec: float = 3.0,
                page: str = "index.html"):
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    httpd.page = page
    httpd.app = App(runner, watchdog_sec)
    return httpd, httpd.app


def build(args):
    """→ (runner, 닫을 것들). args: parse_args 결과."""
    from .. import config
    from ..core import cell, runner, vision
    from ..drivers import registry
    cfg = config.load_site(args.site)
    sim = bool(args.sim)
    robot = registry.make_robot(cfg, sim)
    opened = [robot]                               # 실패하면 연 것을 모두 닫는다(연결이 남아 프로그램이 안 끝나지 않게)
    try:
        if args.speed is not None and not sim:
            robot.set_speed(args.speed)
        cam = registry.make_camera(cfg, args.sim)
        opened.append(cam)
        virtual_why = registry.virtual_problem(cfg.gripper, sim)
        if virtual_why:
            raise config.ConfigError(virtual_why)
        gripper = registry.make_gripper(cfg, sim)
        if getattr(gripper, "io", None) is not None:
            opened.append(gripper.io)
        mount = vision.load_mount(cfg.path(cfg.camera["hand_eye"]))
    except Exception:
        for dev in opened:
            try:
                dev.close()
            except Exception:
                pass
        raise
    virtual = bool(cfg.gripper.get("virtual", False))
    c = cell.PickConfig(air=0.0 if virtual else 100.0, tip_offset=tuple(vision.TIP_OFFSET))
    bins = cell.bins_from_config(cfg.bins)
    if virtual:                                    # 가상 그리퍼 운전: 실물(플랜지 비움)도 잡는 높이까지, 판정은 3D
        from ..core import grasp_plan, virtual_grip
        gripper = virtual_grip.VirtualGripper(gripper, robot, grasp_plan.GripperSpec(), c, bins)
    cell.check_mode(virtual, gripper, virtual=virtual)
    out_dir = cfg.path("output")
    factory = lambda log: cell.PickCell(robot, cam, gripper, c, bins, cfg.home, mount, cfg.model, 0.5,  # noqa: E731
                                        log=log, out_dir=out_dir, home_joint=cfg.home_joint, virtual=virtual,
                                        source_bin=cfg.workspace.get("source_bin"))
    rn = runner.Runner(factory, robot, source="가상" if sim else "실물", mount=mount, workspace=cfg.workspace)
    from ..setup import report
    warning = report.run_warning(cfg.folder)
    if warning:
        print("주의:", warning)
        rn.log("주의: " + warning)
    io = getattr(gripper, "io", None)               # 로봇 I/O 그리퍼의 두 번째 연결(끝낼 때 닫음)
    return rn, (robot, cam) + ((io,) if io is not None else ())


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="trashsort", description="trashsort 운영 화면")
    ap.add_argument("--site", required=True, help="현장 설정 폴더 또는 site.json")
    ap.add_argument("--sim", help="장비 없이: 저장된 촬영 폴더(image.png, depth.npy, K.json)")
    ap.add_argument("--speed", type=float, help="로봇 속도 배율(0~1). 없으면 site.json 값")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    return ap.parse_args(argv)


def parse_setup_args(argv=None):
    ap = argparse.ArgumentParser(prog="trashsort setup", description="trashsort 현장 설정 화면")
    ap.add_argument("--site", required=True, help="현장 폴더(없으면 만듦)")
    ap.add_argument("--sim", help="장비 없이: 저장된 촬영 폴더(image.png, depth.npy, K.json)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    return ap.parse_args(argv)


def setup_main(argv=None):
    from ..setup.session import SetupSession
    args = parse_setup_args(argv)
    try:
        session = SetupSession(args.site, sim=args.sim)
    except Exception as exc:
        raise SystemExit(f"시작할 수 없음: {exc}")
    httpd, app = make_server(session, args.port, page="setup.html")
    url = f"http://127.0.0.1:{args.port}"
    print(f"현장 설정 화면: {url}  ({'장비 없이(--sim)' if args.sim else '실물'})  끝내려면 Ctrl+C")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if session.robot is not None:
            session.robot.stop()
        app.stop()
        httpd.server_close()
        session.close()


def parse_plan_args(argv=None):
    ap = argparse.ArgumentParser(prog="trashsort plan", description="trashsort 배치 검토(장비 없이)")
    ap.add_argument("--from", dest="source", help="시작 배치로 쓸 현장 폴더(없으면 데모 배치)")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    return ap.parse_args(argv)


def plan_main(argv=None):
    from .. import config
    from ..plan import layout
    from ..plan.session import PlanSession
    args = parse_plan_args(argv)
    start = layout.demo()
    if args.source:
        try:
            start = layout.from_site(config.load_site(args.source, check_files=False, partial=True))
        except (config.ConfigError, KeyError, TypeError, ValueError) as exc:
            print(f"주의: {args.source}의 배치를 읽지 못해 데모 배치로 시작합니다({exc})")
    session = PlanSession(start)
    httpd, app = make_server(session, args.port, page="plan.html")
    url = f"http://127.0.0.1:{args.port}"
    print(f"배치 검토 화면: {url}  (장비 연결 없음)  끝내려면 Ctrl+C")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        httpd.server_close()


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["setup"]:
        return setup_main(argv[1:])
    if argv[:1] == ["plan"]:
        return plan_main(argv[1:])
    args = parse_args(argv)
    try:
        runner, closers = build(args)
    except Exception as exc:                       # 설정·연결 오류는 한 줄로
        raise SystemExit(f"시작할 수 없음: {exc}")
    httpd, app = make_server(runner, args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"화면: {url}  ({'장비 없이(--sim)' if args.sim else '실물'})  끝내려면 Ctrl+C")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        closers[0].stop()                          # 로봇
        app.stop()
        httpd.server_close()
        for dev in closers:
            dev.close()


if __name__ == "__main__":
    main()
