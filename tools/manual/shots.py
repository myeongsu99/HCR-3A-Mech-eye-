"""매뉴얼용 화면 캡처(장비 없이): 배치 검토 → 현장 설정 1–6 → 운영, 그리고 잘라 낸 화면.

저장소 맨 위에서:  .venv\\Scripts\\python.exe tools\\manual\\shots.py
결과: tools/manual/shots/*.png (crops.json에 있는 화면은 *_crop.png도). 헤드리스 Chrome 필요.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import cv2  # noqa: E402

from trashsort import config  # noqa: E402
from trashsort.app import server  # noqa: E402
from trashsort.core import vision  # noqa: E402
from trashsort.plan import layout  # noqa: E402
from trashsort.plan.session import PlanSession  # noqa: E402
from trashsort.setup import checks  # noqa: E402
from trashsort.setup.session import SetupSession  # noqa: E402

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
REPLAY = "sites/demo/replay"
OUT = os.path.join(HERE, "shots")
WORK = os.path.join(HERE, "work")                 # 캡처용 현장 폴더·Chrome 프로필(지워도 됨)
FOLDER = os.path.join(WORK, "site_manual")
EXTRA_CROPS = {"s11_bc": ("s11_verify_done", (1185, 860, 1585, 1345))}   # 화면 이름: (원본, x0 y0 x1 y1)


def shot(name, url, wait_ms=9000, size="1600,1000"):
    out = os.path.join(OUT, name + ".png")
    c = subprocess.Popen([CHROME, "--headless=new", f"--user-data-dir={os.path.join(WORK, 'chrome')}",
                          "--no-first-run", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                          f"--window-size={size}", f"--timeout={wait_ms}", f"--screenshot={out}", url],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        c.wait(wait_ms / 1000 + 40)
    except subprocess.TimeoutExpired:
        c.kill()
    print(name, os.path.exists(out))


def serve(session, port, page=None):
    kw = {"page": page} if page else {}
    httpd, app = server.make_server(session, port, watchdog_sec=1e9, **kw)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, app


def stop(httpd, app):
    app.stop()
    httpd.shutdown()
    httpd.server_close()


def plan_shots():
    ps = PlanSession(layout.demo())
    httpd, app = serve(ps, 8772, "plan.html")
    try:
        shot("p1_plan_pass", "http://127.0.0.1:8772/")
        d = layout.to_dict(layout.demo())
        d["bins"]["plastic_bottle"] = [900, 0]           # 홈에서 400mm 넘음 → 불합격 예시
        print(ps.command("review", {"layout": d}))
        shot("p2_plan_fail", "http://127.0.0.1:8772/")
    finally:
        stop(httpd, app)


def setup_shots(demo):
    s = SetupSession(FOLDER, sim=REPLAY)
    s.settle = 0.0
    httpd, app = serve(s, 8773, "setup.html")
    u = "http://127.0.0.1:8773/#"

    def wait():
        while s.snapshot()["state"] == "실행":
            time.sleep(0.1)

    def do(cmd, args=None, w=False):
        r = s.command(cmd, args or {})
        if w:
            wait()
        print(cmd, r)
        return r

    try:
        shot("s1_connect_empty", u + "connect")
        cam = {k: v for k, v in demo.camera.items() if k not in ("mount", "hand_eye")}
        do("connect", {"site": os.path.basename(FOLDER), "robot": demo.robot, "camera": cam, "model": demo.model,
                       "gripper": {"driver": "robot_io", "open_do": 0, "close_do": 1, "open_di": 0, "close_di": 1}})
        s.robot.move_time = 0.0
        do("gripper_open")
        shot("s2_connect_gripper", u + "connect", 9000, "1600,1120")     # 1단계 패널이 길어 화면을 늘림
        do("board_preview", {"six_mm": 145.5})
        shot("s3_handeye_preview", u + "handeye")
        do("handeye_start", {"six_mm": 145.5}, True)
        shot("s4_handeye_result", u + "handeye")
        do("handeye_save")
        do("capture")
        shot("s5_home", u + "home")
        do("set_home")
        for cls, b in demo.bins.items():
            pos, ori = vision.pointing_pose(b["point"], s.c.tool_len, b["rz"], s.c.tip_offset)
            s.robot.place(pos, ori)
            do("teach_bin", {"cls": cls})
        do("bin_dims", {"bin_size": 164, "bin_h": 100})
        shot("s6_bins", u + "bins")
        do("go_home", None, True)
        do("workspace_photo")
        shot("s7_workspace_photo", u + "workspace")
        st = s.robot.state()
        T = vision.camera_T(st.position, st.orientation, st.joint[5], s.mount)
        px = [list(vision.project(p, s.camera.K, T))
              for p in checks.source_corners(demo.workspace["source_bin"], s.snapshot()["table_z"])]
        do("workspace_save", {"corners": px, "source_h": 80, "table": demo.workspace["table"]})
        shot("s8_workspace_saved", u + "workspace")
        do("verify_a_photo", None, True)
        shot("s9_verify_a", u + "verify")
        do("verify_a", {"ok": True})
        do("verify_b_start", {"six_mm": 145.5}, True)
        shot("s10_verify_b", u + "verify", 9000, "1600,1800")
        do("verify_b", {"error_mm": 1.0})
        do("go_home", None, True)
        do("verify_c_start", None, True)
        shot("s11_verify_done", u + "verify", 9000, "1600,2000")
    finally:
        stop(httpd, app)
        s.close()


def run_shots():
    rn, closers = server.build(server.parse_args(["--site", FOLDER, "--sim", REPLAY]))
    httpd, app = serve(rn, 8774)
    u = "http://127.0.0.1:8774/"
    try:
        shot("r1_ready", u)
        print(rn.start())
        t0 = time.monotonic()
        while "그리퍼 열림 확인" not in "\n".join(rn.snapshot()["log"]) and time.monotonic() - t0 < 120:
            time.sleep(0.2)
        shot("r2_running", u, 6000)
        while not any("치운 것으로" in line for line in rn.snapshot()["log"]) and time.monotonic() - t0 < 240:
            time.sleep(0.2)
        rn.pause("사람이 정지")
        while rn.snapshot()["state"] == "실행":
            time.sleep(0.1)
        shot("r3_paused", u)
        rn.estop()
        rn.join(10)
        shot("r4_estop", u)
    finally:
        stop(httpd, app)
        for c in closers:
            c.close()


def virtual_shots():
    """가상 그리퍼 운전: 데모 현장 복사 + gripper.virtual true, 잡은 직후·놓은 직후에 멈추고 캡처."""
    folder = os.path.join(WORK, "site_virtual")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    with open(os.path.join("sites", "demo", "site.json"), encoding="utf-8") as f:
        raw = json.load(f)
    raw["gripper"] = {"driver": "robot_io", "open_do": 0, "close_do": 1, "open_di": 0, "close_di": 1, "virtual": True}
    raw["camera"]["hand_eye"] = os.path.abspath(os.path.join("sites", "demo", raw["camera"]["hand_eye"]))
    raw["model"] = os.path.abspath(os.path.join("sites", "demo", raw["model"]))
    with open(os.path.join(folder, "site.json"), "w", encoding="utf-8") as f:
        json.dump(raw, f)
    rn, closers = server.build(server.parse_args(["--site", folder, "--sim", REPLAY]))
    httpd, app = serve(rn, 8775)
    u = "http://127.0.0.1:8775/"

    def wait_log(pred, sec=240):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec and not any(pred(line) for line in rn.snapshot()["log"]):
            time.sleep(0.05)
    try:
        print(rn.start())
        wait_log(lambda line: "가상 잡기" in line)
        rn.pause("캡처")
        time.sleep(0.5)
        shot("v1_virtual_grasp", u)
        print(rn.resume())
        wait_log(lambda line: line.split(" ", 1)[-1].startswith("가상: ") and "통" in line)
        rn.pause("캡처")
        time.sleep(0.5)
        shot("v2_virtual_placed", u)
    finally:
        rn.estop()
        rn.join(10)
        stop(httpd, app)
        for c in closers:
            c.close()


def crop_shots():
    with open(os.path.join(HERE, "crops.json"), encoding="utf-8") as f:
        jobs = {name + "_crop": (name, tuple(box)) for name, box in json.load(f).items()}
    jobs.update(EXTRA_CROPS)
    for name, (src, (x0, y0, x1, y1)) in jobs.items():
        im = cv2.imread(os.path.join(OUT, src + ".png"))
        if im is None:
            raise SystemExit(f"잘라 낼 원본 없음: {src}.png")
        cv2.imwrite(os.path.join(OUT, name + ".png"), im[y0:y1, x0:x1])


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.rmtree(FOLDER, ignore_errors=True)
    os.makedirs(OUT)
    os.makedirs(WORK, exist_ok=True)
    demo = config.load_site("sites/demo", check_files=False)
    plan_shots()
    setup_shots(demo)
    run_shots()
    virtual_shots()
    crop_shots()
    print(sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
