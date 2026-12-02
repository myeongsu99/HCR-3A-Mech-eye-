"""운영 화면의 반복 사이클 상태 기계(로봇 이동은 사이클 스레드 하나에서만).

상태: 연결 안 됨 / 준비 / 실행 / 대기 / 일시정지 / 긴급정지
- 시작(준비, 홈에서만) → 무한 반복: 홈에서 찍기 → 잡을 물건 계획 + 역기구학 검사 → 사이클 → (공중 연습) 치울 때까지 대기 → …
- 정지 = 그 자리에서 일시정지(바로 정지 명령, 남은 경로 기억) → 계속 = 못 간 목표부터 이어서
- 긴급정지 = 부른 스레드에서 바로 정지 명령 + 잠금(해제 전엔 어떤 이동도 안 보냄) → 해제하면 일시정지
- 컨트롤러 거부·연결 경고·완료 확인 실패 → 일시정지(이유 표시), 저절로 다시 움직이지 않음
이 화면은 안전 장치가 아니다. 비상 시 펜던트 비상정지.
"""
import math
import os
import struct
import threading
import time
import traceback
from collections import deque
from typing import Optional

import numpy as np

from . import cell as pp
from . import geometry as hm
from . import clearance, kin, motion, nudge, vision
from ..drivers.gripper import GripperError
from ..drivers.hcr3a_io import IoError

WAIT_SEC = 5.0
REMOVAL_POLL_SEC = 2.0                      # "빼 주세요" 대기: 이 간격으로 가볍게 찍어 확인(빼면 바로 다음 물건)
MAX_TRIES = 3                               # 가상 그리퍼: 한 물건에 시도하는 수(처음 + 다시)
MAX_ROUNDS = 2                              # 못 잡은 물건을 다시 시도하는 차례 수(처음 + 미룬 뒤 한 번)
CLOUD_MAX = 20000                           # 화면에 보내는 점구름 점 수 한도
OPERATOR_ERRORS = (GripperError, IoError)   # 운영자용 문구를 이미 가진 오류: 기록에 그대로
NAMES = {"can": "캔", "paper_cup": "종이컵", "plastic_bottle": "페트병"}
RESUME_MAX_MM = 120.0       # 멈춘 자리와 다음 목표가 이보다 멀면(펜던트로 옮김 등) 계속하지 않음


class _Stopped(Exception):
    """사람이 정지/긴급정지 → 사이클 스레드가 조용히 빠진다."""


class _GuardedRobot:
    """사이클 쪽 이동 명령 통로: 러너 잠금 안에서 정지 깃발을 보고 보낸다(대기열에 넣기만 해 잠금은 아주 짧다).
    긴급정지는 같은 잠금 안에서 깃발을 먼저 세우고 정지를 보내므로, 깃발 뒤에 나가는 이동이 없다."""

    def __init__(self, runner, robot):
        self._runner, self._session = runner, robot

    def __getattr__(self, name):
        return getattr(self._session, name)

    def _send(self, fn, *args):
        with self._runner._lock:
            if self._runner._stop_kind is not None:
                raise _Stopped()
            fn(*args)

    def move_linear(self, position, orientation):
        self._send(self._session.move_linear, position, orientation)

    def move_joint(self, target):
        self._send(self._session.move_joint, target)


class Runner:
    def __init__(self, cell_factory, robot, wait_sec: float = WAIT_SEC, source: str = "실물", mount=None,
                 workspace: Optional[dict] = None, camera_mesh: str = "nano-gl"):
        self.robot = robot
        self.workspace = workspace or {}
        self.camera_mesh = camera_mesh
        self.mount = mount                          # (X, sign) 손눈 보정 → 화면에 카메라를 그림. None이면 안 그림
        self.source = source                        # "실물" | "가상"(--sim) — 화면에 크게 표시
        self.wait_sec = wait_sec
        self._lock = threading.RLock()
        self._logs = deque(maxlen=50)
        self.cell = cell_factory(self.log)
        self._state = "준비" if robot.state() is not None else "연결 안 됨"
        self._reason = ""
        self._stop_kind: Optional[str] = None       # None | "pause" | "estop"
        self._latched = False
        self._wake = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._pending = None                        # {"g", "steps", "i", "j"}
        self._target = None
        self._bad = []
        self._images = {}
        self._img_n = 0
        self._gone = []                             # 가상: 옮긴 물건 자리(같은 사진이라 실제로는 안 없어짐)
        self._deferred = []                         # 가상 그리퍼: 못 잡아 미룬 물건 {"cls", "xy", "rounds"}
        self._nudge_failed = []                     # 가상 건드려 잡기: 건드리고도 못 잡은 물건 자리(다시 건드리지 않음)
        self._nudge_msgs = None                     # 건드리기 못 하는 이유(바뀔 때만 기록)
        self._cloud = None                          # 가상 그리퍼 운전: (번호, 점구름 바이트) — 홈 사진마다
        self._obstacles = None                      # 가상 그리퍼 운전: 실물 여유 검사 장애물(홈 사진마다)
        self._cam_pts = None
        self.guarded = _GuardedRobot(self, robot)
        self.mover = motion.Mover(self.guarded, stop_requested=lambda: self._stop_kind is not None)

    # ---------- 기록·상태 ----------
    def log(self, text: str) -> None:
        with self._lock:
            self._logs.append(time.strftime("%H:%M:%S ") + str(text))

    def _set(self, state: str, reason: str = "") -> None:
        with self._lock:
            self._state, self._reason = state, reason

    def _wset(self, state: str, reason: str = "") -> None:
        """사이클 스레드의 상태 변경: 사람이 정지·긴급정지한 뒤에는 덮어쓰지 않는다(11-25 --sim에서 찍는 중 정지가 묻힘)."""
        with self._lock:
            if self._stop_kind is None:
                self._state, self._reason = state, reason

    def _put_image(self, name: str, img) -> None:
        if img is None:
            return
        with self._lock:
            self._img_n += 1
            self._images[name] = (self._img_n, img)

    def image(self, name: str) -> Optional[bytes]:
        import cv2
        with self._lock:
            item = self._images.get(name)
        if item is None:
            return None
        ok, buf = cv2.imencode(".jpg", item[1], [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    # ---------- 버튼 명령(어느 스레드에서나) ----------
    def start(self):
        with self._lock:
            if self._latched:
                return False, "긴급정지 해제 먼저"
            if self._state != "준비":
                return False, f"지금은 시작할 수 없음({self._state})"
            if not self.cell.at_home():
                return False, "홈으로 먼저 옮기세요"
            self._gone = []
        return self._launch(self._run_loop, "시작", ("준비",))

    def pause(self, reason: str = "사람이 정지"):
        with self._lock:
            if self._state not in ("실행", "대기"):
                return False, f"지금은 정지할 것이 없음({self._state})"
            self._stop_kind = "pause"
            self._set("일시정지", reason)
            self._wake.set()
        self.robot.stop()
        self.log(f"일시정지: {reason}")
        return True, "일시정지"

    def resume(self):
        with self._lock:
            if self._latched or self._state != "일시정지":
                return False, f"지금은 계속할 수 없음({self._state})"
            p = self._pending
            if p is not None and p["i"] < len(p["steps"]) and p["steps"][p["i"]].kind == "move":
                nxt = p["steps"][p["i"]].poses[min(p["j"], len(p["steps"][p["i"]].poses) - 1)]
                gap = math.dist(self.robot.state().position, nxt[:3, 3])
                if gap > RESUME_MAX_MM:
                    return False, f"멈춘 자리에서 다음 목표까지 {gap:.0f}mm — 홈으로 옮기세요"
            elif p is None and not self.cell.at_home():     # 이어 갈 사이클 없음(홈으로 가던 중) → 다음은 홈 사진부터
                return False, "홈으로 가던 중에 멈췄습니다 — [홈으로]를 누르세요"
        return self._launch(self._run_resume, "계속", ("일시정지",))

    def go_home(self):
        with self._lock:
            if self._latched or self._state not in ("준비", "일시정지"):
                return False, f"지금은 홈으로 갈 수 없음({self._state})"
        return self._launch(self._run_home, "홈으로 이동 중", ("준비", "일시정지"))

    def estop(self):
        with self._lock:                            # 깃발 먼저(이동 통로가 같은 잠금으로 확인), 그다음 바로 정지
            self._latched = True
            self._stop_kind = "estop"
            self._set("긴급정지", "긴급정지 버튼 — 해제 전에는 움직이지 않음")
            self._wake.set()
        self.robot.stop()
        self.log("긴급정지")
        return True, "긴급정지"

    def reset(self):
        with self._lock:
            if self._state != "긴급정지":
                return False, "긴급정지 상태가 아님"
            self._latched = False
            self._set("일시정지", "긴급정지 해제 — 홈으로 또는 계속을 누르세요")
        self.log("긴급정지 해제")
        return True, "해제"

    def join(self, timeout: float = None) -> None:
        w = self._worker
        if w is not None:
            w.join(timeout)

    def _launch(self, fn, reason, allowed):
        """앞 사이클 스레드가 끝나길 잠금 밖에서 기다린 뒤(그 스레드도 끝날 때 잠금이 필요), 잠금 안에서 다시 확인하고 시작."""
        w = self._worker
        if w is not None and w.is_alive():
            w.join(2.0)
            if w.is_alive():
                return False, "진행 중인 사진 분석이 끝나야 합니다 — 몇 초 뒤 다시 누르세요"
        with self._lock:
            if self._latched or self._state not in allowed:
                return False, f"지금은 할 수 없음({self._state})"
            self._stop_kind = None
            self._wake.clear()
            self._set("실행", reason)
            self._worker = threading.Thread(target=self._worker_main, args=(fn,), daemon=True)
            self._worker.start()
        return True, reason

    # ---------- 사이클 스레드 ----------
    def _worker_main(self, fn) -> None:
        try:
            fn()
        except _Stopped:
            pass
        except motion.Abort as exc:
            with self._lock:
                human = self._stop_kind is not None
                if not human:
                    self._set("일시정지", str(exc))
            if not human:
                self.log(f"일시정지: {exc}")
        except Exception as exc:                    # 카메라·모델 오류 등
            if isinstance(exc, OPERATOR_ERRORS):
                text = str(exc)
            else:                                   # 뜻밖의 오류는 종류도 남김
                text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.log("오류: " + text)
            with self._lock:
                if self._stop_kind is None:
                    self._set("일시정지", f"오류: {exc}")

    def _check(self) -> None:
        if self._stop_kind is not None:
            raise _Stopped()
        st = self.robot.state()
        w = st.warnings if st is not None else ["로봇 연결 끊김"]
        if w:
            raise motion.Abort(w[0])

    def _sleep(self, sec: float) -> None:
        self._wake.wait(sec)
        self._check()

    def _virtual(self) -> bool:
        return bool(getattr(self.cell, "virtual", False))

    def _camera_points(self):
        if self._cam_pts is None:
            path = os.path.join(os.path.dirname(__file__), "..", "app", "static", "models", self.camera_mesh, "camera.stl")
            self._cam_pts = clearance.load_stl_points(path) if self.mount is not None and os.path.isfile(path) \
                else np.zeros((0, 3))
        return self._cam_pts

    def _clearance_problems(self, steps):
        """가상 그리퍼 운전: 플랜지를 비운 실물 로봇의 플랜지 끝면·카메라 여유(경로 전체)."""
        if self._obstacles is None:
            return []
        poses, labels = [], []
        for s in steps:
            if s.kind == "move":
                poses += s.poses
                labels += [s.label] * len(s.poses)
        _, sols = kin.check_poses(self.robot.model, poses, self.robot.state().joint, kin.LINEAR_JOINT_STEP)
        if len(sols) != len(poses):
            return []                                # 못 푼 자세는 경로 검사(_kin_problems)가 이미 막음
        return clearance.clearance_problems(poses, sols, self._obstacles, self.mount or (np.eye(4), None),
                                            self._camera_points(), labels)

    def _set_scene(self, scene) -> None:
        g = self.cell.gripper
        if hasattr(g, "set_scene"):
            g.set_scene(scene)
        self._obstacles = clearance.obstacles_from(self.workspace, self.cell.bins, self.cell.c, scene.points)
        pts, cols = scene.points, scene.colors
        if len(pts) > CLOUD_MAX:
            k = np.linspace(0, len(pts) - 1, CLOUD_MAX).astype(int)
            pts, cols = pts[k], cols[k]
        data = struct.pack("<I", len(pts)) + np.asarray(pts, "<f4").tobytes() + np.asarray(cols, np.uint8).tobytes()
        with self._lock:
            n = (self._cloud[0] + 1) if self._cloud else 1
            self._cloud = (n, data)

    def cloud(self) -> Optional[bytes]:
        """마지막 홈 사진 점구름: uint32 N + float32 xyz × N + uint8 rgb × N(리틀 엔디언). 없으면 None."""
        with self._lock:
            return self._cloud[1] if self._cloud else None

    def _kin_problems(self, steps):
        poses = [T for s in steps if s.kind == "move" for T in s.poses]
        problems, _ = kin.check_poses(self.robot.model, poses, self.robot.state().joint, kin.LINEAR_JOINT_STEP)
        bad = []
        for p in problems:
            k = int(p.split("번째", 1)[0]) - 1
            bad.append(poses[k][:3, 3].tolist())
        return problems, bad

    def _run_loop(self) -> None:
        while True:
            self._check()
            self._wset("실행", "홈 사진 찍고 분석 중(약 6초)")
            if self._virtual():
                self.cell.skip_xy = list(self._gone)
            shot = self.cell.shoot()
            self._put_image("home", shot.view)
            if self._virtual() and getattr(shot, "scene", None) is not None:
                self._set_scene(shot.scene)
            chosen = None
            self._prune_deferred(shot.objects)
            fresh, later, blocked = [], [], 0          # 미루지 않은 물건 먼저, 그다음 미룬 물건, 두 번 못 잡은 것은 빼고
            for g in self._not_gone(shot.grasps):
                d = self._deferred_of(g)
                if d is None:
                    fresh.append(g)
                elif d["rounds"] < MAX_ROUNDS:
                    later.append(g)
                else:
                    blocked += 1
            for g in fresh + later:
                steps, problems = self.cell.plan(g, shot.top)
                bad = []
                if not problems:
                    problems, bad = self._kin_problems(steps)
                if not problems and self._virtual():
                    why = self._clearance_problems(steps)
                    if why:
                        self.log(f"{NAMES.get(g.cls, g.cls)}: 건너뜀 — {why[0]}")
                        continue
                if problems:
                    self.log(f"{NAMES.get(g.cls, g.cls)}: 갈 수 없어 건너뜀 — {problems[0]}")
                    with self._lock:
                        self._bad = bad
                    continue
                chosen = (g, steps)
                break
            nd = None
            if chosen is None and self._virtual() and getattr(shot, "scene", None) is not None:
                chosen, nd = self._plan_nudge(shot)
            if chosen is None:
                with self._lock:
                    self._target = None
                self._wset("대기", f"집을 물건 없음 — 못 잡은 물건 {blocked}개(손으로 고쳐 놓으면 다시 시도)" if blocked
                           else "집을 물건 없음 — 물건을 놓으면 다시 시작")
                self._sleep(self.wait_sec)
                continue
            g, steps = chosen
            with self._lock:
                self._bad = []
                self._pending = {"g": g, "g0": g, "steps": steps, "i": 0, "j": 0, "top": shot.top}
                if nd is not None:
                    self._pending["nudged_from"] = shot.scene.objects[nd.target].T[:2, 3].tolist()
            name = NAMES.get(g.cls, g.cls)
            if nd is not None:
                self.log(f"{name}: 벽에 붙어 못 잡음 → 건드려서 {nd.dist:.0f}mm 떼어 놓고 잡기")
            self.log(f"{name} 집어서 {name} 통으로")
            self._execute()
            self._finish(self._pending)

    def _execute(self) -> None:
        p = self._pending
        g = p["g"]
        with self._lock:
            self._target = {"cls": g.cls, "center": np.asarray(g.center, float).tolist()}
        while p["i"] < len(p["steps"]):                 # 재시도는 p["steps"]를 바꿔 끼우므로 매번 다시 읽는다
            s = p["steps"][p["i"]]
            self._wset("실행", f"{NAMES.get(g.cls, g.cls)}: {s.label}")
            if s.kind == "move":
                while p["j"] < len(s.poses):
                    self._check()
                    self.mover.move(*hm.T_to_pose(s.poses[p["j"]]))
                    p["j"] += 1
            else:
                self._check()
                if s.kind in ("open", "close"):
                    g_ = self.cell.gripper
                    if s.kind == "open":
                        g_.open(s.arg)
                    else:
                        if getattr(g_, "virtual", False):     # 끼워 잡기면 옆 물건을 미는 것은 판정에서 허용
                            g_.allow_push = getattr(p["g"], "state", "") == "wedge"
                        g_.close(s.arg)
                    if hasattr(g_, "state") and g_.state() is not None:   # 램프로 확인하는 그리퍼: 확인됐으면 여기까지 옴
                        self.log(f"그리퍼 {'열림' if s.kind == 'open' else '닫힘'} 확인")
                    if getattr(g_, "virtual", False):
                        self._log_virtual(g_, s.kind)
                        if s.kind == "close" and g_.last is not None and not g_.last.ok:
                            self._retry(p)             # 남은 단계를 다른 후보로(또는 포기) 바꿔 처음부터
                            continue
                elif s.kind == "close_empty":          # 건드리기: 손가락만 닫음(잡기 판정 없음)
                    g_ = self.cell.gripper
                    (g_.close_empty if hasattr(g_, "close_empty") else g_.close)(s.arg)
                elif s.kind == "shift":                # 건드려 끈 만큼 가상 물건을 옮김
                    k, dx, dy = s.arg
                    g_ = self.cell.gripper
                    if hasattr(g_, "shift"):
                        g_.shift(k, dx, dy)
                    self.log(f"가상: {NAMES.get(g.cls, g.cls)}을 벽에서 {math.hypot(dx, dy):.0f}mm 떼어 놓음")
                elif s.kind == "check":
                    r = self.cell.look_in_bin(s.arg)
                    self._put_image("check", r.get("vis"))
            p["i"] += 1
            p["j"] = 0

    # ---------- 가상 건드려 잡기 ----------
    def _plan_nudge(self, shot):
        """잡을 물건이 없을 때: 벽에 붙은 물건을 건드려 떼어 놓고 잡는 계획. → ((잡기, 단계), Nudge) 또는 (None, None)."""
        sb = getattr(self.cell, "source_bin", None)
        if not sb or not hasattr(self.cell, "plan_nudge"):
            return None, None
        scene = shot.scene
        self._nudge_failed = [xy for xy in self._nudge_failed
                              if any(math.dist(np.asarray(p, float)[:2], xy) <= pp.REMOVED_RADIUS
                                     for _, p in shot.objects)]
        msgs = []
        for k in nudge.candidates(scene, sb, [np.asarray(g.center, float)[:2] for g in shot.grasps]):
            o = scene.objects[k]
            name = NAMES.get(o.cls, o.cls)
            if any(math.dist(o.T[:2, 3], xy) <= pp.REMOVED_RADIUS for xy in self._nudge_failed + self._gone):
                continue
            nd, why = nudge.plan(k, scene, sb, getattr(self.cell, "spec", None) or nudge.gp.GripperSpec())
            if nd is None:
                msgs.append(f"{name}: 건드리기 못 함 — {why}")
                continue
            steps, problems = self.cell.plan_nudge(nd, shot.top)
            if not problems:
                problems, _ = self._kin_problems(steps)
            if not problems:
                problems = self._clearance_problems(steps)
            if problems:
                msgs.append(f"{name}: 건드리기 못 함 — {problems[0]}")
                continue
            self._nudge_msgs = None
            return (nd.grasp, steps), nd
        if msgs and msgs != self._nudge_msgs:
            for m in msgs:
                self.log(m)
        self._nudge_msgs = msgs
        return None, None

    # ---------- 잡기 재시도·미룬 물건 ----------
    def _retry(self, p) -> None:
        """가상 잡기 실패: 다음 차선(경로·실물 여유 검사 통과)으로 남은 단계를 바꾼다. 시도를 다 썼거나 차선이 없으면 포기 단계."""
        tries = p.setdefault("tries", 1)
        alts = p.setdefault("alts", list(getattr(p["g0"], "alts", None) or []))
        while tries < MAX_TRIES and alts:
            nxt = alts.pop(0)
            steps, problems = self.cell.plan(nxt, p.get("top", 0.0))
            if not problems:
                steps = pp.retry_steps(p["steps"], steps)
                problems, _ = self._kin_problems(steps)
            if not problems:
                problems = self._clearance_problems(steps)
            if problems:
                self.log(f"  차선 건너뜀 — {problems[0]}")
                continue
            tries += 1
            self.log(f"→ {tries}번째 시도({self._describe(p['g'], nxt)})")
            p.update(g=nxt, steps=steps, i=0, j=0, tries=tries)
            with self._lock:
                self._target = {"cls": nxt.cls, "center": np.asarray(nxt.center, float).tolist()}
            return
        p.update(steps=pp.giveup_steps(p["steps"]), i=0, j=0, giveup=True)

    @staticmethod
    def _describe(a, b) -> str:
        d = (float(getattr(b, "yaw", 0.0)) - float(getattr(a, "yaw", 0.0)) + 90.0) % 180.0 - 90.0
        parts = [f"각도 {d:+.0f}°"] if abs(d) >= 1.0 else []
        if getattr(b, "tilt", 0.0):
            parts.append(f"기울여 {b.tilt:+.0f}°")
        o = float(getattr(b, "axis_off", 0.0)) - float(getattr(a, "axis_off", 0.0))
        if abs(o) >= 1.0:
            parts.append(f"위치 {o:+.0f}mm")
        return ", ".join(parts) or "다른 후보"

    def _deferred_of(self, g) -> Optional[dict]:
        xy = np.asarray(g.center, float)[:2]
        for d in self._deferred:
            if d["cls"] == g.cls and math.dist(xy, d["xy"]) <= pp.REMOVED_RADIUS:
                return d
        return None

    def _prune_deferred(self, objects) -> None:
        """홈 사진에 같은 자리·같은 종류가 없으면 기억을 지운다(옮겨졌거나 치워짐)."""
        self._deferred = [d for d in self._deferred
                          if any(c == d["cls"] and math.dist(np.asarray(xy, float)[:2], d["xy"]) <= pp.REMOVED_RADIUS
                                 for c, xy in objects)]

    def _finish(self, p) -> None:
        if p.get("giveup") and p.get("nudged_from") is not None:     # 건드리고도 못 잡음: 그 자리는 다시 건드리지 않음
            self._nudge_failed.append(list(p["nudged_from"]))
        if p.get("giveup"):
            g = p["g0"]
            name = NAMES.get(g.cls, g.cls)
            d = self._deferred_of(g)
            if d is None:
                self._deferred.append({"cls": g.cls, "xy": np.asarray(g.center, float)[:2].tolist(), "rounds": 1})
                self.log(f"{name}: {p.get('tries', 1)}번 못 잡음 — 다른 물건 먼저, 나중에 다시")
            else:
                d["rounds"] += 1
                self.log(f"{name}: 두 번째에도 못 잡음 — 손으로 고쳐 놓으면 다시 시도")
            self._run_home()
            return
        self._after_cycle(p["g"], p.get("nudged_from"))

    def _log_virtual(self, g_, kind: str) -> None:
        if kind == "close" and g_.last is not None:
            if g_.last.ok:
                extra = g_.last.reason[len("성공"):] if g_.last.reason.startswith("성공") else ""
                self.log("가상 잡기 성공" + extra)
            else:
                self.log(f"가상 잡기 실패: {g_.last.reason}")
        elif kind == "open" and g_.placed is not None:
            cls, where = g_.placed
            name = NAMES.get(cls, cls)
            self.log(f"가상: {name} → {where[4:]} 통" if where.startswith("bin:") else f"가상: {name}이 통 밖에 떨어짐")

    def _not_gone(self, grasps):
        return [g for g in grasps
                if all(math.dist(np.asarray(g.center)[:2], xy) > pp.REMOVED_RADIUS for xy in self._gone)]

    def _after_cycle(self, g, nudged_from=None) -> None:
        """nudged_from: 건드려 옮긴 물건의 원래 자리(실물 사진에는 그 자리에 그대로 있음)."""
        with self._lock:
            self._pending = None
        if self.source == "가상":                  # 저장된 사진은 안 바뀜 → 옮긴 물건은 치운 것으로 치고 다음 물건
            self._gone.append(np.asarray(g.center, float)[:2].tolist())
            if nudged_from is not None:
                self._gone.append(list(nudged_from))
            self.log(f"가상: {NAMES.get(g.cls, g.cls)}을 치운 것으로 침(사진은 그대로)")
            return
        if self.cell.c.air <= 0 and not self._virtual():   # 실제 모드: 물건이 옮겨졌으니 바로 다음
            return
        name = NAMES.get(g.cls, g.cls)
        self._wset("대기", f"가상 잡기 끝 — 홈 사진에 빨간 원으로 표시한 실물 {name}을 집는 통에서 빼 주세요"
                   if self._virtual() else f"홈 사진에 빨간 원으로 표시한 {name}을 치워 주세요(공중 연습)")
        at = np.asarray(g.center, float) if nudged_from is None else np.array([*nudged_from[:2], g.center[2]])
        while True:
            self._sleep(min(self.wait_sec, REMOVAL_POLL_SEC))
            shot = self.cell.look(mark=at)          # 가벼운 촬영(잡기 계획 없음), 뺄 물건 자리 표시: 확인 한 번 약 3초
            self._put_image("home", shot.view)
            if pp.removed(shot, g.cls, at):            # 높이도 봄: 위 것을 치우면 아래 같은 종류가 같은 xy에 남음
                self.log(f"{name} 치움 확인")
                return

    def _run_resume(self) -> None:
        p = self._pending
        if p is not None:
            self._execute()
            self._finish(p)
        self._run_loop()

    def _run_home(self) -> None:
        with self._lock:
            self._pending = None
            self._target = None
        s = self.robot.state()
        start = hm.pose_to_T(s.position, s.orientation)
        steps = hm.interpolate(start, self.cell.home_T, 0.0, motion.STEP_MM, motion.STEP_DEG)
        problems, _ = kin.check_poses(self.robot.model, steps, s.joint, kin.LINEAR_JOINT_STEP)
        if problems:                                # 직선이 안 되면 관절로(한 번에 20° 이하) 뒤 직선 마무리
            self.log(f"홈: 직선 안 됨({problems[0]}) → 관절 이동")
            home_q = getattr(self.cell, "home_joint", None) or self.robot.model.home_joint
            for q in motion.joint_steps(s.joint, home_q):
                self._check()
                motion.move_joint_wait(self.guarded, q)
            s = self.robot.state()
            steps = hm.interpolate(hm.pose_to_T(s.position, s.orientation), self.cell.home_T, 0.0,
                                   motion.STEP_MM, motion.STEP_DEG)
        for T in steps:
            self._check()
            self.mover.move(*hm.T_to_pose(T))
        self._wset("준비", "홈 도착")
        self.log("홈 도착")

    # ---------- 화면용 ----------
    def _plc(self) -> Optional[dict]:
        """PLC 램프 그리퍼: 로봇 DO(열기·닫기 명령 = PLC 입력)와 DI(램프 = PLC 출력). 램프 그리퍼가 아니면 None.
        PLC에 직접 붙지 않고 로봇이 계속 보내는 IO 상태를 읽는다(PLC 쪽 XG5000 연결과 안 부딪힘)."""
        g = self.cell.gripper
        lamp = getattr(g, "inner", g)                  # 가상 그리퍼는 램프 그리퍼를 감쌈
        io = getattr(lamp, "io", None)
        if io is None or not hasattr(lamp, "open_do"):
            return None
        try:
            di, do = io.di(), io.do()
        except Exception:                               # 연결 끊김 등: 화면엔 안 보이게
            return None

        def bit(v, n):
            return bool(v[n]) if 0 <= n < len(v) else False
        pins = {k: int(getattr(lamp, k)) for k in ("open_do", "close_do", "open_di", "close_di")}
        return {"open_cmd": bit(do, pins["open_do"]), "close_cmd": bit(do, pins["close_do"]),
                "open_lamp": bit(di, pins["open_di"]), "close_lamp": bit(di, pins["close_di"]), "pins": pins}

    def _camera(self, joint):
        """카메라 좌표계(4×4 행 순서) = 손 좌표 · X(손눈 보정). 6축 하우징 장착이면 손 좌표 = 플랜지 · Rz(−sign·q6)."""
        if self.mount is None:
            return None
        X, sign = self.mount
        return (vision.hand_T(kin.link_frames(self.robot.model, joint)[6], joint[5], sign) @ X).flatten().tolist()

    def snapshot(self) -> dict:
        s = self.robot.state()
        with self._lock:
            p = self._pending
            path = []
            if p is not None:
                for k in range(p["i"], len(p["steps"])):
                    st = p["steps"][k]
                    if st.kind == "move":
                        path += [T[:3, 3].tolist() for T in st.poses[(p["j"] if k == p["i"] else 0):]]
            snap = {"source": self.source, "state": self._state, "reason": self._reason, "latched": self._latched,
                    "mode": "공중 연습" if self.cell.c.air > 0 else ("가상 그리퍼" if self._virtual() else "실제"),
                    "connected": s is not None, "warnings": list(s.warnings) if s is not None else [],
                    "target": self._target, "path": path, "bad": list(self._bad),
                    "log": list(self._logs), "images": {k: v[0] for k, v in self._images.items()},
                    "bins": {k: np.asarray(b.point, float).tolist() for k, b in self.cell.bins.items()},
                    "workspace": self.workspace, "meshes": {"robot": self.robot.model.name, "camera": self.camera_mesh}}
        if s is not None:
            snap.update(servo=bool(getattr(s, "servo_on", True)), speed=getattr(s, "speed", None),
                        position=list(map(float, s.position)), orientation=list(map(float, s.orientation)),
                        joint=list(map(float, s.joint)),
                        home_mm=float(math.dist(s.position, self.cell.home[0])),
                        frames=[F.flatten().tolist() for F in kin.link_frames(self.robot.model, s.joint)], camera=self._camera(s.joint))
        else:
            snap.update(servo=False, speed=None, position=None, orientation=None, joint=None, home_mm=None, frames=[],
                        camera=None)
        snap["plc"] = self._plc()
        g = self.cell.gripper
        if self._virtual() and hasattr(g, "snapshot") and s is not None:
            snap["vg"] = g.snapshot()
            snap["cloud"] = self._cloud[0] if self._cloud else 0
        return snap
