"""현장 설정 세션: 장비 연결, 단계 저장, 화면 명령. 화면 서버가 명령을 이 객체에 넘긴다.

로봇을 움직이는 명령은 화면 버튼으로만 들어오고, 운영 러너와 같은 정지 잠금(_lock, _stop_kind)을 쓴다.
"""
import math
import os
import threading
import time
from collections import deque
from datetime import datetime
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .. import config
from ..core import geometry as hm
from ..core import kin, motion, vision
from ..core.runner import _GuardedRobot, _Stopped
from ..core import cell
from . import board, checks, handeye, jog, report, state, teach

SPEED_MAX = 0.40
CAMERA_MESH = "nano-gl"


def default_connect(cfg: config.SiteConfig, sim: Optional[str]):
    """→ (robot, camera). sim이면 장비 없이."""
    from ..drivers import registry
    from ..drivers.hcr3a import HCR3A_MODEL
    if sim:
        from ..drivers.sim import ReplayCamera
        from .board import SimSetupCamera, load_truth
        robot = registry.sim_robot(cfg)
        truth = load_truth(sim)
        return robot, (SimSetupCamera(sim, robot, truth) if truth else ReplayCamera(sim))
    robot = registry.make_robot(cfg, False)
    try:
        return robot, registry.make_camera(cfg, None)
    except Exception:
        robot.close()
        raise


def default_gripper(cfg: config.SiteConfig, sim: Optional[str]):
    """gripper 설정 → 드라이버. robot_io는 sim이면 PLC 흉내, 아니면 로봇 I/O 연결."""
    from ..drivers import registry
    return registry.make_gripper(cfg, bool(sim))


def _jpeg(img) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def _version() -> str:
    from .. import __version__
    return __version__


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class SetupSession:
    def __init__(self, folder: str, sim: Optional[str] = None, connect=None, make_gripper=None):
        self.folder = os.path.abspath(folder)
        os.makedirs(self.folder, exist_ok=True)
        if not os.path.isfile(os.path.join(self.folder, config.FILENAME)):
            with open(os.path.join(self.folder, config.FILENAME), "w", encoding="utf-8") as f:
                f.write('{"site": "%s"}' % os.path.basename(self.folder).replace('"', ""))
        self.cfg = config.load_site(self.folder, check_files=False, partial=True)
        self.st = state.load_state(self.folder)
        self.sim = sim
        self._connect = connect or default_connect
        self._make_gripper = make_gripper or default_gripper
        self.robot = None
        self.camera = None
        self.gripper = None
        self._lock = threading.RLock()
        self._stop_kind: Optional[str] = None       # None | "pause" | "estop" (runner._GuardedRobot이 본다)
        self._latched = False
        self._state = "연결 안 됨"
        self._reason = ""
        self._logs = deque(maxlen=50)
        self._images: Dict[str, Tuple[int, bytes]] = {}
        self._img_n = 0
        self._worker: Optional[threading.Thread] = None
        self.guarded = None
        self.mover = None
        self.mount = self._load_mount()
        self.settle = 1.0                           # 도착 뒤 사진 찍기 전 기다림(초)
        self._he = {"done": 0, "total": 0, "result": None, "spec": None, "out_dir": None}
        self.c = cell.PickConfig(tip_offset=vision.TIP_OFFSET)
        self._ws = None                             # 5단계 사진: {"depth", "K", "T_cam", "table_z", "size"}
        self._outline = []                          # 마지막 사진의 작업대 위 테두리(3D)
        self._verify = {"a": None, "b_mm": None, "c": None, "summary": None}
        self._taught = set()                        # 이번에 가르친 담는 통(초안 값만으로는 4단계를 저장하지 않음)

    # ---------- 공통 ----------
    def log(self, text: str) -> None:
        with self._lock:
            self._logs.append(f"{datetime.now():%H:%M:%S} {text}")

    def _set(self, st: str, reason: str = "") -> None:
        with self._lock:
            self._state, self._reason = st, reason

    def _put_image(self, name: str, img) -> None:
        with self._lock:
            self._img_n += 1
            self._images[name] = (self._img_n, _jpeg(img))

    def image(self, name: str) -> Optional[bytes]:
        with self._lock:
            v = self._images.get(name)
        return v[1] if v else None

    def _load_mount(self):
        he = self.cfg.camera.get("hand_eye")
        if he and os.path.isfile(self.cfg.path(he)):
            return vision.load_mount(self.cfg.path(he))
        return None

    def _save(self, step: Optional[str] = None) -> None:
        config.save_site(self.cfg)
        if step and step != "verify":               # 앞 단계가 바뀌면 그 전 확인 결과는 버린다
            self._verify = {"a": None, "b_mm": None, "c": None, "summary": None}
        if step:
            self.st = state.mark_saved(self.st, step, _now())
            state.save_state(self.folder, self.st)
            self.log(f"{step} 저장")

    def close(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            self.estop()
            self.join(5.0)
        for dev in (self.robot, self.camera):
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
        if self.gripper is not None and hasattr(self.gripper, "disconnect"):
            try:
                self.gripper.disconnect()
            except Exception:
                pass
        self.robot = self.camera = self.gripper = None

    # ---------- 명령 ----------
    def command(self, name: str, args: dict) -> Tuple[bool, str]:
        fn = getattr(self, "_cmd_" + name, None)
        if fn is None:
            return False, f"모르는 명령: {name}"
        return fn(args or {})

    def _cmd_estop(self, args):
        return self.estop()

    def _cmd_reset(self, args):
        return self.reset()

    def _cmd_stop(self, args):
        return self.pause("사람이 정지")

    def _cmd_connect(self, args):
        if self._state not in ("연결 안 됨", "준비"):
            return False, f"지금은 연결할 수 없음({self._state})"
        robot = dict(args.get("robot") or {})
        camera = dict(args.get("camera") or {})
        try:
            speed = float(robot.get("speed", 0.2))
        except (TypeError, ValueError):
            return False, "속도 배율이 숫자가 아닙니다"
        if not 0 < speed <= SPEED_MAX:
            return False, f"속도 배율은 {SPEED_MAX:g} 이하"
        robot["speed"] = speed
        gripper = dict(args.get("gripper") or self.cfg.gripper or {"driver": "fake"})
        for part, value in (("robot", robot), ("camera", camera), ("gripper", gripper)):
            if value.get("driver") not in config.DRIVERS[part]:
                return False, f"{part}.driver: 모르는 이름 {value.get('driver')!r}"
        from ..drivers import registry
        why = registry.virtual_problem(gripper, bool(self.sim))
        if why:
            return False, why.replace("site.json의 ", "")
        if gripper["driver"] == "robot_io":
            try:
                registry.gripper_io_settings(gripper)
            except config.ConfigError as exc:
                return False, str(exc).replace("site.json의 ", "")
        model = str(args.get("model") or "")
        model_abs = os.path.normpath(os.path.join(self.folder, model)) if model else ""
        if not model_abs or not os.path.isfile(model_abs):
            return False, f"인식 모델 파일이 없습니다: {model or '(비어 있음)'}"
        for key in ("mount", "hand_eye"):                  # 손눈 보정 결과는 2단계에서
            if key in self.cfg.camera:
                camera.setdefault(key, self.cfg.camera[key])
        cfg = config.SiteConfig(folder=self.folder, site=str(args.get("site") or self.cfg.site), robot=robot,
                                camera=camera, gripper=gripper, model=model_abs, home=self.cfg.home,
                                bins=self.cfg.bins, workspace=self.cfg.workspace, home_joint=self.cfg.home_joint)
        self.close()
        self._set("연결 안 됨", "연결 중")
        try:
            self.robot, self.camera = self._connect(cfg, self.sim)
        except Exception as exc:
            self.robot = self.camera = None
            self._set("연결 안 됨", str(exc))
            self.log(f"연결 실패: {exc}")
            return False, str(exc)
        try:
            self.gripper = self._make_gripper(cfg, self.sim)
        except Exception as exc:
            self.close()
            msg = f"그리퍼 연결 실패: {exc}"
            self._set("연결 안 됨", msg)
            self.log(msg)
            return False, msg
        def key(c):
            cam = {k: v for k, v in c.camera.items() if k not in ("mount", "hand_eye")}
            return (c.site, c.robot, cam, os.path.normcase(c.model))
        changed = "connect" not in self.st["saved"] or key(cfg) != key(self.cfg)
        self.cfg = cfg
        self.guarded = _GuardedRobot(self, self.robot)
        self.mover = motion.Mover(self.guarded, stop_requested=self._stopping)
        self._save("connect" if changed else None)      # 같은 설정으로 다시 연결하면 뒤 단계는 그대로
        self._set("준비", "연결됨")
        try:
            self._put_image("camera", self.camera.capture().rgb)
        except Exception as exc:                            # 사진은 보조 정보: 연결은 유지
            self.log(f"카메라 사진 실패: {exc}")
        return True, "연결됨"

    # ---------- 그리퍼 ----------
    def _cmd_gripper_open(self, args):
        return self._gripper_check("open")

    def _cmd_gripper_close(self, args):
        return self._gripper_check("close")

    def _gripper_check(self, kind: str) -> Tuple[bool, str]:
        """그리퍼를 열고(닫고) PLC 램프 신호(DI)로 확인한다. 로봇은 움직이지 않는다."""
        if self.robot is None or self.gripper is None:
            return False, "먼저 1단계에서 연결하세요"
        if self._state != "준비":
            return False, f"지금은 할 수 없음({self._state})"
        if not hasattr(self.gripper, "state"):
            return True, "가짜 그리퍼: 확인할 신호가 없습니다(그리퍼 신호를 '로봇 I/O'로 하면 PLC 램프로 확인)"
        name = "열림" if kind == "open" else "닫힘"
        t0 = time.monotonic()
        try:
            if kind == "open":
                self.gripper.open(80.0)
            else:
                self.gripper.close("strong")
        except Exception as exc:
            self.log(str(exc))
            return False, str(exc)
        msg = f"그리퍼 {name} 확인 ({time.monotonic() - t0:.1f}초)"
        self.log(msg)
        return True, msg

    def _gripper_snapshot(self) -> dict:
        g = self.gripper
        driver = (self.cfg.gripper or {}).get("driver", "fake")
        if g is None:
            return {"driver": driver, "state": "연결 안 됨", "di": [], "do": []}
        if not hasattr(g, "state"):
            return {"driver": "fake", "state": "가짜(신호 없음)", "di": [], "do": []}
        try:
            return {"driver": "robot_io", "state": g.state(), "di": g.io.di()[:8], "do": g.io.do()[:8]}
        except Exception as exc:
            return {"driver": "robot_io", "state": f"오류: {exc}", "di": [], "do": []}

    # ---------- 움직임 ----------
    def _stopping(self) -> bool:
        return self._stop_kind is not None

    def _ready_to_move(self) -> Optional[str]:
        """움직일 수 없으면 사유."""
        if self.robot is None:
            return "로봇이 연결되지 않았습니다"
        if self._latched:
            return "긴급정지 중입니다. 해제한 뒤 다시 하세요"
        if self._state != "준비":
            return f"이동 중이라 무시했습니다({self._state})"
        return None

    def _launch(self, fn, label: str) -> Tuple[bool, str]:
        """작업 스레드에서 fn(). 정지·긴급정지·이동 이상이면 멈추고 사유를 남긴다."""
        with self._lock:
            why = self._ready_to_move()
            if why:
                return False, why
            self._stop_kind = None
            self._set("실행", label)
            self._worker = threading.Thread(target=self._work, args=(fn, label), daemon=True)
            self._worker.start()
        return True, label

    def _work(self, fn, label: str) -> None:
        try:
            fn()
            done, reason = "준비", f"{label} 끝"
        except (motion.Abort, _Stopped) as exc:
            done, reason = "준비", str(exc) or "멈춤"
            self.log(f"{label}: {reason}")
        except Exception as exc:                    # 계산 오류 등: 멈추고 알린다
            if self.robot is not None:
                self.robot.stop()
            done, reason = "준비", f"{label} 오류: {exc}"
            self.log(reason)
        with self._lock:
            if self._stop_kind == "estop":
                return                              # 긴급정지 상태 그대로
            if self._stop_kind == "pause":
                reason = self._reason
            self._stop_kind = None
            if self.robot is None or self.robot.state() is None:
                done, reason = "연결 안 됨", "로봇 연결 끊김"
            self._set(done, reason)

    def _move_to(self, T) -> None:
        self.mover.move(*hm.T_to_pose(T))

    def _move_joint(self, q) -> None:
        motion.move_joint_wait(self.guarded, q, stop_requested=self._stopping)

    def _cmd_jog(self, args):
        kind, axis, step = args.get("kind"), args.get("axis"), args.get("step")
        if not jog.step_ok(kind, axis, step):
            return False, f"조그 간격이 맞지 않습니다({kind} {axis} {step})"
        why = self._ready_to_move()
        if why:
            return False, why
        s = self.robot.state()
        if s is None:
            return False, "로봇 연결 끊김"
        step = float(step)
        if kind == "linear":
            T = jog.linear_target(s, axis, step)
            problems = jog.linear_problems(self.robot.model, s, T)
            run = lambda: self._move_to(T)          # noqa: E731
        else:
            q = jog.joint_target(s, axis, step)
            problems = jog.joint_problems(self.robot.model, q)
            run = lambda: self._move_joint(q)       # noqa: E731
        if problems:
            return False, problems[0]
        return self._launch(run, "조그")

    # ---------- 2 손눈 보정 ----------
    def _board_scene(self, on: bool) -> None:
        """장비 없이(--sim): 합성 카메라에 보정판을 놓거나 치운다. 실물에서는 엔지니어가 보정판을 놓는다."""
        fn = getattr(self.camera, "set_board", None)
        if fn is not None:
            fn(on)

    def _spec(self, args):
        try:
            six = float(args.get("six_mm"))
        except (TypeError, ValueError):
            return None
        return board.spec_from_six(six) if 60.0 <= six <= 300.0 else None

    def _look_board(self, spec):
        self._board_scene(True)
        try:
            f = self.camera.capture()
        finally:
            self._board_scene(False)
        d = board.detect(f.rgb, spec, self.camera.K, getattr(self.camera, "dist", None))
        img = f.rgb.copy()
        for u, v in d.get("px", []):
            cv2.circle(img, (int(u), int(v)), 6, (0, 200, 255), 2)
        cv2.putText(img, f"corners {d['corners']}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 200, 255), 3)
        self._put_image("preview", img)
        return d

    def _cmd_board_preview(self, args):
        spec = self._spec(args)
        if spec is None:
            return False, "보정판 칸 6개 길이(mm)를 60–300 사이로 입력하세요"
        if self.camera is None:
            return False, "카메라가 연결되지 않았습니다"
        d = self._look_board(spec)
        ok = d["corners"] >= handeye.MIN_CORNERS
        return True, f"코너 {d['corners']}개" + ("" if ok else f" — {handeye.MIN_CORNERS}개 이상 보이게 옮기세요")

    def _cmd_handeye_start(self, args):
        spec = self._spec(args)
        if spec is None:
            return False, "보정판 칸 6개 길이(mm)를 60–300 사이로 입력하세요"
        why = self._ready_to_move()
        if why:
            return False, why
        d = self._look_board(spec)
        if d["corners"] < handeye.MIN_CORNERS:
            return False, f"보정판 코너가 {d['corners']}개뿐입니다(최소 {handeye.MIN_CORNERS}). 보정판이 화면 가운데 오게 옮기세요"
        out_dir = os.path.join(self.folder, "calib", datetime.now().strftime("%Y%m%d_%H%M%S"))
        with self._lock:
            self._he = {"done": 0, "total": 0, "result": None, "spec": spec, "out_dir": out_dir}

        def progress(done, total):
            with self._lock:
                self._he["done"], self._he["total"] = done, total

        def run():
            self._board_scene(True)
            try:
                data = handeye.collect(self.robot, self.camera, spec, self.mover, out_dir, settle=self.settle,
                                       log=self.log, progress=progress)
            finally:
                self._board_scene(False)
            r = handeye.solve(data)
            with self._lock:
                self._he["result"] = r
            self.log(f"손눈 보정: {r['mount']}, 흩어짐 {r['spread_mm']:.2f}mm / {r['spread_deg']:.2f}° "
                     f"→ {'합격' if r['passed'] else '불합격'}")
        return self._launch(run, "손눈 보정 수집")

    def _cmd_handeye_save(self, args):
        r = self._he["result"]
        if r is None:
            return False, "저장할 손눈 보정 결과가 없습니다. 먼저 수집하세요"
        if self._state == "실행":
            return False, "이동 중에는 저장할 수 없습니다"
        handeye.write_hand_eye(os.path.join(self.folder, "hand_eye.json"), r)
        handeye.write_hand_eye(os.path.join(self._he["out_dir"], "hand_eye_result.json"), r)
        self.cfg.camera["mount"] = r["mount"]
        self.cfg.camera["hand_eye"] = "hand_eye.json"
        self.mount = self._load_mount()
        self._save("handeye")
        return True, "손눈 보정 저장" + ("" if r["passed"] else " (불합격 — 6단계 확인이 막힙니다)")

    def _handeye_snapshot(self) -> dict:
        he = self._he
        r = he["result"]
        out = {"done": he["done"], "total": he["total"], "result": None}
        if r is not None:
            pos, ori = hm.T_to_pose(r["X"])
            out["result"] = {"mount": r["mount"], "method": r["method"], "spread_mm": r["spread_mm"],
                             "spread_deg": r["spread_deg"], "passed": r["passed"], "samples": r["samples"],
                             "position": pos, "orientation": ori,
                             "worst": sorted(r["per_pose"], key=lambda p: -p["mm"])[:3]}
        return out

    def _board_snapshot(self):
        r, spec = self._he["result"], self._he["spec"]
        if r is None or spec is None:
            return None
        w, h = spec.size_mm
        return {"T": np.asarray(r["board_T"]).flatten().tolist(), "w": w, "h": h}

    # ---------- 3 홈 · 4 담는 통 · 5 작업대 ----------
    def _need(self, step: str) -> Optional[str]:
        if step not in state.open_steps(self.st):
            return "앞 단계를 먼저 저장하세요"
        if self.robot is None:
            return "로봇이 연결되지 않았습니다"
        if self._state == "실행":
            return "이동 중입니다"
        if self.robot.state() is None:
            return "로봇 연결 끊김"
        return None

    def _cam_pose(self, s):
        return vision.camera_T(s.position, s.orientation, s.joint[5], self.mount) if self.mount else None

    def _cmd_capture(self, args):
        if self.camera is None:
            return False, "카메라가 연결되지 않았습니다"
        f = self.camera.capture()
        self._put_image("camera", f.rgb)
        s = self.robot.state() if self.robot is not None else None
        T = self._cam_pose(s) if s is not None else None
        if T is not None:
            z = self.cfg.workspace.get("table", {}).get("z", -13.0)
            self._outline = teach.photo_outline(self.camera.K, (f.rgb.shape[1], f.rgb.shape[0]), T, z)
        return True, "사진"

    def _cmd_set_home(self, args):
        why = self._need("home")
        if why:
            return False, why
        s = self.robot.state()
        problems = teach.home_problems(self.robot.model, s, self.mount)
        if problems:
            return False, problems[0]
        self.cfg.home = (list(map(float, s.position)), list(map(float, s.orientation)))
        self.cfg.home_joint = list(map(float, s.joint))
        self._save("home")
        return True, "홈 저장"

    def _bins_complete(self) -> bool:
        ws = self.cfg.workspace
        if "bins" in self.st.get("draft", []) and not set(cell.FORCE) <= self._taught:
            return False
        return all(k in self.cfg.bins for k in cell.FORCE) and "bin_size" in ws and "bin_h" in ws

    def _cmd_teach_bin(self, args):
        why = self._need("bins")
        if why:
            return False, why
        cls = args.get("cls")
        if cls not in cell.FORCE:
            return False, f"모르는 통: {cls}"
        s = self.robot.state()
        b = cell.Bin(teach.tool_tip(s.position, s.orientation, self.c), float(s.orientation[2]))
        problems = teach.bin_problems(self.robot.model, self.cfg.home, self.cfg.home_joint, cls, b, self.c, self.mount)
        if problems:
            return False, problems[0]
        self.cfg.bins[cls] = {"point": [round(float(v), 2) for v in b.point], "rz": round(b.rz, 2)}
        self._taught.add(cls)
        self._save("bins" if self._bins_complete() else None)
        return True, f"{cls} 통 기록 ({', '.join(f'{v:.1f}' for v in b.point)})"

    def _cmd_bin_dims(self, args):
        try:
            size, h = float(args.get("bin_size")), float(args.get("bin_h"))
        except (TypeError, ValueError):
            return False, "통 크기·높이를 숫자로 입력하세요"
        if not (50 <= size <= 600 and 20 <= h <= 600):
            return False, "통 크기 50–600mm, 높이 20–600mm"
        self.cfg.workspace["bin_size"], self.cfg.workspace["bin_h"] = size, h
        self._save("bins" if self._bins_complete() and "bins" in state.open_steps(self.st) else None)
        return True, "통 크기 저장"

    def _cmd_go_home(self, args):
        if self.cfg.home is None:
            return False, "홈이 아직 없습니다(3단계)"
        why = self._ready_to_move()
        if why:
            return False, why
        home_T = hm.pose_to_T(*self.cfg.home)
        home_q = self.cfg.home_joint or self.robot.model.home_joint

        def run():
            s = self.robot.state()
            steps = hm.interpolate(hm.pose_to_T(s.position, s.orientation), home_T, 0.0, motion.STEP_MM, motion.STEP_DEG)
            problems, _ = kin.check_poses(self.robot.model, steps, s.joint, kin.LINEAR_JOINT_STEP)
            if problems:                            # 직선이 안 되면 관절로(한 번에 20° 이하) 뒤 직선 마무리
                self.log(f"홈: 직선 안 됨({problems[0]}) → 관절 이동")
                for q in motion.joint_steps(s.joint, home_q):
                    self._move_joint(q)
                s = self.robot.state()
                steps = hm.interpolate(hm.pose_to_T(s.position, s.orientation), home_T, 0.0,
                                       motion.STEP_MM, motion.STEP_DEG)
            for T in steps:
                self._move_to(T)
        return self._launch(run, "홈으로")

    def _at_home(self, s) -> bool:
        return self.cfg.home is not None and math.dist(s.position, self.cfg.home[0]) <= cell.AT_HOME_MM

    def _cmd_workspace_photo(self, args):
        why = self._need("workspace")
        if why:
            return False, why
        s = self.robot.state()
        if not self._at_home(s):
            return False, "먼저 홈으로 옮기세요"
        f = self.camera.capture()
        T = self._cam_pose(s)
        try:
            z = teach.table_z(f.depth, self.camera.K, T)
        except ValueError as exc:
            return False, f"작업대 면을 찾지 못했습니다: {exc}"
        size = (f.rgb.shape[1], f.rgb.shape[0])
        self._ws = {"depth": f.depth, "K": np.asarray(self.camera.K, float), "T_cam": T, "table_z": z, "size": size}
        self._outline = teach.photo_outline(self.camera.K, size, T, z)
        self._put_image("workspace", f.rgb)
        return True, f"작업대 높이 {z:.1f}mm"

    def _cmd_workspace_save(self, args):
        why = self._need("workspace")
        if why:
            return False, why
        if self._ws is None:
            return False, "먼저 [사진 찍기]"
        try:
            sb = teach.source_bin_from_corners(args.get("corners") or [], self._ws["depth"], self._ws["K"],
                                               self._ws["T_cam"], self._ws["table_z"])
            sb["h"] = float(args.get("source_h"))
            t = {k: float((args.get("table") or {})[k]) for k in ("x0", "x1", "y0", "y1")}
        except (TypeError, ValueError, KeyError) as exc:
            return False, f"입력을 확인하세요: {exc}"
        t["z"] = round(self._ws["table_z"], 1)
        self.cfg.workspace["table"], self.cfg.workspace["source_bin"] = t, sb
        self._save("workspace")
        return True, f"집는 통 ({sb['x']}, {sb['y']}) {sb['deg']}°, {sb['w']} × {sb['l']}mm"

    # ---------- 6 확인 ----------
    def _verify_ready(self) -> Optional[str]:
        why = self._need("verify")
        if why:
            return why
        he = report._hand_eye(self.cfg)
        if he is None or not he["passed"]:
            return "손눈 보정이 불합격입니다. 2단계를 다시 하세요"
        if not self._at_home(self.robot.state()):
            return "먼저 홈으로 옮기세요"
        return None

    def _cmd_verify_a_photo(self, args):
        why = self._verify_ready()
        if why:
            return False, why
        from ..drivers.gripper import FakeGripper
        c = cell.PickCell(self.robot, self.camera, FakeGripper(0.0), self.c, cell.bins_from_config(self.cfg.bins),
                          self.cfg.home, self.mount, self.cfg.model, 0.5, log=self.log, home_joint=self.cfg.home_joint)

        def run():
            s = self.robot.state()
            shot = c.shoot()
            img, counts = checks.overlay(shot, np.asarray(self.camera.K, float), self._cam_pose(s), self.cfg.workspace)
            self._put_image("verify_a", img)
            with self._lock:
                self._verify["summary"] = counts
        return self._launch(run, "확인 a: 홈 사진 분석 중(약 6초, 처음 한 번은 약 20초)")

    def _cmd_verify_a(self, args):
        if self._need("verify"):
            return False, self._need("verify")
        if self._verify["summary"] is None:
            return False, "먼저 [사진 찍고 분석]으로 홈 사진을 보세요"
        self._verify["a"] = "맞음" if args.get("ok") else "다름"
        self._finish_verify()
        return True, f"확인 a: {self._verify['a']}"

    def _cmd_verify_b_start(self, args):
        spec = self._spec(args)
        if spec is None:
            return False, "보정판 칸 6개 길이(mm)를 60–300 사이로 입력하세요"
        why = self._verify_ready() or self._ready_to_move()
        if why:
            return False, why
        s = self.robot.state()
        self._board_scene(True)
        try:
            frame = self.camera.capture()
        finally:
            self._board_scene(False)
        origin = checks.board_origin(frame, spec, self.camera.K, self._cam_pose(s), getattr(self.camera, "dist", None))
        if origin is None:
            return False, "보정판을 찾지 못했습니다. 보정판을 작업대(카메라 아래)에 놓으세요"
        pos, ori = checks.point_pose(origin, self.cfg.home[1], self.c)
        steps = hm.interpolate(hm.pose_to_T(s.position, s.orientation), hm.pose_to_T(pos, ori), 0.0,
                               motion.STEP_MM, motion.STEP_DEG)
        for T in steps:
            problems = jog.linear_problems(self.robot.model, s, T)
            if problems:
                return False, f"가리키는 자세로 갈 수 없습니다: {problems[0]}"

        def run():
            for T in steps:
                self._move_to(T)
            self.log(f"확인 b: 도구 끝이 보정판 모서리 ({', '.join(f'{v:.1f}' for v in origin)}) 위 "
                     f"{checks.POINT_HOVER:.0f}mm — 자로 어긋남을 재어 입력하세요")
        return self._launch(run, "확인 b: 가리키기")

    def _cmd_verify_b(self, args):
        if self._need("verify"):
            return False, self._need("verify")
        try:
            mm = float(args.get("error_mm"))
        except (TypeError, ValueError):
            return False, "어긋남(mm)을 숫자로 입력하세요"
        if not 0 <= mm < 1000:
            return False, "어긋남(mm)을 0 이상으로 입력하세요"
        self._verify["b_mm"] = mm
        self._finish_verify()
        return True, f"확인 b: {mm:.1f}mm " + ("합격" if mm <= checks.POINT_PASS_MM else "불합격")

    def _cmd_verify_c_start(self, args):
        why = self._verify_ready() or self._ready_to_move()
        if why:
            return False, why
        bins = cell.bins_from_config(self.cfg.bins)
        table_z = self.cfg.workspace["table"]["z"]
        home_q = self.cfg.home_joint or self.robot.model.home_joint
        home_T = hm.pose_to_T(*self.cfg.home)

        def back_home():
            s = self.robot.state()
            for T in hm.interpolate(hm.pose_to_T(s.position, s.orientation), home_T, 0.0, motion.STEP_MM,
                                    motion.STEP_DEG):
                self._move_to(T)

        def run():
            result = {}
            with self._lock:
                self._verify["c"] = result
            for cls in report.BIN_NAMES:
                steps, problems = checks.visit_steps(cls, bins, self.cfg.workspace["source_bin"], table_z,
                                                     self.cfg.home, self.c, self.mount, home_q, self.robot.model)
                if problems:
                    result[cls] = f"경로 문제: {problems[0]}"
                    continue
                try:
                    for st in steps:
                        for T in st.poses:
                            self._move_to(T)
                    result[cls] = "도착"
                except motion.Rejected as exc:
                    result[cls] = f"거부: {exc}"
                    self.log(f"확인 c: {cls} 거부({exc}) → 홈으로")
                    back_home()
                self.log(f"확인 c: {cls} {result[cls]}")
            self._finish_verify()
        return self._launch(run, "확인 c: 담는 통 돌기")

    def _finish_verify(self) -> None:
        v = self._verify
        if v["a"] is None or v["b_mm"] is None or v["c"] is None or len(v["c"]) < len(report.BIN_NAMES):
            return
        self._save("verify")
        r = report.build(self.folder, self.cfg, self.st, v, _version())
        report.write(self.folder, r)
        self.log("설정 보고서: " + ("합격" if r["passed"] else "불합격 — " + r["reasons"][0]))

    def join(self, timeout: Optional[float] = None) -> None:
        w = self._worker
        if w is not None:
            w.join(timeout)

    # ---------- 정지 ----------
    def pause(self, reason: str = "사람이 정지"):
        with self._lock:
            if self._state != "실행":
                return False, "움직이는 중이 아님"
            self._stop_kind = "pause"
            self._reason = reason
        if self.robot is not None:
            self.robot.stop()
        self.log(reason)
        return True, reason

    def estop(self):
        with self._lock:
            self._latched = True
            self._stop_kind = "estop"
            self._set("긴급정지", "긴급정지 버튼 — 해제 전에는 움직이지 않음")
        if self.robot is not None:
            self.robot.stop()
        self.log("긴급정지")
        return True, "긴급정지"

    def reset(self):
        with self._lock:
            if self._state != "긴급정지":
                return False, "긴급정지 상태가 아님"
            self._latched = False
            self._stop_kind = None
            self._set("준비" if self.robot is not None else "연결 안 됨", "긴급정지 해제")
        self.log("긴급정지 해제")
        return True, "해제"

    # ---------- 화면 ----------
    def _camera_frame(self, joint):
        if self.mount is None:
            return None
        X, sign = self.mount
        return (vision.hand_T(kin.link_frames(self.robot.model, joint)[6], joint[5], sign) @ X).flatten().tolist()

    def snapshot(self) -> dict:
        s = self.robot.state() if self.robot is not None else None
        with self._lock:
            st = self.st
            snap = {"source": "가상" if self.sim else "실물", "state": self._state, "reason": self._reason,
                    "latched": self._latched, "connected": s is not None,
                    "steps": {k: state.label(st, k) for k in state.STEPS},
                    "site": {"site": self.cfg.site, "robot": self.cfg.robot, "camera": self.cfg.camera,
                             "gripper": self.cfg.gripper,
                             "model": config.rel_or_abs(self.cfg.model, self.folder) if self.cfg.model else "",
                             "home": None if self.cfg.home is None else
                             {"position": self.cfg.home[0], "orientation": self.cfg.home[1]},
                             "bins": self.cfg.bins, "workspace": self.cfg.workspace},
                    "log": list(self._logs), "images": {k: v[0] for k, v in self._images.items()},
                    "handeye": self._handeye_snapshot(), "board": self._board_snapshot(),
                    "gripper": self._gripper_snapshot(),
                    "marks": {"lines": [self._outline]} if self._outline else None,
                    "table_z": None if self._ws is None else self._ws["table_z"],
                    "verify": {k: v for k, v in self._verify.items()}, "report": report.read(self.folder),
                    "workspace": self.cfg.workspace,
                    "bins": {k: list(map(float, b["point"])) for k, b in self.cfg.bins.items() if "point" in b},
                    "meshes": {"robot": self.robot.model.name if self.robot is not None else "hcr3a",
                               "camera": CAMERA_MESH}}
        if s is not None:
            snap.update(servo=bool(getattr(s, "servo_on", True)), speed=getattr(s, "speed", None),
                        warnings=list(s.warnings), position=list(map(float, s.position)),
                        orientation=list(map(float, s.orientation)), joint=list(map(float, s.joint)),
                        frames=[F.flatten().tolist() for F in kin.link_frames(self.robot.model, s.joint)],
                        camera=self._camera_frame(s.joint),
                        tool_tip=teach.tool_tip(s.position, s.orientation, self.c).tolist(),
                        home_mm=None if self.cfg.home is None else float(math.dist(s.position, self.cfg.home[0])))
        else:
            snap.update(servo=False, speed=None, warnings=[], position=None, orientation=None, joint=None,
                        frames=[], camera=None, home_mm=None)
        return snap
