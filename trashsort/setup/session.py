"""현장 설정 세션: 장비 연결, 단계 저장, 화면 명령. 화면 서버가 명령을 이 객체에 넘긴다.

로봇을 움직이는 명령은 화면 버튼으로만 들어오고, 운영 러너와 같은 정지 잠금(_lock, _stop_kind)을 쓴다.
"""
import math
import os
import threading
from collections import deque
from datetime import datetime
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .. import config
from ..core import kin, vision
from . import state

SPEED_MAX = 0.25
CAMERA_MESH = "nano-gl"


def default_connect(cfg: config.SiteConfig, sim: Optional[str]):
    """→ (robot, camera). sim이면 장비 없이."""
    from ..drivers import registry
    from ..drivers.hcr3a import HCR3A_MODEL
    if sim:
        from ..drivers.sim import ReplayCamera, SimRobot
        return SimRobot(HCR3A_MODEL), ReplayCamera(sim)
    robot = registry.make_robot(cfg, False)
    try:
        return robot, registry.make_camera(cfg, None)
    except Exception:
        robot.close()
        raise


def _jpeg(img) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class SetupSession:
    def __init__(self, folder: str, sim: Optional[str] = None, connect=None):
        self.folder = os.path.abspath(folder)
        os.makedirs(self.folder, exist_ok=True)
        if not os.path.isfile(os.path.join(self.folder, config.FILENAME)):
            with open(os.path.join(self.folder, config.FILENAME), "w", encoding="utf-8") as f:
                f.write('{"site": "%s"}' % os.path.basename(self.folder).replace('"', ""))
        self.cfg = config.load_site(self.folder, check_files=False, partial=True)
        self.st = state.load_state(self.folder)
        self.sim = sim
        self._connect = connect or default_connect
        self.robot = None
        self.camera = None
        self._lock = threading.RLock()
        self._stop_kind: Optional[str] = None       # None | "pause" | "estop" (runner._GuardedRobot이 본다)
        self._latched = False
        self._state = "연결 안 됨"
        self._reason = ""
        self._logs = deque(maxlen=50)
        self._images: Dict[str, Tuple[int, bytes]] = {}
        self._img_n = 0
        self.mount = self._load_mount()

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
        if step:
            self.st = state.mark_saved(self.st, step, _now())
            state.save_state(self.folder, self.st)
            self.log(f"{step} 저장")

    def close(self) -> None:
        for dev in (self.robot, self.camera):
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
        self.robot = self.camera = None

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
        for part, value in (("robot", robot), ("camera", camera)):
            if value.get("driver") not in config.DRIVERS[part]:
                return False, f"{part}.driver: 모르는 이름 {value.get('driver')!r}"
        model = str(args.get("model") or "")
        model_abs = os.path.normpath(os.path.join(self.folder, model)) if model else ""
        if not model_abs or not os.path.isfile(model_abs):
            return False, f"인식 모델 파일이 없습니다: {model or '(비어 있음)'}"
        for key in ("mount", "hand_eye"):                  # 손눈 보정 결과는 2단계에서
            if key in self.cfg.camera:
                camera.setdefault(key, self.cfg.camera[key])
        cfg = config.SiteConfig(folder=self.folder, site=str(args.get("site") or self.cfg.site), robot=robot,
                                camera=camera, gripper={"driver": "fake"}, model=model_abs, home=self.cfg.home,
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
        self.cfg = cfg
        self._save("connect")
        self._set("준비", "연결됨")
        try:
            self._put_image("camera", self.camera.capture().rgb)
        except Exception as exc:                            # 사진은 보조 정보: 연결은 유지
            self.log(f"카메라 사진 실패: {exc}")
        return True, "연결됨"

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
                             "model": os.path.relpath(self.cfg.model, self.folder).replace("\\", "/")
                             if self.cfg.model else "",
                             "home": None if self.cfg.home is None else
                             {"position": self.cfg.home[0], "orientation": self.cfg.home[1]},
                             "bins": self.cfg.bins, "workspace": self.cfg.workspace},
                    "log": list(self._logs), "images": {k: v[0] for k, v in self._images.items()},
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
                        home_mm=None if self.cfg.home is None else float(math.dist(s.position, self.cfg.home[0])))
        else:
            snap.update(servo=False, speed=None, warnings=[], position=None, orientation=None, joint=None,
                        frames=[], camera=None, home_mm=None)
        return snap
