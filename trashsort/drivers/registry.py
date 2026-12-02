"""설정(site.json) → 드라이버. --sim이면 로봇은 SimRobot, 카메라는 재생 폴더."""
from typing import Optional

from ..config import ConfigError, SiteConfig


def sim_robot(cfg: SiteConfig):
    """장비 없이 쓰는 시뮬레이터 로봇: 현장 홈 관절(없으면 모델 기본 홈)에서 시작."""
    from .hcr3a import HCR3A_MODEL
    from .sim import SimRobot
    return SimRobot(HCR3A_MODEL, joint=list(cfg.home_joint) if cfg.home_joint else None)


def make_robot(cfg: SiteConfig, sim: bool):
    if sim:
        return sim_robot(cfg)
    from .hcr3a import HCR3ARobot
    r = cfg.robot
    return HCR3ARobot.connect(r["host"], float(r.get("speed", 0.2)), cfg.path(r["sdk_path"]),
                              cfg.path("logs"))


def make_camera(cfg: SiteConfig, replay: Optional[str]):
    if replay:
        from .sim import ReplayCamera
        return ReplayCamera(replay)
    from .mecheye import MechEyeCamera
    return MechEyeCamera(user_set=str(cfg.camera.get("user_set", "123")), serial=cfg.camera.get("serial"))


GRIPPER_IO = {"open_do": 0, "close_do": 1, "open_di": 0, "close_di": 1}     # 로봇 DO·DI 번호 기본값
GRIPPER_TIMEOUT = 2.0                                                        # 램프 확인 대기(초)


def gripper_io_settings(g: dict) -> dict:
    """site.json gripper(robot_io) → IoGripper 인자. 틀리면 ConfigError."""
    from .hcr3a_io import IO_COUNT
    out = {}
    for key, default in GRIPPER_IO.items():
        v = g.get(key, default)
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < IO_COUNT:
            raise ConfigError(f"site.json의 gripper.{key}: 0–{IO_COUNT - 1}의 정수여야 합니다({v!r})")
        out[key] = v
    if out["open_do"] == out["close_do"]:
        raise ConfigError(f"site.json의 gripper: 열기·닫기 DO 번호가 같습니다({out['open_do']})")
    if out["open_di"] == out["close_di"]:
        raise ConfigError(f"site.json의 gripper: 열림·닫힘 DI 번호가 같습니다({out['open_di']})")
    try:
        timeout = float(g.get("timeout", GRIPPER_TIMEOUT))
    except (TypeError, ValueError):
        timeout = 0.0
    if not 0 < timeout <= 30:
        raise ConfigError(f"site.json의 gripper.timeout: 0초보다 크고 30초 이하({g.get('timeout')!r})")
    out["timeout"] = timeout
    return out


def virtual_problem(g: dict, sim: bool) -> Optional[str]:
    """gripper.virtual(가상 그리퍼 운전) 설정 확인. 문제 없으면 None."""
    v = g.get("virtual", False)
    if not isinstance(v, bool):
        return f"site.json의 gripper.virtual: true 또는 false({v!r})"
    if v and not sim and g.get("driver") != "robot_io":
        return "가상 그리퍼 운전은 실물에서 그리퍼 신호(로봇 I/O → PLC)가 필요합니다"
    return None


def make_gripper(cfg: SiteConfig, sim: bool = False):
    """robot_io: 로봇 DO로 PLC에 명령하고 DI로 확인. sim이면 PLC 흉내(SimPlcIo)."""
    from .gripper import FakeGripper, IoGripper
    g = cfg.gripper
    if g["driver"] == "fake":
        return FakeGripper(float(g.get("delay", 0.3)))
    if g["driver"] == "robot_io":
        s = gripper_io_settings(g)
        nums = {k: s[k] for k in GRIPPER_IO}
        if sim:
            from .sim import SimPlcIo
            io = SimPlcIo(**nums)
        else:
            from .hcr3a_io import HCR3AIo
            io = HCR3AIo.connect(cfg.robot["host"], log_dir=cfg.path("logs"))
        return IoGripper(io, timeout=s["timeout"], **nums)
    raise ConfigError(f"site.json의 gripper.driver: 모르는 이름 {g['driver']!r}")
