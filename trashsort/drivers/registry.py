"""설정(site.json) → 드라이버. --sim이면 로봇은 SimRobot, 카메라는 재생 폴더."""
from typing import Optional

from ..config import ConfigError, SiteConfig


def make_robot(cfg: SiteConfig, sim: bool):
    from .hcr3a import HCR3A_MODEL
    if sim:
        from .sim import SimRobot
        return SimRobot(HCR3A_MODEL)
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


def make_gripper(cfg: SiteConfig):
    from .gripper import FakeGripper, PlcGripper
    g = cfg.gripper
    if g["driver"] == "fake":
        return FakeGripper(float(g.get("delay", 0.3)))
    if g["driver"] == "plc":
        return PlcGripper(g["port"], int(g.get("slave", 1)), int(g.get("baud", 9600)))
    raise ConfigError(f"site.json의 gripper.driver: 모르는 이름 {g['driver']!r}")
