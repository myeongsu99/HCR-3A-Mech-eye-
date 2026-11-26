"""현장 설정(site.json): 현장마다 바뀌는 값을 한 파일에 모은다. 상대 경로는 site.json이 있는 폴더 기준."""
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

REQUIRED = ("site", "robot", "camera", "gripper", "model", "home", "bins", "workspace")
DRIVERS = {"robot": ("hcr3a",), "camera": ("mecheye",), "gripper": ("fake", "plc")}
FILENAME = "site.json"


class ConfigError(Exception):
    """설정이 잘못됨. 문구에 고칠 곳(키·파일)을 담는다."""


@dataclass
class SiteConfig:
    folder: str
    site: str
    robot: dict
    camera: dict
    gripper: dict
    model: str                                   # 절대 경로
    home: Tuple[List[float], List[float]]        # (position, orientation)
    bins: Dict[str, dict]                        # {"can": {"point": [x, y, z], "rz": deg}, ...}
    workspace: dict

    def path(self, rel: str) -> str:
        """site 폴더 기준 절대 경로."""
        return os.path.normpath(os.path.join(self.folder, rel))


def _file_of(path: str) -> str:
    path = os.path.abspath(path)
    return path if path.lower().endswith(".json") else os.path.join(path, FILENAME)


def load_site(path: str, check_files: bool = True) -> SiteConfig:
    """path: site 폴더 또는 site.json."""
    file = _file_of(path)
    if not os.path.isfile(file):
        raise ConfigError(f"site.json을 찾을 수 없음 ({file})")
    with open(file, encoding="utf-8") as f:
        try:
            raw = json.load(f)
        except json.JSONDecodeError as e:
            raise ConfigError(f"site.json 형식 오류: {e} ({file})") from None
    for key in REQUIRED:
        if key not in raw:
            raise ConfigError(f"site.json의 {key}: 빠짐 ({file})")
    for part, names in DRIVERS.items():
        name = raw[part].get("driver")
        if name not in names:
            raise ConfigError(f"site.json의 {part}.driver: 모르는 이름 {name!r} — 쓸 수 있는 것: {', '.join(names)} ({file})")
    for key in ("position", "orientation"):
        if key not in raw["home"]:
            raise ConfigError(f"site.json의 home.{key}: 빠짐 ({file})")
    folder = os.path.dirname(file)
    cfg = SiteConfig(folder=folder, site=raw["site"], robot=raw["robot"], camera=raw["camera"],
                     gripper=raw["gripper"], model=os.path.normpath(os.path.join(folder, raw["model"])),
                     home=(list(raw["home"]["position"]), list(raw["home"]["orientation"])),
                     bins=raw["bins"], workspace=raw["workspace"])
    if check_files:
        checks = [("model", cfg.model)]
        if "hand_eye" in cfg.camera:
            checks.append(("camera.hand_eye", cfg.path(cfg.camera["hand_eye"])))
        for key, p in checks:
            if not os.path.isfile(p):
                raise ConfigError(f"site.json의 {key}: 파일 없음 ({p})")
    return cfg


def save_site(cfg: SiteConfig) -> None:
    """경로는 site 폴더 기준 상대 경로로 쓴다."""
    data = {"site": cfg.site, "robot": cfg.robot, "camera": cfg.camera, "gripper": cfg.gripper,
            "model": os.path.relpath(cfg.model, cfg.folder).replace("\\", "/"),
            "home": {"position": list(cfg.home[0]), "orientation": list(cfg.home[1])},
            "bins": cfg.bins, "workspace": cfg.workspace}
    with open(os.path.join(cfg.folder, FILENAME), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
