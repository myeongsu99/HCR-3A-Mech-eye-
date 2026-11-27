"""현장 설정(site.json): 현장마다 바뀌는 값을 한 파일에 모은다. 상대 경로는 site.json이 있는 폴더 기준."""
import copy
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

REQUIRED = ("site", "robot", "camera", "gripper", "model", "home", "bins", "workspace")
DRIVERS = {"robot": ("hcr3a",), "camera": ("mecheye",), "gripper": ("fake", "robot_io")}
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
    home: Optional[Tuple[List[float], List[float]]]   # (position, orientation). 설정 중(partial)에는 None일 수 있음
    bins: Dict[str, dict]                        # {"can": {"point": [x, y, z], "rz": deg}, ...}
    workspace: dict
    home_joint: Optional[List[float]] = None     # 홈 관절(deg). 없으면 로봇 모델의 기본 홈 관절

    def path(self, rel: str) -> str:
        """site 폴더 기준 절대 경로."""
        return os.path.normpath(os.path.join(self.folder, rel))


def _file_of(path: str) -> str:
    path = os.path.abspath(path)
    return path if path.lower().endswith(".json") else os.path.join(path, FILENAME)


EMPTY = {"site": "", "robot": {}, "camera": {}, "gripper": {}, "model": "", "home": None, "bins": {}, "workspace": {}}


def load_site(path: str, check_files: bool = True, partial: bool = False) -> SiteConfig:
    """path: site 폴더 또는 site.json. partial이면 빠진 키를 빈 값으로 두고 있는 값만 검사한다(현장 설정 도구)."""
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
            if not partial:
                raise ConfigError(f"site.json의 {key}: 빠짐 ({file})")
            raw[key] = copy.deepcopy(EMPTY[key])    # 키마다 새 빈 값(같은 사전을 나눠 쓰지 않게)
    for part, names in DRIVERS.items():
        if partial and not raw[part]:
            continue
        name = raw[part].get("driver")
        if name not in names:
            raise ConfigError(f"site.json의 {part}.driver: 모르는 이름 {name!r} — 쓸 수 있는 것: {', '.join(names)} ({file})")
    home = None
    if raw["home"] is not None:
        for key in ("position", "orientation"):
            if key not in raw["home"]:
                raise ConfigError(f"site.json의 home.{key}: 빠짐 ({file})")
        home = (list(raw["home"]["position"]), list(raw["home"]["orientation"]))
    joint = raw["home"].get("joint") if raw["home"] else None
    folder = os.path.dirname(file)
    model = os.path.normpath(os.path.join(folder, raw["model"])) if raw["model"] else ""
    cfg = SiteConfig(folder=folder, site=raw["site"], robot=raw["robot"], camera=raw["camera"],
                     gripper=raw["gripper"], model=model, home=home, bins=raw["bins"], workspace=raw["workspace"],
                     home_joint=list(joint) if joint is not None else None)
    if check_files:
        checks = [("model", cfg.model)] if cfg.model else []
        if "hand_eye" in cfg.camera:
            checks.append(("camera.hand_eye", cfg.path(cfg.camera["hand_eye"])))
        for key, p in checks:
            if not os.path.isfile(p):
                raise ConfigError(f"site.json의 {key}: 파일 없음 ({p})")
    return cfg


def rel_or_abs(path: str, folder: str) -> str:
    """site 폴더 기준 상대 경로. 다른 드라이브라 상대 경로가 없으면 절대 경로(슬래시)."""
    try:
        return os.path.relpath(path, folder).replace("\\", "/")
    except ValueError:
        return os.path.abspath(path).replace("\\", "/")


def save_site(cfg: SiteConfig) -> None:
    """경로는 site 폴더 기준 상대 경로로 쓴다."""
    data = {"site": cfg.site, "robot": cfg.robot, "camera": cfg.camera, "gripper": cfg.gripper,
            "model": rel_or_abs(cfg.model, cfg.folder) if cfg.model else "",
            "bins": cfg.bins, "workspace": cfg.workspace}
    if cfg.home is not None:
        data["home"] = {"position": list(cfg.home[0]), "orientation": list(cfg.home[1])}
        if cfg.home_joint is not None:
            data["home"]["joint"] = list(cfg.home_joint)
    with open(os.path.join(cfg.folder, FILENAME), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
