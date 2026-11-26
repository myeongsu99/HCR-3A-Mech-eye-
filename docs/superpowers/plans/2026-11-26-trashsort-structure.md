# trashsort 구조·연결 규격 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `spike/`의 셀 실행 경로를 `trashsort/` 패키지로 옮기고, 로봇·카메라·그리퍼 연결 규격과 현장 설정 파일(`site.json`)로 장비·현장 의존을 분리한다.

**Architecture:** `trashsort/drivers`(규격 + HCR-3A·Mech-Eye·시뮬레이터 구현) 위에 `trashsort/core`(수학·인식·사이클·상태 기계)가 규격만 보고 돌고, `trashsort/app`(운영 화면)이 `SiteConfig`로 드라이버를 골라 조립한다. 동작은 시제품과 같다.

**Tech Stack:** Python 3.11(Windows `.venv`), numpy, OpenCV, ultralytics, Mech-Eye SDK, 외부 `hcr3a_remote`, 표준 라이브러리 HTTP, three.js r128, unittest.

**Spec:** `docs/superpowers/specs/2026-11-26-trashsort-structure-design.md`

## Global Constraints

- 새 의존성 없음. 설정은 JSON.
- `hcr3a_remote` 폴더는 수정하지 않는다. `spike/`는 수정·삭제하지 않는다.
- 인식 모델(`best.pt`)은 저장소에 넣지 않는다. 경로는 `site.json`의 `model`.
- 옮긴 코드의 동작(경로 점, 판정, 상태 전이, 화면 값)은 시제품과 같아야 한다.
- 사용자에게 보이는 문구는 한국어. 문서·주석에 개발 배경을 쓰지 않는다.
- 시험 명령(저장소 루트): `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m unittest discover -s tests -t .`
- 커밋은 `hcr-3a` 브랜치, 메시지 끝 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. push·merge 안 함.
- 로봇을 움직이는 실행은 사용자가 직접(마지막 단계는 연결만, 이동 없음).

## Review Focus

1. 다른 폴더에서 실행해도 `site.json`의 상대 경로(보정, 모델, 재생 폴더)가 site 폴더 기준으로 풀려야 한다 → Task 1 `test_relative_paths_resolve_from_site_folder`.
2. 모델·보정 파일이 없거나 driver 이름이 틀린 설정은 시작할 때 고칠 곳을 말하는 오류로 멈춰야 한다(사이클 도중 예외 아님) → Task 1 `test_missing_file_names_key`, `test_unknown_driver`.
3. HCR-3A 드라이버에서 `state()`를 읽는 사이 들어온 컨트롤러 거부 알림이 사라지면 안 된다(`events()`로 나와야 Mover가 멈춤) → Task 8 `test_notice_seen_during_state_is_kept_for_events`.
4. 재생 폴더에 `K.json`이 없으면 시작 때 오류 → Task 1 `test_replay_camera_needs_K`.
5. 로봇이 연결 안 된 상태(`state()`가 None)로 화면을 켜면 "연결 안 됨"이고 이동 버튼이 거부된다 → Task 6 `test_disconnected_robot_refuses_start`.

---

## 파일 구조

| 파일 | 책임 | 출처 |
|---|---|---|
| `pyproject.toml` | 패키지 이름·버전(0.1.0)·의존성 목록 | 새로 |
| `trashsort/__init__.py` | `__version__ = "0.1.0"` | 새로 |
| `trashsort/__main__.py` | `app.server.main()` 호출 | 새로 |
| `trashsort/config.py` | `SiteConfig`, `load_site`, `save_site`, `ConfigError` | 새로 |
| `trashsort/drivers/base.py` | 규격(Protocol)과 자료형 | 새로 |
| `trashsort/drivers/registry.py` | 설정 → 드라이버 인스턴스 | 새로 |
| `trashsort/drivers/sim.py` | `SimRobot`, `ReplayCamera` | `spike/gui/sim.py` |
| `trashsort/drivers/gripper.py` | `FakeGripper`, `PlcGripper`(미완) | `spike/vision/gripper.py` |
| `trashsort/drivers/hcr3a.py` | `HCR3A_MODEL`, `HCR3ARobot` | `spike/gui/kin.py` 치수, `hand_eye_collect.connect_robot` |
| `trashsort/drivers/mecheye.py` | `MechEyeCamera` | `click_point.RGBDCamera`, `BoardCamera.__init__`, `camera_group` |
| `trashsort/core/geometry.py` | 자세·회전·보간·`wrist_T` | `spike/calib/handeye_math.py`(보정 수집용 View·view_pose 등 제외) |
| `trashsort/core/kin.py` | `RobotModel` 받는 fk/ik/check_poses | `spike/gui/kin.py` |
| `trashsort/core/vision.py` | `detect`, `camera_T`, `depth_to_base`, `fit_plane`, `fit_table`, `pixel_to_cam`, `check_pointing`, `pointing_pose`, `draw_grasps`, `project` | `grasp_view`, `find_objects`, `pointing` |
| `trashsort/core/grasp_plan.py` | 잡기 계획 | `spike/vision/grasp_plan.py` |
| `trashsort/core/motion.py` | `Mover`, `Abort`, `Rejected`, `move_joint_wait`, `joint_steps`, 상수 | `hand_eye_collect`, `go_home` |
| `trashsort/core/cell.py` | `PickConfig`, `Bin`, `Step`, `Shot`, `pick_sequence`, `path_problems`, `check_pose`, `removed`, `outside_bins`, `PickCell` | `spike/vision/pick_place.py`(창 main·teach 제외) |
| `trashsort/core/runner.py` | `Runner` | `spike/gui/runner.py` |
| `trashsort/app/server.py`, `trashsort/app/static/` | 운영 화면 | `spike/gui/server.py`, `static/` |
| `trashsort/app/static/models/hcr3a/link0..6.stl`, `models/nano-gl/camera.stl` | 메시 | `spike/gui/static/meshes/` |
| `trashsort/tools/step_to_mesh.py`, `camera_to_mesh.py` | CAD → 메시 | `spike/gui/tools/` |
| `sites/demo/site.json`, `hand_eye.json`, `replay/{image.png,depth.npy,K.json}` | 데모 현장 | `home.json`, `DEFAULT_BINS`, `hand_eye_result.json`, `grasp_20261124_183351` |
| `tests/scenes.py` | 시험용 합성 장면(`can_at`, `render_ids`, `K`, `T_CAM`) | `spike/vision/test_grasp_plan.py` 도우미 |

## 공용 이름 (모든 Task가 이 이름을 쓴다)

```python
# trashsort/drivers/base.py
@dataclass
class RobotState:
    position: List[float]; orientation: List[float]; joint: List[float]
    servo_on: bool; moving: bool; speed: Optional[float]; can_move: bool
    warnings: List[str] = field(default_factory=list)

@dataclass
class RobotEvent:
    kind: str            # "rejected" | "error"
    text: str

@dataclass
class RobotModel:
    name: str                                  # 메시 폴더 이름
    dh: Tuple[Tuple[float, float, float], ...] # (a, alpha[rad], d), 표준 DH 6개
    home_joint: List[float]
    elbow_margin: float = 5.0                  # |q3| < 이 값 = 팔 펴짐
    j3_limit: float = 160.0

@dataclass
class Frame:
    rgb: np.ndarray      # (H, W, 3) uint8 BGR
    depth: np.ndarray    # (H, W) mm float, 없음 = nan

class Robot(Protocol):
    model: RobotModel
    def state(self) -> Optional[RobotState]: ...
    def events(self) -> List[RobotEvent]: ...      # 쌓인 컨트롤러 알림을 꺼냄(꺼낸 것은 비움)
    def move_linear(self, position, orientation) -> None: ...
    def move_joint(self, joint) -> None: ...
    def stop(self) -> None: ...
    def set_speed(self, fraction: float) -> None: ...
    def close(self) -> None: ...

class Camera(Protocol):
    K: np.ndarray
    def capture(self) -> Frame: ...
    def close(self) -> None: ...

class Gripper(Protocol):
    real: bool
    def open(self, width_mm: float) -> None: ...
    def close(self, force: str) -> bool: ...

# trashsort/config.py
class ConfigError(Exception): ...
@dataclass
class SiteConfig:
    folder: str; site: str
    robot: dict; camera: dict; gripper: dict
    model: str                                 # 절대 경로로 풀린 값
    home: Tuple[List[float], List[float]]      # (position, orientation)
    bins: Dict[str, dict]                      # {"can": {"point": [x,y,z], "rz": deg}, ...}
    workspace: dict                            # {"table": {...}, "source_bin": {...}}
    def path(self, rel: str) -> str: ...       # site 폴더 기준 절대 경로
def load_site(path: str, check_files: bool = True) -> SiteConfig: ...   # 폴더 또는 site.json
def save_site(cfg: SiteConfig) -> None: ...

# trashsort/drivers/registry.py
def make_robot(cfg: SiteConfig, sim: bool) -> Robot: ...
def make_camera(cfg: SiteConfig, replay: Optional[str]) -> Camera: ...
def make_gripper(cfg: SiteConfig) -> Gripper: ...
```

`site.json` 키(설계 문서 그대로): `site`, `robot{driver,host,speed,sdk_path}`, `camera{driver,mount,hand_eye,user_set}`, `gripper{driver}`, `model`, `home{position,orientation}`, `bins`, `workspace`.
driver 이름: 로봇 `hcr3a`, 카메라 `mecheye`, 그리퍼 `fake`·`plc`. `--sim`이면 로봇은 `SimRobot(HCR3A_MODEL)`, 카메라는 `ReplayCamera(폴더)`.

---

### Task 1: 패키지 뼈대, 현장 설정, 규격, 시뮬레이터 드라이버

**Files:**
- Create: `pyproject.toml`, `trashsort/__init__.py`, `trashsort/config.py`, `trashsort/drivers/__init__.py`, `trashsort/drivers/base.py`, `trashsort/drivers/sim.py`, `trashsort/drivers/gripper.py`, `trashsort/drivers/registry.py`, `trashsort/core/__init__.py`, `trashsort/core/geometry.py`(Task 2에서 채움, 여기선 `pose_to_T`·`T_to_pose`·`euler_to_R`·`R_to_euler`·`angle_diff`만 — SimRobot이 씀)
- Test: `tests/__init__.py`, `tests/test_config.py`, `tests/test_drivers.py`

**Interfaces:**
- Produces: 위 "공용 이름" 전부. `SimRobot(model, joint=None, move_time=0.4, clock=time.monotonic)` + 시험 도구 `fail_next(text)`, `set_warning(text|None)`, `place(position)`, `moves`, `stop_calls`, `on_move`(시제품 FakeSession과 같은 동작, 이름만 `status→state`, `drain_notices→events`, 거부는 `RobotEvent("rejected", text)`). `ReplayCamera(folder)`: `image.png`, `depth.npy`, `K.json`(`{"K": [[...]]}`).
- Produces: `trashsort.drivers.hcr3a.HCR3A_MODEL`은 Task 2에서 만든다. Task 1의 SimRobot 시험은 `RobotModel("test", <spike/gui/kin.py DH 값>, <HOME_JOINT>)`을 직접 만든다.

- [ ] **Step 1: 실패하는 시험 작성** — `tests/test_config.py`:

```python
def test_loads_demo_shape(self):            # tmp 폴더에 최소 site.json + hand_eye.json + 빈 model 파일
    cfg = config.load_site(folder)
    self.assertEqual(cfg.robot["driver"], "hcr3a")
    self.assertEqual(cfg.home[0], [231.9, -122.1, 395.1])
def test_relative_paths_resolve_from_site_folder(self):   # cwd를 다른 곳으로 바꾸고 load
    self.assertEqual(cfg.model, os.path.join(folder, "best.pt"))
    self.assertEqual(cfg.path(cfg.camera["hand_eye"]), os.path.join(folder, "hand_eye.json"))
def test_missing_file_names_key(self):      # model 파일 없음
    with self.assertRaises(config.ConfigError) as e: config.load_site(folder)
    self.assertIn("model", str(e.exception))
def test_missing_key(self):                 # "home" 빠짐 → 메시지에 "home"
def test_unknown_driver(self):              # robot.driver "ur5" → 메시지에 "ur5"와 "hcr3a"
def test_save_round_trip(self):             # save_site 후 load_site 값이 같음, 경로는 상대 경로로 저장
```
`tests/test_drivers.py`: 규격 시험 묶음 `RobotContract`(믹스인, `make_robot()`을 하위 클래스가 줌):
```python
def test_state_has_fields(self):   s = r.state(); 6 joints, 3 position, can_move True
def test_move_linear_reaches_target(self):  r.move_linear(p, ori); 기다린 뒤 state().position ≈ p (0.01mm), moving False
def test_rejection_is_an_event(self):        # 시뮬: fail_next("거부") → events() == [RobotEvent("rejected", ...)], 두 번째 events()는 []
def test_stop_halts(self):                   # 이동 중 stop() → 그 뒤 위치 변화 없음
class SimRobotContract(RobotContract, unittest.TestCase): ...
def test_replay_camera_reads_folder(self):   # 합성 image/depth/K → capture().rgb.shape, K
def test_replay_camera_needs_K(self):        # K.json 없음 → ConfigError
def test_fake_gripper(self):                 # open(80); close("strong") is True; real False
```

- [ ] **Step 2: 실패 확인** — 시험 명령. Expected: `ModuleNotFoundError: trashsort`.
- [ ] **Step 3: 구현** — 위 공용 이름 그대로. `load_site`: 필수 키 검사 → driver 이름 검사 → 상대 경로를 site 폴더 기준으로 풀고 `check_files`면 `model`·`camera.hand_eye` 존재 검사. 오류 문구 형식 `"site.json의 {키}: {무엇이 문제} ({파일})"`. `save_site`는 `folder` 기준 상대 경로로 쓴다. `pyproject.toml`: `[project] name="trashsort" version="0.1.0" requires-python=">=3.11" dependencies=["numpy","opencv-python","ultralytics"]`, `[tool.setuptools.packages.find] include=["trashsort*"]`.
- [ ] **Step 4: 통과 확인** — 시험 명령. Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): package skeleton, site config, device interfaces, sim drivers`

### Task 2: 기하·운동학

**Files:**
- Modify: `trashsort/core/geometry.py`(나머지: `interpolate`, `wrist_T`, `rotz_T`, `_step_ok` 등 셀이 쓰는 것. 보정 수집 전용 `View`·`default_views`·`view_pose`·풀이 함수는 넣지 않음)
- Create: `trashsort/core/kin.py`, `trashsort/drivers/hcr3a.py`(이 Task에선 `HCR3A_MODEL`만)
- Test: `tests/test_geometry.py`(`spike/calib/test_handeye_math.py` 중 옮긴 함수 시험), `tests/test_kin.py`(`spike/gui/test_kin.py` 8개)

**Interfaces:**
- Produces: `kin.link_frames(model, q)`, `kin.fk(model, q)`, `kin.ik(model, T, q_near, tol_mm=0.5)`, `kin.check_poses(model, poses, q_start, max_step=kin.MAX_JOINT_STEP) -> (problems, sols)`, 상수 `MAX_JOINT_STEP=30.0`, `LINEAR_JOINT_STEP=90.0`, `ROT_WEIGHT=100.0`. 문제 문구는 시제품과 글자까지 같다.
- Produces: `HCR3A_MODEL = RobotModel("hcr3a", <spike/gui/kin.py DH>, [6.7873, -62.0631, -63.1912, -144.7374, 89.9983, 27.4338], 5.0, 160.0)`.

- [ ] **Step 1: 시험 옮기기** — 시제품 시험을 `model` 인자 형태로 바꿔 옮김. 추가:
```python
def test_matches_prototype(self):   # 무작위 관절 20개: kin.fk(HCR3A_MODEL, q) == spike kin.fk(q) (1e-9)
```
- [ ] **Step 2: 실패 확인** — Expected: `ImportError`/`AttributeError`.
- [ ] **Step 3: 구현** — 시제품 코드를 옮기고 모듈 전역 `DH`·`ELBOW_MARGIN`·`J3_LIMIT`·`HOME_JOINT` 대신 `model` 필드를 읽는다.
- [ ] **Step 4: 통과 확인** — 시험 명령. Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): geometry and DH kinematics driven by a robot model`

### Task 3: 인식·잡기 계획

**Files:**
- Create: `trashsort/core/vision.py`, `trashsort/core/grasp_plan.py`, `tests/scenes.py`
- Test: `tests/test_vision.py`(`test_find_objects.py` 중 `depth_to_base`·`fit_plane`·`fit_table`, `test_pointing.py` 중 옮긴 함수), `tests/test_grasp_plan.py`(26개)

**Interfaces:**
- Produces: `vision.detect(img, model_path, conf) -> List[Detection]`(모델 캐시 유지), `vision.camera_T(pose_pos, pose_ori, q6, mount) -> np.ndarray` — `mount = (X 4×4, sign)`; `vision.load_mount(path) -> (X, sign)`(`hand_eye.json`의 `hand_to_camera.matrix`, `q6_sign`, 없으면 1). `vision.draw_grasps(img, dets, grasps, rejected, K, T_cam, spec)`. `grasp_plan`의 공개 이름은 시제품과 같다(`plan`, `Grasp`, `Detection`, `GripperSpec`, `SHAPES`, `footprint_xy`, `table_z_at`, `tool_axes`, `gripper_boxes`, `drop_duplicates`, `yaw_to_rz`).
- `grasp_plan.plan` 안의 `find_objects` import는 `vision`으로 바꾼다.

- [ ] **Step 1: 시험 옮기기** — 시제품 시험을 import만 바꿔 옮긴다. 도우미는 `tests/scenes.py`. 추가:
```python
def test_camera_T_uses_given_mount(self):   # X=pose_to_T([24,-93,-102.7],[0,-5.7,0]), sign 1, q6 30 → wrist_T(pose)@X 와 같음
```
- [ ] **Step 2: 실패 확인** — Expected: `ImportError`.
- [ ] **Step 3: 구현** — 함수 본문은 시제품 그대로. `camera_T`는 고정 경로를 읽지 않고 `mount`를 받는다.
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): vision and grasp planning`

### Task 4: 이동(도착 확인)

**Files:**
- Create: `trashsort/core/motion.py`
- Test: `tests/test_motion.py`(`test_hand_eye_collect.py`의 `MoverTests`, `SpeedCheckTests`, `go_home` 관절 걸음 시험)

**Interfaces:**
- Consumes: `Robot`, `RobotEvent`(Task 1), `geometry.angle_diff`.
- Produces: `Abort(Exception)`, `Rejected(Abort)`, `Mover(robot, clock=time.monotonic, sleep=time.sleep, stop_requested=lambda: False).move(position, orientation) -> RobotState`, `move_joint_wait(robot, target) -> RobotState`, `joint_steps(now, goal, step=JOINT_STEP)`, `speed_error(reported, wanted) -> Optional[str]`, 상수 `ARRIVE_MM`, `ARRIVE_DEG`, `STALL_SEC`, `MOVE_TIMEOUT`, `STEP_MM`, `STEP_DEG`, `SETTLE_SEC`, `JOINT_STEP`, `JOINT_ARRIVE`, `JOINT_TIMEOUT`(값은 시제품 그대로).
- 규칙: 이동 전 `robot.events()`로 비우고, 기다리는 동안 `events()`에 `rejected`가 있으면 `stop()` 후 `Rejected`, `error`면 `Abort`. `state().warnings`가 있으면 `Abort(warnings[0])`.

- [ ] **Step 1: 시험 옮기기** — 시제품 `FakeSession`을 규격 이름(`state`, `events`)을 가진 시험용 가짜로 바꿔 옮긴다. 문구 시험 그대로.
- [ ] **Step 2: 실패 확인** — Expected: `ImportError`.
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): arrival-checked motion over the robot interface`

### Task 5: 셀(촬영·계획·통)

**Files:**
- Create: `trashsort/core/cell.py`
- Test: `tests/test_cell.py`(`spike/vision/test_pick_place.py` 44개 중 창·teach 제외 전부)

**Interfaces:**
- Consumes: Task 1~4 전부.
- Produces: 시제품과 같은 이름 `PickConfig`, `Bin`, `Step`, `Shot`, `FAR_Z_MAX`, `NEAR_R`, `REMOVED_RADIUS`, `LOOK_TABLE_STEP`, `pick_sequence(g, home_T, bins, c, object_top, mount=None, q6_home=HOME_Q6, model=HCR3A_MODEL)`, `path_problems(poses, home, q_start=None, labels=None, model=HCR3A_MODEL)`, `check_pose(...)`, `removed(shot, cls, xy, radius=REMOVED_RADIUS)`, `outside_bins(...)`, `bins_from_config(cfg.bins) -> Dict[str, Bin]`.
- Produces: `PickCell(robot, camera, gripper, c, bins, home, mount, model_path, conf, detect=None, log=print)` — `home=(position, orientation)`, `mount=(X, sign)`. 메서드 `at_home()`, `shoot() -> Shot`, `look() -> Shot`, `plan(g, top)`, `look_in_bin(cls) -> dict`. 카메라는 `camera.capture()`의 `Frame`, 로봇은 `robot.state()`.
- `DEFAULT_BINS`는 cell에 두지 않는다(통 자리는 설정에서만).

- [ ] **Step 1: 시험 옮기기** — 통 자리가 필요한 시험은 `DEMO_BINS`(tests 안 상수 = 11-25 배치: can (240,−360,135), paper_cup (80,−280,135), plastic_bottle (548.4,−41.4,135), rz −110.65)를 쓴다. `PickCell` 시험은 SimRobot·가짜 카메라. 추가:
```python
def test_matches_prototype_sequence(self):  # 같은 Grasp·home·bins로 spike pick_sequence와 모든 자세 1e-6 일치
```
- [ ] **Step 2: 실패 확인** — Expected: `ImportError`.
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): pick cell over device interfaces`

### Task 6: 반복 사이클 상태 기계

**Files:**
- Create: `trashsort/core/runner.py`
- Test: `tests/test_runner.py`(`spike/gui/test_runner.py` 16개)

**Interfaces:**
- Consumes: `Robot`, `motion`, `cell`, `kin`.
- Produces: `Runner(cell_factory, robot, wait_sec=2.0, source="실물", mount=None, workspace=None)`; 명령 `start/pause(reason)/resume/go_home/estop/reset -> (ok, msg)`, `snapshot()`, `image(name)`, `join()`. snapshot 키는 시제품 + `"workspace"`(설정 값 그대로), `"meshes": {"robot": robot.model.name, "camera": "nano-gl"}`.
- 시제품의 `session.status()`→`robot.state()`, `session.view().warnings`→`robot.state().warnings`.

- [ ] **Step 1: 시험 옮기기** — 추가:
```python
def test_disconnected_robot_refuses_start(self):   # state()가 None인 로봇 → snapshot state "연결 안 됨", start()[0] False
def test_snapshot_has_workspace_and_meshes(self):  # workspace 전달값 그대로, meshes["robot"] == "hcr3a"
```
- [ ] **Step 2: 실패 확인** — Expected: `ImportError`.
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): cycle runner`

### Task 7: 운영 화면, 데모 현장, 시제품과 비교

**Files:**
- Create: `trashsort/app/__init__.py`, `trashsort/app/server.py`, `trashsort/app/static/`(시제품 static 복사 + 수정), `trashsort/app/static/models/hcr3a/`, `trashsort/app/static/models/nano-gl/`, `trashsort/tools/step_to_mesh.py`, `trashsort/tools/camera_to_mesh.py`, `trashsort/__main__.py`, `sites/demo/site.json`, `sites/demo/hand_eye.json`, `sites/demo/replay/`
- Test: `tests/test_server.py`(9개), `tests/test_meshes.py`(6개, 경로만 바뀜), `tests/test_parity.py`

**Interfaces:**
- Consumes: Task 1~6.
- Produces: `python -m trashsort --site <폴더|site.json> [--sim <재생 폴더>] [--port 8765] [--no-browser]`. `--sim`이 주어지면 `source="가상"`. `build(args) -> (runner, closers)`.
- 화면: `app.js`의 `TABLE`·`SRC` 상수 대신 snapshot `workspace`, 메시 경로 `/static/models/${meshes.robot}/link${i}.stl`, `/static/models/${meshes.camera}/camera.stl`.
- `sites/demo/site.json`: robot `{"driver":"hcr3a","host":"192.168.10.100","speed":0.20,"sdk_path":"C:\\Users\\135\\Documents\\GitHub\\method.system_programming-hcr3a\\hcr3a_remote"}`, camera `{"driver":"mecheye","mount":"wrist+","hand_eye":"hand_eye.json","user_set":"123"}`, gripper `{"driver":"fake"}`, model `"../../spike/vision/runs/full_v2/weights/best.pt"`, home = `spike/point/home.json`, bins = 11-25 배치, workspace `{"table":{"x0":-25,"x1":725,"y0":120,"y1":-700,"z":-13},"source_bin":{"x":326,"y":-83,"deg":5.6,"w":204.8,"l":244.8,"h":80},"bin_size":164,"bin_h":100}`. `replay/` = `spike/vision/output/grasp_20261124_183351`의 `image.png`, `depth.npy` + `K.json`(시제품 `K_TEXTURE`).

- [ ] **Step 1: 시험 작성**
```python
# test_parity.py (모델 파일 없으면 skip)
def test_sim_first_plan_matches_prototype(self):
    # trashsort: load_site("sites/demo") + SimRobot + ReplayCamera → PickCell.shoot() → 첫 잡기 plan
    # spike: 같은 재생 폴더로 시제품 PickCell → 같은 계산
    # 잡기 목록(cls, center 0.01mm)과 첫 계획의 모든 자세 위치(0.01mm)가 같음
def test_server_serves_models(self):   # GET /static/models/hcr3a/link0.stl 200, /static/models/nano-gl/camera.stl 200
```
- [ ] **Step 2: 실패 확인** — Expected: `ImportError`/404.
- [ ] **Step 3: 구현** — 서버·화면은 시제품을 옮기고 위 Interfaces만 바꾼다.
- [ ] **Step 4: 통과 확인** — 시험 명령 Expected: OK. 그리고 `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m trashsort --site sites/demo --sim sites/demo/replay --no-browser` → SSE 첫 메시지 `"source": "가상"`, `"state": "준비"`, `meshes.robot == "hcr3a"`.
- [ ] **Step 5: 커밋** — `feat(trashsort): operator screen, demo site and parity check`

### Task 8: 실물 드라이버(HCR-3A, Mech-Eye, PLC 그리퍼 자리)

**Files:**
- Modify: `trashsort/drivers/hcr3a.py`, `trashsort/drivers/registry.py`
- Create: `trashsort/drivers/mecheye.py`
- Test: `tests/test_hcr3a.py`

**Interfaces:**
- Consumes: `Robot`·`RobotState`·`RobotEvent`, `motion.speed_error`.
- Produces: `HCR3ARobot.connect(host, speed, sdk_path, log_dir, session_factory=None, wait_sec=15.0) -> HCR3ARobot` — 시제품 `connect_robot`과 같은 순서(연결 → can_move까지 최대 15초 → 속도 설정 → 1초 뒤 속도 확인, 실패 시 `ConnectionError` 한국어 문구). `ack_timeout`은 시제품 `ACK_TIMEOUT` 값. `state()`는 `tick()` 후 알림을 내부 목록에 쌓고 `RobotState`(warnings=`view.warnings`, can_move=`view.can_move`, speed=`status.speed`)를 만든다. `events()`는 `tick()` 후 쌓인 알림 + 새 알림을 꺼내 `"거부"`가 들어 있으면 `rejected`, 아니면 `error`.
- Produces: `MechEyeCamera(user_set="123", serial=None)` — 첫 카메라(또는 serial 일치) 연결, user set 선택, 텍스처 내부 행렬을 `K`로. `capture()`는 2D+3D 한 번에 → `Frame`(회색이면 BGR로).
- `registry.make_robot(cfg, sim=False)`가 `HCR3ARobot.connect(...)`, `make_camera(cfg, None)`가 `MechEyeCamera(cfg.camera["user_set"])`. `plc` 그리퍼는 지금처럼 `NotImplementedError`(문구 유지).

- [ ] **Step 1: 시험 작성** — `tests/test_hcr3a.py`: 가짜 `RobotSession`(status/view/tick/drain_notices/move_linear/move_joint/stop/set_speed/shutdown/close 기록)을 `session_factory`로 넣는다.
```python
class HCR3AContract(RobotContract, unittest.TestCase): ...            # Task 1 규격 시험 그대로 통과
def test_notice_seen_during_state_is_kept_for_events(self):  # 가짜가 state() 중 tick에서 "move_linear 거부: ..." 알림 → events()에 rejected 1개
def test_connect_waits_until_can_move(self):                # 처음 3번 can_move False → 4번째 True → 연결 성공
def test_connect_times_out_with_warnings(self):              # wait_sec 0.3, 계속 False → ConnectionError, 메시지에 경고 문구
def test_speed_mismatch_fails(self):                         # 설정 0.2, 보고 0.1 → ConnectionError
```
- [ ] **Step 2: 실패 확인** — Expected: `ImportError`/`AttributeError`.
- [ ] **Step 3: 구현** — `sdk_path`를 `sys.path`에 넣고 `from session import RobotSession`(경로가 없으면 `ConnectionError("hcr3a_remote 폴더를 찾을 수 없습니다: ...")`). Mech-Eye는 실물 없이 시험하지 않는다(import만 지연).
- [ ] **Step 4: 통과 확인** — 시험 명령 Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): HCR-3A and Mech-Eye drivers`

### Task 9: 실물 연결 확인(이동 없음, 사용자 실행)

- [ ] **Step 1:** 시제품 화면 서버·다른 로봇 프로그램이 꺼져 있는지 확인.
- [ ] **Step 2:** 사용자가 `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m trashsort --site sites/demo` 실행. 버튼은 누르지 않는다.
- [ ] **Step 3:** 화면 확인: 빨간 "실물 로봇", 플랜지 위치·관절이 펜던트와 같음(펜던트 TCP = 플랜지 + 90mm), 3D 로봇·카메라 자세가 실물과 같음.
- [ ] **Step 4:** 결과를 `HCR-3A_정리.md`에 한 줄 기록하고 커밋.
