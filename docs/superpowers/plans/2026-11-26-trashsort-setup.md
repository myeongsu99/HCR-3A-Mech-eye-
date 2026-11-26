# trashsort 현장 설정 도구 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 엔지니어가 PC 화면 하나로 새 현장의 `site.json`·`hand_eye.json`을 만들고 확인 a·b·c와 설정 보고서까지 끝내는 `python -m trashsort setup`을 만든다.

**Architecture:** `trashsort/setup/`에 화면과 무관한 계산(단계 상태, 조그 목표·검사, 보정판, 손눈 수집·계산, 가르치기 변환, 확인, 보고서)을 두고, `SetupSession`이 장비·잠금·작업 스레드를 묶어 명령을 받는다. 서버는 운영 화면의 `Handler`·`App`(화면 연결 감시)을 그대로 쓰고 `/setup` 페이지와 `/setup/cmd`만 더한다. 3D 그리기는 `app.js`에서 `view3d.js`로 떼어 두 화면이 같이 쓴다.

**Tech Stack:** Python 3.11(Windows `.venv`), numpy, OpenCV(aruco 포함), 표준 라이브러리 HTTP, three.js r128, unittest.

**Spec:** `docs/superpowers/specs/2026-11-26-trashsort-setup-design.md`

## Global Constraints

- 새 의존성 없음. `hcr3a_remote`·`spike/`는 수정하지 않는다.
- 로봇 움직임은 화면 버튼(명령)을 받을 때만. 자동으로 이어 가지 않는다.
- 모든 움직임은 `core.motion.Mover` / `move_joint_wait`와 경로 검사를 거치고, 운영 러너와 같은 정지 잠금(`_GuardedRobot`: 같은 잠금 안에서 정지 깃발 확인 후 명령)을 쓴다.
- 속도 배율 입력 상한 0.25.
- 합격선: 손눈 흩어짐 2.0mm·0.5° 이하, 확인 b 어긋남 3mm 이하. 확인 c는 놓는 점 + 100mm(공중 연습 `air=100`).
- 사용자에게 보이는 문구는 한국어. 문서·주석에 개발 배경을 쓰지 않는다.
- 시험 명령(저장소 루트): `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m unittest discover -s tests -t .`
- 커밋은 `hcr-3a` 브랜치, 메시지 끝 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. push·merge 안 함.
- 실물 로봇 실행은 사용자가 직접(마지막 단계).

## Review Focus

1. 자동 동작(손눈 수집, 확인 b·c, 조그 이동) 중에 들어온 다른 이동 명령(브라우저 두 개, 연타)은 거부되어야 한다 → Task 3 `test_jog_refused_while_moving`, Task 5 `test_jog_refused_during_collection`.
2. 손눈 보정을 다시 저장하면 그에 기대는 단계(5, 6)가 "다시 확인 필요"가 되고 보고서는 불합격이 된다 → Task 2 `test_redoing_step_marks_dependents_stale`.
3. 이미 완성된 `site.json`(데모 현장)을 설정 도구로 열면 1–5단계는 저장됨, 6단계는 미완으로 보여야 한다(덮어쓰지 않음) → Task 2 `test_existing_complete_site_opens_as_saved`.
4. 보정판이 안 보이거나 코너가 12개 미만이면 수집이 시작되지 않고 로봇도 움직이지 않는다 → Task 5 `test_start_refused_without_board`.
5. 수집 도중 로봇 경고·연결 끊김이면 멈추고, 그때까지의 자료로 `hand_eye.json`을 쓰지 않는다 → Task 5 `test_warning_mid_collection_aborts_without_result`.

---

## 파일 구조

| 파일 | 책임 |
|---|---|
| `trashsort/config.py` | `load_site(..., partial=False)`, `SiteConfig.home_joint`, `save_site`가 `home.joint`를 씀 |
| `trashsort/core/cell.py`, `core/runner.py` | 홈 관절을 `cell.home_joint`(없으면 `model.home_joint`)에서 |
| `trashsort/setup/state.py` | 단계 목록·저장 상태·다시 확인 필요 표시(`setup_state.json`) |
| `trashsort/setup/jog.py` | 조그 한 번의 목표와 검사(순수 계산) |
| `trashsort/setup/board.py` | 보정판 규격, 찾기·자세, 합성 영상, `SimSetupCamera` |
| `trashsort/setup/handeye.py` | 자세 계획·수집·계산·`hand_eye.json` 쓰기(`spike/calib`에서 옮김) |
| `trashsort/setup/teach.py` | 홈 검사, 도구 끝 ↔ 플랜지, 통 기록 검사, 집는 통 네 모서리, 작업대 높이 |
| `trashsort/setup/checks.py` | 확인 a·b·c |
| `trashsort/setup/report.py` | 설정 보고서 쓰기·읽기·운영 경고 문구 |
| `trashsort/setup/session.py` | `SetupSession`: 장비, 잠금, 작업 스레드, 명령, snapshot |
| `trashsort/setup/board/` | `board.json`, 보정판 PDF·PNG(`spike/calib/board`에서 복사) |
| `trashsort/app/server.py` | `setup` 하위 명령, `/setup`, `/setup/cmd`, 운영 시작 때 보고서 경고 |
| `trashsort/app/static/view3d.js` | 3D 장면·로봇·카메라·작업대·통 그리기(`app.js`에서 뗌) |
| `trashsort/app/static/setup.html`, `setup.js` | 설정 화면 |
| `sites/demo/replay/sim_truth.json` | `--sim`의 합성 보정판용 "참" 손눈 변환·보정판 자세 |

### 공용 이름

```python
# trashsort/setup/state.py
STEPS = ("connect", "handeye", "home", "bins", "workspace", "verify")
DEPENDENTS = {"connect": STEPS[1:], "handeye": ("workspace", "verify"), "home": ("bins", "workspace", "verify"),
              "bins": ("verify",), "workspace": ("verify",), "verify": ()}
def load_state(folder) -> dict        # {"saved": {step: iso시각}, "stale": [step...]}
def save_state(folder, st) -> None
def mark_saved(st, step, now) -> dict # 저장 표시 + 이미 저장된 DEPENDENTS를 stale에 넣음 + 자기 stale 지움
def open_steps(st) -> List[str]       # 앞 단계가 모두 저장(그리고 stale 아님)인 단계까지

# trashsort/setup/jog.py
LINEAR_STEPS = (1.0, 10.0, 50.0); ROT_STEPS = (1.0, 5.0); JOINT_STEPS = (1.0, 5.0)
def linear_target(state, axis: str, step: float) -> np.ndarray      # axis in "x","y","z","rz"; x·y·z 베이스, rz 도구 축
def joint_target(state, joint: int, step: float) -> List[float]    # joint 0..5
def linear_problems(model, state, T) -> List[str]                  # 바닥 Z_FLOOR, 반경 MIN_REACH, 역기구학·관절 점프
def joint_problems(model, q) -> List[str]                          # fk 높이 Z_FLOOR, |q3| <= model.j3_limit

# trashsort/setup/board.py
@dataclass class BoardSpec: cols=7; rows=5; square_mm: float; marker_mm: float; dictionary="DICT_5X5_100"
def spec_from_six(six_mm: float) -> BoardSpec        # square = six/6, marker = square*0.72
def detect(img, spec, K, dist=None) -> dict          # {"corners": n, ["T_cam_board": 4x4, "rms": px]} (6개 미만이면 corners만)
def render(spec, K, size, T_cam_board, background=120) -> np.ndarray   # 합성 영상(BGR)
class SimSetupCamera:  # Camera 규격 + set_board(on: bool)
    def __init__(self, replay_folder, robot, truth: dict): ...

# trashsort/setup/handeye.py
MIN_CORNERS = 12; MAX_RMS = 1.0; SPIN_DEG = 10.0; UP_MM = 10.0; PASS_MM = 2.0; PASS_DEG = 0.5
def plan(start_T, depth, z_floor) -> List[Tuple[str, List[np.ndarray]]]   # [(이름, 경유+목표)], 시제품 run()의 계획 부분
def collect(robot, camera, spec, mover, out_dir, settle=1.0, log=print) -> dict   # samples.json 내용
def solve(data: dict) -> dict      # {"mount", "method", "X", "spread_mm", "spread_deg", "passed", "per_pose": [...], "leave_one_out": [...]}
def write_hand_eye(path, result) -> None      # sites/demo/hand_eye.json과 같은 키

# trashsort/setup/teach.py
def tool_tip(pos, ori, c) -> np.ndarray          # 플랜지 자세 → 도구 끝(시제품 bin_from_flange의 점)
def home_problems(model, state, mount) -> List[str]   # 반경·높이, 카메라 광축이 수직에서 30° 안
def bin_problems(model, home, home_joint, b, c) -> List[str]   # 홈→통→홈 경로 검사
def source_bin_from_corners(px, depth, K, T_cam, table_z) -> dict   # {"x","y","deg","w","l"}
def table_z(depth, K, T_cam) -> float

# trashsort/setup/checks.py
POINT_HOVER = 50.0; POINT_PASS_MM = 3.0; VISIT_AIR = 100.0
def overlay(cell) -> Tuple[np.ndarray, dict]     # 확인 a: 홈 사진 + 겹쳐 그림, 요약
def board_origin(frame, spec, K, T_cam) -> Optional[np.ndarray]   # 확인 b 목표점(베이스)
def point_pose(origin, home_ori, c) -> Tuple[list, list]           # 도구 끝이 origin 위 POINT_HOVER
def visit_steps(cls, cfg_bins, source_bin, table_z, home, c, mount, q6_home, model) -> List[Step]   # 확인 c 한 통

# trashsort/setup/report.py
def build(folder, cfg, st, results, version) -> dict
def write(folder, report) -> str            # setup_report.json 경로
def run_warning(folder) -> Optional[str]    # 없거나 불합격이면 한 줄

# trashsort/setup/session.py
class SetupSession:
    def __init__(self, folder, sim: Optional[str] = None, connect=None): ...
    def command(self, name: str, args: dict) -> Tuple[bool, str]
    def snapshot(self) -> dict
    def image(self, name) -> Optional[bytes]
    def pause(self, reason) -> Tuple[bool, str]; def estop(self); def reset(self)
    _lock; _stop_kind                       # runner._GuardedRobot이 보는 이름
```

`setup_report.json`: `{"date", "version", "site", "robot": {"model", "host"}, "camera": {"serial"}, "steps": {...저장 시각}, "hand_eye": {"mount", "spread_mm", "spread_deg", "passed"}, "verify": {"a": "맞음|다름", "b_mm": float, "b_passed", "c": {"can": "도착|거부: …", ...}}, "passed": bool}`.

---

### Task 1: 현장 설정 부분 읽기와 홈 관절

**Files:**
- Modify: `trashsort/config.py`, `trashsort/core/cell.py`(`PickCell.__init__`, `plan`), `trashsort/core/runner.py:_run_home`, `trashsort/app/server.py:build`
- Test: `tests/test_config.py`, `tests/test_cell.py`, `tests/test_runner.py`

**Interfaces:**
- Produces: `SiteConfig.home_joint: Optional[List[float]] = None`(마지막 필드, 기본값). `load_site(path, check_files=True, partial=False)`: `partial`이면 빠진 키는 빈 값(`{}`·`""`·`None`)으로 두고 driver·파일 검사도 있는 것만. `save_site`는 `home_joint`가 있으면 `home.joint`로 쓰고, 빈 값 키도 그대로 쓴다.
- Produces: `PickCell(..., home_joint=None)` 속성 `home_joint`. `plan()`은 경로 검사 시작 관절로 지금 관절(`robot.state().joint`)을 넘긴다(`pick_sequence(..., q_start=...)` 인자 추가 → `path_problems(q_start=...)`). 러너 `_run_home`의 관절 목표 = `cell.home_joint or robot.model.home_joint`.

- [ ] **Step 1: 실패하는 시험**
```python
def test_partial_reads_incomplete_site(self):   # {"site": "new", "robot": {"driver": "hcr3a"}}만 → partial=True면 읽힘, cfg.bins == {}
def test_partial_false_still_requires_keys(self):   # 같은 파일, 기본 → ConfigError("home")
def test_home_joint_round_trip(self):           # home.joint [1..6] 저장·읽기, 없으면 None
def test_run_home_uses_site_home_joint(self):   # test_runner: 팔을 세운 자세 + cell.home_joint=Q → move_joint 마지막 목표 == Q
def test_plan_checks_from_current_joint(self):  # test_cell: robot을 홈에서 J1 +3° 돌린 관절로 둠 → path_problems가 받은 q_start == 지금 관절(mock)
```
- [ ] **Step 2: 실패 확인** — 시험 명령. Expected: 5개 FAIL/ERROR(`partial` 인자 없음 등).
- [ ] **Step 3: 구현** — 위 Interfaces. `build()`는 `PickCell(..., home_joint=cfg.home_joint)`.
- [ ] **Step 4: 통과 확인** — 시험 명령. Expected: 전체 OK(기존 185 + 5).
- [ ] **Step 5: 커밋** — `feat(trashsort): partial site config and site home joint`

### Task 2: 단계 상태, 설정 세션 뼈대, 연결 단계, 설정 화면 뼈대

**Files:**
- Create: `trashsort/setup/__init__.py`, `setup/state.py`, `setup/session.py`, `app/static/view3d.js`, `app/static/setup.html`, `app/static/setup.js`
- Modify: `trashsort/app/server.py`, `trashsort/app/static/app.js`, `index.html`(view3d.js 로드)
- Test: `tests/test_setup_state.py`, `tests/test_setup_session.py`, `tests/test_setup_server.py`

**Interfaces:**
- Consumes: Task 1 `load_site(partial=True)`, `save_site`.
- Produces: `state.*`(공용 이름). `SetupSession(folder, sim=None, connect=None)`: 폴더가 없으면 만들고 `site.json`이 없으면 `{"site": 폴더 이름}`만 있는 상태로 시작. `connect`는 `(cfg, sim) -> (robot, camera)` 주입점(기본: `registry.make_robot/make_camera`, sim이면 `SimRobot` + `SimSetupCamera`는 Task 4에서 — 이 Task에선 `ReplayCamera`).
- 명령 `connect` args `{"site", "robot": {...}, "camera": {...}, "model"}`: speed > 0.25면 거부 문구 "속도 배율은 0.25 이하", 연결 실패면 원인 문구 그대로, 성공하면 `site.json` 저장 + `mark_saved("connect")` + 사진 한 장(`image("camera")`). gripper는 `{"driver": "fake"}`.
- `snapshot()`: `{"source": "실물|가상", "state": "연결 안 됨|준비|실행|긴급정지", "reason", "steps": {step: "저장됨|다시 확인 필요|열림|잠김"}, "site": {...지금 site.json}, "log": [...]}` + 로봇이 있으면 운영 snapshot과 같은 `position, orientation, joint, frames, camera, meshes, workspace, bins`.
- 서버: `python -m trashsort setup --site <폴더> [--sim <재생 폴더>] [--port 8765] [--no-browser]`. `make_server(app_obj, port, page="setup.html")` — `/`가 `page`를 준다. `POST /setup/cmd` body `{"cmd", "args"}` → `session.command` → `{"ok", "message"}`. `estop`·`stop`은 요청 스레드에서 바로(운영과 같음). `/events`·`/img/<name>.jpg`·감시(`App`)는 그대로(`App`은 `state in ("실행","대기")`이면 `pause("화면 연결 끊김")`).
- `view3d.js`: `View3D(host)` — `update(snap)`(로봇·카메라·경로), `drawWorkspace(ws)`, `drawBins(bins)`, `drawBoard(T|null)`. `app.js`는 이것을 쓰도록 바꾸고 동작은 같다.

- [ ] **Step 1: 실패하는 시험**
```python
# test_setup_state.py
def test_open_steps_in_order(self):            # 빈 상태 → ["connect"]; connect 저장 → ["connect","handeye"]
def test_redoing_step_marks_dependents_stale(self):   # 전부 저장 뒤 mark_saved("handeye") → stale == ["workspace","verify"], open_steps는 "workspace"까지
def test_existing_complete_site_opens_as_saved(self):  # setup_state.json 없음 + 완성 site.json(데모 복사) → load_state가 1–5 저장, verify 없음
# test_setup_session.py (tmp 폴더, connect 주입 = SimRobot + ReplayCamera)
def test_new_folder_starts_unconnected(self):  # snapshot state "연결 안 됨", steps["connect"] == "열림", 나머지 "잠김"
def test_connect_saves_and_opens_next(self):   # command("connect", args) → ok, site.json에 robot.host, steps["handeye"] == "열림"
def test_connect_rejects_fast_speed(self):     # speed 0.3 → (False, "속도 배율은 0.25 이하") , site.json 안 바뀜
def test_connect_failure_message(self):        # 주입이 ConnectionError("서보(모터)가 꺼져 있습니다…") → (False, 그 문구)
# test_setup_server.py
def test_setup_page_served(self):              # GET / → setup.html("현장 설정" 포함)
def test_setup_cmd_routes(self):               # POST /setup/cmd {"cmd":"connect",...} → session.command 호출
def test_estop_answered_in_request_thread(self):
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError: trashsort.setup`.
- [ ] **Step 3: 구현** — 위 Interfaces. 완성 `site.json` + 상태 파일 없음 → 키가 있는 단계를 저장됨으로(`connect`: robot·camera·model, `handeye`: camera.hand_eye 파일, `home`: home, `bins`: bins 3개, `workspace`: workspace.table·source_bin). 화면: 왼쪽 단계 목록(상태 색), 가운데 `View3D`, 오른쪽 단계 패널(이 Task는 1 연결 패널만), 아래 정지·긴급정지·해제.
- [ ] **Step 4: 통과 확인** — 시험 명령 Expected: OK. `node --check trashsort/app/static/setup.js` 등 JS 3개 문법 OK. 운영 화면 `--sim`을 띄워 SSE 첫 메시지가 전과 같음.
- [ ] **Step 5: 커밋** — `feat(trashsort): setup session, step state and setup screen skeleton`

### Task 3: 조그

**Files:**
- Create: `trashsort/setup/jog.py`
- Modify: `setup/session.py`, `setup.html`, `setup.js`
- Test: `tests/test_jog.py`, `tests/test_setup_session.py`

**Interfaces:**
- Consumes: `kin.ik/fk/check_poses`, `cell.Z_FLOOR/MIN_REACH`, `motion.Mover/move_joint_wait`, `runner._GuardedRobot/_Stopped`.
- Produces: `jog.*`(공용 이름). 명령 `jog` args `{"kind": "linear|joint", "axis": "x|y|z|rz" | 0..5, "step": float}`: 간격이 허용 목록에 없으면 거부, 상태가 "준비"가 아니면 "이동 중이라 무시" 거부, 검사 문제가 있으면 첫 문제를 문구로 거부(명령 안 보냄), 아니면 작업 스레드에서 한 번 이동 → 끝나면 "준비". 명령 `stop`(= `pause("사람이 정지")`), `estop`, `reset`은 운영 러너와 같은 규칙(긴급정지 중 조그·자동 동작 거부).
- 작업 스레드 공통 `_launch(fn, label)`: state "실행" → fn → "준비"; `Abort`·`_Stopped`면 "준비"(긴급정지면 "긴급정지") + 사유. 로봇 `state()`가 None이면 "연결 안 됨".
- 화면: 조그 막대(간격 라디오, 직선 8개·관절 12개 버튼, 도구 끝 좌표 표시: `teach.tool_tip`은 Task 6 — 이 Task는 플랜지 좌표), 조그 막대에 초점이 있을 때만 화살표(X·Y)·PgUp/PgDn(Z). Space 정지, Esc 긴급정지.

- [ ] **Step 1: 실패하는 시험**
```python
# test_jog.py
def test_linear_x_moves_base_x_only(self):     # 홈 상태, ("x", 10) → 위치 차 [10,0,0], 방향 같음
def test_rz_rotates_about_tool_axis(self):     # ("rz", 5) → 위치 같음, 방향 rz +5 (도구 아래 보는 자세)
def test_floor_blocks(self):                   # z 85에서 ("z", -10) → linear_problems에 "바닥"
def test_near_base_blocks(self):               # 반경 205에서 베이스 쪽 10 → "반경"
def test_joint_target_and_j3_limit(self):      # joint_target(J3=159, +5) → joint_problems에 "3축"
# test_setup_session.py (SimRobot move_time 0.2)
def test_jog_moves_one_step(self):             # jog linear z +10 → 끝난 뒤 위치 z +10 (0.5mm), robot.moves 1개
def test_jog_rejects_unknown_step(self):       # step 7 → False, 명령 없음
def test_jog_refused_while_moving(self):       # 이동 중 두 번째 jog → (False, "이동 중…"), moves 1개
def test_blocked_jog_sends_nothing(self):      # 바닥 아래로 → False, moves 0개
def test_estop_latches_jog(self):              # estop → jog 거부, reset 뒤 허용
def test_watchdog_pause_stops_motion(self):    # 이동 중 pause("화면 연결 끊김") → stop_calls ≥ 1, state "준비", reason 그 문구
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError: trashsort.setup.jog`.
- [ ] **Step 3: 구현** — 직선 한 번 = `Mover.move` 한 번(간격 ≤ 50mm라 나누지 않음), 관절 = `move_joint_wait` 한 번.
- [ ] **Step 4: 통과 확인** — Expected: OK. `node --check` OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): step jog in the setup screen`

### Task 4: 보정판과 합성 카메라

**Files:**
- Create: `trashsort/setup/board.py`, `trashsort/setup/board/`(board.json `{"cols":7,"rows":5,"dictionary":"DICT_5X5_100","marker_ratio":0.72,"pdf":"charuco_7x5_25mm_A4.pdf"}` + `spike/calib/board`의 PDF·PNG), `sites/demo/replay/sim_truth.json`
- Modify: `trashsort/drivers/mecheye.py`(속성 `dist` = texture 왜곡 계수 5개), `setup/session.py`(sim이면 `SimSetupCamera`)
- Test: `tests/test_board.py`

**Interfaces:**
- Produces: `board.*`(공용 이름). Camera 규격의 선택 속성 `dist`(없으면 0). `SimSetupCamera(replay_folder, robot, truth)`: `K`·크기 = 재생 폴더, `set_board(False)`(기본)면 재생 사진, `True`면 로봇 지금 자세 → 참 카메라 자세(`vision.camera_T` + truth의 X·sign) → 보정판(truth의 `board_T`, 6칸 길이 `six_mm`) 합성 영상, 뎁스는 작업대 평면(truth `table_z`)까지 거리.
- `sim_truth.json`: `{"hand_eye": sites/demo/hand_eye.json의 matrix, "mount": "wrist+", "board_T": 작업대 z −13 위, 데모 홈 카메라 아래 중앙 근처 4×4, "six_mm": 145.5, "table_z": -13}`.

- [ ] **Step 1: 실패하는 시험**
```python
def test_spec_from_six(self):          # 145.5 → square 24.25, marker 17.46
def test_render_detect_round_trip(self):   # 데모 K, 카메라 아래 350mm·기울기 15°의 T → render → detect: corners ≥ 20, 위치 차 < 0.5mm, 회전 차 < 0.1°
def test_too_few_corners(self):        # 보정판이 화면 밖 → corners < 6, "T_cam_board" 없음
def test_sim_camera_switches(self):    # SimSetupCamera: set_board(False) → 재생 사진과 같음, True → detect 성공
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError`.
- [ ] **Step 3: 구현** — `detect`는 시제품 `BoardCamera.detect`와 같은 계산(CharucoDetector → matchImagePoints → solvePnP → 재투영 rms), 반환을 4×4로. `render`: `CharucoBoard.generateImage`로 고해상도 보정판 → 보정판 평면→영상 호모그래피(K·T)로 `warpPerspective`.
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): ChArUco board and synthetic setup camera`

### Task 5: 손눈 보정(2단계)

**Files:**
- Create: `trashsort/setup/handeye.py`
- Modify: `setup/session.py`, `setup.html`, `setup.js`
- Test: `tests/test_handeye.py`, `tests/test_setup_session.py`

**Interfaces:**
- Consumes: Task 4 `board.*`, `SimSetupCamera`; `core.geometry`(interpolate, rotz_T, wrist_T, MOUNTS); `spike/calib/handeye_math.py`의 `default_views`, `view_pose`, `check_targets`, `plan_views`, `route`, `_motions`, `_translation`, `_park`, `_andreff`, `board_in_base`, `spread`, `solve`, `hand_samples`, `solve_mount`와 `hand_eye_collect.py`의 `visit_all`, `spin_check`, `frame_check_error`, `hand_eye_solve.py`의 `recorded_mount`, `leave_one_out` → `handeye.py`로 옮김(동작 같게).
- Produces: `handeye.*`(공용 이름). `collect`: 시제품 `run()` 순서(위로 `UP_MM` 확인 → 6축 `SPIN_DEG` 장착 확인 → 계획 자세 방문, 연속 3개 거부면 중단 → 시작 자세로) — 콘솔 대신 `log`, 입력 확인 대신 명령. `out_dir`에 사진·`samples.json`(시제품 형식).
- 명령 `board_preview` `{"six_mm"}` → 사진·코너 수(`image("preview")`), `handeye_start` `{"six_mm"}` → 코너 < 12면 거부, 아니면 작업 스레드에서 수집·계산, 진행은 snapshot `"handeye": {"done": n, "total": m, "result": {...}}`. `handeye_save` → `hand_eye.json` 쓰기, `site.json`의 `camera.mount`·`camera.hand_eye`, `mark_saved("handeye")`. 불합격이어도 저장은 되고 결과에 `passed: False`.
- sim이면 `handeye_start`·`board_preview`가 `camera.set_board(True)`, 끝나면 `False`.

- [ ] **Step 1: 실패하는 시험**
```python
def test_solve_matches_prototype(self):     # spike/calib/output/handeye_20261117_194723/samples.json → solve(): mount "wrist+",
                                            # X 위치·spread_mm가 그 폴더 hand_eye_result.json과 0.01mm 안
def test_collect_recovers_truth_in_sim(self):   # SimRobot(move_time 0) + SimSetupCamera(set_board True), settle 0 → collect → solve:
                                                # mount "wrist+", X 위치 차 < 0.5mm, 회전 차 < 0.1°, passed True
def test_start_refused_without_board(self):     # session, set_board(False) → handeye_start (False, "코너 …개"), robot.moves == []
def test_jog_refused_during_collection(self):
def test_warning_mid_collection_aborts_without_result(self):   # on_move로 5번째 이동에서 set_warning → 상태 "준비", 사유에 경고, hand_eye.json 없음
def test_save_writes_hand_eye_and_marks_step(self)
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError: trashsort.setup.handeye`.
- [ ] **Step 3: 구현** — 위 Interfaces. 2단계 패널: 칸 6개 길이 입력, [미리보기](사진·코너 수), [수집 시작], 진행 막대, 결과(장착·흩어짐·합격, 자세별 차이), [저장]. 3D에 계산한 보정판 자리.
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): hand-eye calibration step`

### Task 6: 홈·담는 통·작업대 단계(3–5단계)

**Files:**
- Create: `trashsort/setup/teach.py`
- Modify: `setup/session.py`, `setup.html`, `setup.js`
- Test: `tests/test_teach.py`, `tests/test_setup_session.py`

**Interfaces:**
- Consumes: `vision.camera_T/fit_table/depth_to_base/depth_at/pixel_to_cam`, `cell.PickConfig(tip_offset=vision.TIP_OFFSET)`, `cell.path_problems`, `kin`.
- Produces: `teach.*`(공용 이름). 명령:
  - `capture` → 사진(`image("camera")`), 3D용 사진 테두리(작업대 평면 위 네 꼭짓점).
  - `set_home` → `home_problems` 있으면 거부, 아니면 `home`(position, orientation, joint) 저장, `mark_saved("home")`.
  - `teach_bin` `{"cls"}` → 지금 자세의 도구 끝 = 점, rz = 지금 rz; `bin_problems` 있으면 거부; `bins[cls]` 저장. 세 통 + `bin_dims` `{"bin_size","bin_h"}`가 모두 있으면 `mark_saved("bins")`.
  - `go_home` → 운영 러너 `_run_home`과 같은 규칙(직선 안 되면 관절 20°씩 → 직선)으로 홈.
  - `workspace_photo` → 홈이 아니면 거부("먼저 홈으로"), 사진 + 작업대 높이 계산.
  - `workspace_save` `{"corners": [[u,v]×4], "source_h", "table": {"x0","x1","y0","y1"}}` → `source_bin_from_corners`, `workspace` 저장, `mark_saved("workspace")`.
- `source_bin_from_corners`: 클릭 순서대로 꼭짓점 0–3, 각 점은 뎁스(`depth_at`)로, 뎁스가 없으면 광선 ∩ 평면 z = `table_z`. `x,y` = 평균, `w` = 변 01·23 평균, `l` = 변 12·30 평균, `deg` = 변 01 방향각(베이스 x축 기준, −90…90).
- 화면: 3 홈 패널([사진 찍기], [지금 자세를 홈으로]), 4 통 패널(통 3개 버튼 + 크기 입력), 5 작업대 패널([홈으로], [사진 찍기], 사진 위 네 번 클릭 → 점 표시, 입력, [저장]). 조그 막대의 도구 끝 좌표 표시를 `tool_tip`으로.

- [ ] **Step 1: 실패하는 시험**
```python
def test_tool_tip_inverts_pointing_pose(self):   # pointing_pose(p, tool_len, rz, TIP_OFFSET) → tool_tip == p (0.01mm)
def test_home_problems_camera_must_look_down(self):  # 데모 홈 → []; 도구 40° 기울임 → "카메라"
def test_bin_problems_far_bin_ok(self):          # 데모 병 통 (548.4, −41.4, 135) → [] (먼 통 경로 규칙)
def test_bin_problems_unreachable(self):         # (900, 0, 135) → 문제 있음
def test_source_bin_from_demo_photo(self):       # 데모 재생 사진·홈·손눈에서 site.json source_bin 네 꼭짓점을 투영한 픽셀 → x,y 3mm, deg 1°, w,l 3mm 안
def test_corner_without_depth_uses_plane(self):  # 뎁스 nan 픽셀 → 평면 교점, 결과 유한
def test_table_z_demo(self):                     # 데모 재생 사진 → −13 ± 3
def test_teach_bin_refused_when_unreachable(self):   # session, teach.bin_problems를 ["닿지 않음"]으로 mock → (False, "닿지 않음"), site.json bins 그대로
def test_workspace_photo_requires_home(self):        # 홈에서 50mm 떨어진 자세 → (False, "먼저 홈으로")
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError: trashsort.setup.teach`.
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — Expected: OK. `node --check` OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): home, bin and workspace steps`

### Task 7: 확인 a·b·c, 설정 보고서, 운영 경고

**Files:**
- Create: `trashsort/setup/checks.py`, `trashsort/setup/report.py`
- Modify: `setup/session.py`, `setup.html`, `setup.js`, `trashsort/app/server.py:main`(운영 시작 때 `run_warning`을 콘솔과 러너 기록에)
- Test: `tests/test_checks.py`, `tests/test_report.py`, `tests/test_setup_session.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: `cell.PickCell.shoot`, `cell.pick_sequence`, `gp.Grasp`, `board.detect`, `vision.pointing_pose`, `motion.Mover`.
- Produces: `checks.*`, `report.*`(공용 이름). 명령:
  - `verify_a_photo` → 홈에서 `PickCell.shoot()` 결과 사진(작업대·집는 통 테두리 투영 추가) → `image("verify_a")`; `verify_a` `{"ok": bool}` 기록.
  - `verify_b_start` → 홈에서 사진(sim이면 `set_board(True)`) → `board_origin` 없으면 거부 → `point_pose` 경로 검사 → 이동(홈 → 목표, 직선 나눔). `verify_b` `{"error_mm"}` 기록 → `b_passed = error_mm <= 3.0`. 이후 엔지니어가 [홈으로](`go_home`).
  - `verify_c_start` → 통마다 `visit_steps`(가상 물건: `gp.Grasp(det=-1, cls, center=[source x, source y, table_z + 30], yaw=0, open_w=60)`, `PickConfig(air=100, check_drop=False, tip_offset=TIP_OFFSET)`로 `pick_sequence`의 move 단계만) 실행, 거부면 그 통 "거부: 문구" 기록 후 홈으로 돌아와 다음 통, 다른 Abort면 멈춤.
  - a·b·c가 모두 기록되면 `report.write`, `mark_saved("verify")`. `passed` = 손눈 합격 ∧ a 맞음 ∧ b 합격 ∧ c 모두 도착 ∧ stale 없음.
- `run_warning(folder)`: 보고서 없음 → "설정 보고서가 없습니다(python -m trashsort setup으로 확인하세요)", 불합격 → "설정 보고서가 불합격입니다: <첫 이유>", 합격이지만 보고서 뒤에 `site.json`이 바뀜 → "설정이 보고서 뒤에 바뀌었습니다".

- [ ] **Step 1: 실패하는 시험**
```python
def test_point_pose_tip_above_origin(self):     # tool_tip(point_pose(o)) == o + [0,0,50]
def test_board_origin_in_sim(self):             # SimSetupCamera set_board(True), 데모 홈 → board_origin ≈ truth board_T 원점 (1mm)
def test_visit_steps_reach_each_bin(self):      # 데모 설정 3통 → path_problems 없음, 병 통은 먼 통 경로(플랜지 z ≤ 265 구간 있음)
def test_report_passed_and_failed(self):        # 모두 합격 → passed True; b 4.0mm → False, 이유 "확인 b"
def test_run_warning_cases(self):               # 없음 / 불합격 / site.json이 더 새것 / 합격 → None
def test_verify_c_rejected_bin_recorded(self):  # session: 병 통 첫 이동에 fail_next → c["plastic_bottle"] 시작 "거부", 나머지 "도착", 로봇이 홈에서 끝남
def test_main_prints_run_warning(self):         # test_server: 보고서 없는 tmp 사이트 build 후 경고 문구가 runner 기록에
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError: trashsort.setup.checks`.
- [ ] **Step 3: 구현** — 6 확인 패널(a·b·c 카드 + 보고서 탭).
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): setup checks and setup report`

### Task 8: 장비 없이 처음부터 끝까지

**Files:**
- Test: `tests/test_setup_e2e.py`(모델 파일 없으면 skip)

**Interfaces:**
- Consumes: Task 1–7 전부.

- [ ] **Step 1: 시험 작성**
```python
def test_empty_folder_to_running_cycle(self):
    # tmp 빈 폴더, SetupSession(sim=sites/demo/replay), 명령만으로:
    # connect(데모 값, speed 0.2) → handeye_start(six_mm 145.5)·기다림·handeye_save (passed)
    # → set_home(시작 자세 = 데모 홈) → 로봇 place로 데모 통 자리 도구 끝 자세에 두고 teach_bin ×3, bin_dims
    # → workspace_photo, workspace_save(데모 source_bin 꼭짓점 투영 픽셀, h 80, 데모 table)
    # → verify_a_photo/verify_a(ok) → verify_b_start·verify_b(1.0) → go_home → verify_c_start
    # 결과: setup_report.json passed True, load_site(폴더) 성공(partial 아님),
    # 그 폴더 + ReplayCamera로 build → Runner start → 한 사이클 로그에 "통 안으로"·"홈으로"
```
- [ ] **Step 2: 실행** — 시험 명령(이 파일). Expected: OK. 실패하면 원인 Task로 돌아가 고친다.
- [ ] **Step 3: 화면 확인** — `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m trashsort setup --site <scratchpad>/newsite --sim sites/demo/replay --no-browser --port 8767` → HTTP로 같은 명령을 보내 SSE의 `steps`가 차례로 "저장됨", 마지막 `setup_report.json` 생성.
- [ ] **Step 4: 커밋** — `test(trashsort): setup from an empty folder to a running cycle`

### Task 9: 실물 연결·조그 확인(사용자 실행)

- [ ] 사용자: 비상정지 담당자 옆, 서보 켬, 다른 로봇 프로그램 끔 → `python -m trashsort setup --site sites/demo` → 1 연결 [연결 시험] → 조그 1mm·1°를 X·Z·Rz·J6에 한 번씩 → 펜던트 값이 그만큼 바뀌는지, [정지]·[긴급정지]·해제 확인. 결과를 `HCR-3A_정리.md`에 적고 커밋.
