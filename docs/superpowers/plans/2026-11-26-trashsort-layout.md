# trashsort 배치 검토(시뮬레이터) 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 장비 없이 작업대·통 배치를 넣어 닿는지·사진 범위·사이클 시간을 검토하고 `site.json` 초안으로 넘기는 `python -m trashsort plan`을 만든다.

**Architecture:** `trashsort/plan/`의 순수 계산(배치 ↔ 설정, 검토, 시간 모델) 위에 `PlanSession`이 명령·snapshot을 내고, 서버는 설정 세션과 같은 방식(`command`/`snapshot`)으로 다룬다. 경로 검사는 운영의 `cell.pick_sequence`, 홈 검사·사진 범위는 현장 설정의 `teach` 함수를 그대로 쓴다.

**Tech Stack:** Python 3.11, numpy, 표준 라이브러리 HTTP, three.js r128(`view3d.js` 공유), unittest.

**Spec:** `docs/superpowers/specs/2026-11-26-trashsort-layout-design.md`

## Global Constraints

- 새 의존성 없음. `spike/` 수정 안 함. 로봇·카메라에 연결하지 않는다.
- 좌표는 로봇 베이스 기준 mm. 로봇은 원점, HCR-3A.
- 카메라 시야는 검증 구성 기준값(데모 손눈 보정, NANO-GL 2D 내부 행렬 1280 × 1024).
- 합격: 홈 검사 문제 없음, 카메라 거리 300–600mm, 사진 범위 여유 10mm, 담는 통 경로 15개 문제 없음. 사이클 시간은 표시만.
- 놓는 점 높이 = 작업대 z + bin_h + 48mm, rz = 홈 rz. 집는 통 구석 = 벽에서 35mm 안.
- 사이클 시간은 속도 20% 실측 기반. 그리퍼·확인 사진 등 정지 시간은 실측 평균이며 화면에 "가정 포함"으로 표시.
- 사용자 문구 한국어, 문서·주석에 개발 배경 없음. 시험: `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m unittest discover -s tests -t .`
- 커밋 `hcr-3a`, 끝 줄 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. push·merge 안 함.

## Review Focus

1. 화면 입력에 숫자가 아닌 값·0 이하 크기 → 어느 칸인지 말하는 오류, 계산 안 함 → Task 1 `test_from_dict_rejects_bad_input`, Task 3 `test_review_bad_input_message`.
2. 홈이 닿지 않는 자리(역기구학 실패) → 홈 항목 불합격, 나머지 항목은 "홈을 먼저 고치세요"로 불합격(예외 없음) → Task 1 `test_unreachable_home`.
3. 이미 설정된 현장 폴더에 초안 저장 → 거부, 파일 그대로 → Task 4 `test_save_refuses_configured_site`.
4. 초안의 담는 통 값이 있어도 현장에서 세 통을 다 가르치기 전에는 4단계가 저장되지 않음 → Task 4 `test_draft_bins_need_teaching`.
5. 집는 통을 90° 돌리거나 w < l → 구석·모서리 계산이 통 안에 있음 → Task 1 `test_rotated_source_bin_corners`.

---

## 파일 구조

| 파일 | 책임 |
|---|---|
| `trashsort/plan/__init__.py` | 패키지 |
| `trashsort/plan/layout.py` | `Layout`, 데모·현장에서 읽기, 화면 JSON, 놓는 점·홈 관절, 초안 `site.json` 내용 |
| `trashsort/plan/review.py` | 검토 항목 → 결과 |
| `trashsort/plan/timing.py` | 이동 시간 모델 상수, 경로 → 시간 내역 |
| `trashsort/plan/session.py` | `PlanSession`: 명령(review, save), snapshot |
| `trashsort/plan/reference_hand_eye.json` | 시야 계산용 기준 손눈 변환(데모 보정 복사) |
| `trashsort/tools/fit_motion_time.py` | 실측 기록 → 모델 상수·사이클 비교 |
| `trashsort/app/server.py` | `plan` 하위 명령, `/plan/cmd` |
| `trashsort/app/static/plan.html`, `plan.js` | 화면 |
| `trashsort/setup/state.py`, `setup/session.py` | "초안" 표시, 초안 통은 가르쳐야 저장 |

### 공용 이름

```python
# layout.py
DROP_ABOVE = 48.0
CLASSES = ("can", "paper_cup", "plastic_bottle")
@dataclass
class Layout:
    table: Dict[str, float]          # x0 x1 y0 y1 z
    source_bin: Dict[str, float]     # x y deg w l h
    bins: Dict[str, Tuple[float, float]]
    bin_size: float
    bin_h: float
    home: Dict[str, float]           # x y z rz (플랜지, 도구 수직)
def demo() -> Layout                         # sites/demo/site.json
def from_site(cfg) -> Layout
def from_dict(d: dict) -> Layout             # 화면 JSON, 잘못되면 ValueError("<칸 이름>: …")
def to_dict(l: Layout) -> dict
def home_pose(l) -> Tuple[List[float], List[float]]      # ori = [180, 0, rz]
def home_joint(l, model) -> Optional[List[float]]          # 데모 홈 관절에서 이어 푼 ik
def bins_of(l) -> Dict[str, cell.Bin]
def source_points(l) -> List[np.ndarray]                    # 가운데 + 안쪽 네 구석(벽에서 35mm), 바닥 z
def draft_site(l, model) -> dict                            # site.json 초안 내용(home{position,orientation,joint}, bins, workspace)

# review.py
CAM_MIN, CAM_MAX = 300.0, 600.0; PHOTO_MARGIN = 10.0
REFERENCE_K = [[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]]; REFERENCE_SIZE = (1280, 1024)
def review(l, model=HCR3A_MODEL, mount=None) -> dict
#   {"passed": bool, "items": [{"key", "label", "ok", "text"}], "bad": [[x,y,z]], "outline": [[x,y,z]×4] | [],
#    "home_joint": [...] | None, "routes": {cls: [Step, ...]}}     routes = 가운데 물건 → 그 통(시간 계산·3D 경로)
#   item keys: "home", "camera", "photo", "bin:can", "bin:paper_cup", "bin:plastic_bottle"

# timing.py
A_SEC, B_SEC_PER_MM, C_SEC_PER_DEG, STOP_SEC, ERROR_PCT = (fit_motion_time 결과)
ANALYSIS_SEC = 15.0
def move_time(T0, T1) -> float
def route_time(steps, start_T) -> float                     # 이동 합
def estimate(routes: Dict[str, list], home_T) -> dict
#   {"per_bin": {cls: 초}, "mean": 초, "per_hour": 개, "move": 초(평균), "stop": STOP_SEC, "analysis": ANALYSIS_SEC, "error_pct": ERROR_PCT}

# session.py
class PlanSession:
    def __init__(self, layout: Layout): ...
    def command(self, name, args) -> Tuple[bool, str]       # "review" {"layout": dict}, "save" {"folder": str}
    def snapshot(self) -> dict
    def estop(self); def pause(self, reason)                 # 서버 호환(움직임 없음, 항상 (False, "움직이는 장비 없음"))
```

---

### Task 1: 배치와 검토(시간 제외)

**Files:**
- Create: `trashsort/plan/__init__.py`, `layout.py`, `review.py`, `reference_hand_eye.json`(= `sites/demo/hand_eye.json` 복사)
- Test: `tests/test_layout.py`, `tests/test_review.py`

**Interfaces:**
- Consumes: `cell.pick_sequence(..., q_start=)`, `cell.Bin`, `cell.PickConfig(tip_offset=vision.TIP_OFFSET)`, `teach.home_problems`, `teach.photo_outline`, `vision.camera_T`, `vision.load_mount`, `kin.ik`.
- Produces: `layout.*`, `review.review` (공용 이름).
- 담는 통 항목: `source_points` 5곳의 가상 물건(`gp.Grasp(det=-1, cls, center=[x, y, 바닥 z + 32], yaw=0, open_w=60)`) → `pick_sequence(g, home_T, bins_of(l), c, 바닥 z + 64, mount, q_home[5], model, q_start=q_home)`의 문제. 문구 = "구석 n: <첫 문제>", 빨간 점 = 그 물건 자리.
- 사진 범위: `photo_outline(REFERENCE_K, REFERENCE_SIZE, T_cam, 작업대 z)` 다각형 안에 집는 통 안쪽 네 모서리가 각 변에서 10mm 이상 안쪽.
- 카메라 거리 = 홈 카메라 위치 ↔ 집는 통 바닥 가운데(작업대 z) 직선 거리.

- [ ] **Step 1: 실패하는 시험**
```python
# test_layout.py
def test_demo_matches_site(self):            # demo().bins["plastic_bottle"] == (548.4, -41.4), bins_of(demo())["can"].point z == 135.0
def test_dict_round_trip(self):              # from_dict(to_dict(demo())) == demo()
def test_from_dict_rejects_bad_input(self):  # source_bin.w = "abc" → ValueError, "집는 통" 포함; bin_size 0 → ValueError "담는 통 크기"
def test_home_joint_demo(self):              # home_joint(demo(), M) ≈ M.home_joint (0.05°)
def test_rotated_source_bin_corners(self):   # deg 90, w 200 l 300 → source_points 5개 모두 회전 사각형 안, 벽에서 ≥ 34.9mm
def test_draft_site_loads_partial(self):     # draft_site → 파일로 → load_site(partial=True): home_joint 6개, bins 3개, workspace.source_bin
# test_review.py
def test_demo_passes(self):                  # review(demo())["passed"] True, items 6개 모두 ok
def test_far_bottle_bin_fails(self):         # bins["plastic_bottle"] = (900, 0) → item "bin:plastic_bottle" ok False, 다른 통 ok
def test_source_outside_photo_fails(self):   # source_bin x += 400 → "photo" ok False
def test_camera_distance_limits(self):       # home z = 700 → "camera" ok False (600 초과)
def test_unreachable_home(self):             # home (1000, 0, 400) → "home" ok False, 나머지 ok False에 "홈" 문구, 예외 없음
```
- [ ] **Step 2: 실패 확인** — `... -m unittest tests.test_layout tests.test_review`. Expected: `ModuleNotFoundError: trashsort.plan`.
- [ ] **Step 3: 구현** — 위 Interfaces.
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): layout model and review checks`

### Task 2: 이동 시간 모델

**Files:**
- Create: `trashsort/tools/fit_motion_time.py`, `trashsort/plan/timing.py`
- Test: `tests/test_timing.py`

**Interfaces:**
- Produces: `fit_motion_time.load_moves(folder, speed=0.2) -> List[(dist_mm, ang_deg, dt_s)]`(같은 세션 안 연속 `move_linear` 보냄 사이 간격, 20초 넘는 간격 버림), `load_cycles(folder, home, speed=0.2) -> List[(targets: List[(pos, ori)], seconds)]`(홈 3mm 밖으로 나간 첫 이동 ~ 다시 홈 목표, 이동 6개 이상), `fit(moves) -> (a, b, c)`(최소제곱 → 잔차 2초 넘는 간격 빼고 다시), `main(argv)`: 상수와 사이클별 비교 표 출력.
  `STOP_SEC` = 사이클별 (실측 − 이동 모델 합)의 평균, `ERROR_PCT` = 사이클별 |오차|/실측의 최대(%, 올림).
- `timing.py` 상수는 `python -m trashsort.tools.fit_motion_time spike/robot/logs` 출력값을 그대로 적는다(주석: "HCR-3A 실측, 속도 20%").
- `route_time`: 단계들의 자세를 이어 `move_time` 합(시작은 start_T). `estimate`의 통별 시간 = 이동 + STOP_SEC + ANALYSIS_SEC.

- [ ] **Step 1: 실패하는 시험**
```python
def test_move_time_grows_with_distance(self):   # move_time(I, 10mm) < move_time(I, 80mm); 회전만 20° > 0
def test_estimate_shape(self):                   # review(demo())["routes"] → estimate: per_bin 3개, mean > ANALYSIS_SEC, per_hour == round(3600/mean)
@skipUnless(os.path.isdir("spike/robot/logs"))
def test_model_matches_real_cycles(self):        # load_cycles(spike/robot/logs, 데모 홈) 8개 이상; 각 사이클 route 시간 + STOP_SEC가 실측 ±15%
def test_fit_recovers_known_model(self):         # 합성 간격 a=1, b=0.05, c=0.02 + 이상치 몇 개 → fit 0.01 안
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError`.
- [ ] **Step 3: 구현** — 도구 먼저, 실행해 상수를 얻어 `timing.py`에 적는다.
- [ ] **Step 4: 통과 확인** — Expected: OK. ±15%를 못 맞추면 사이클 정지 시간을 그리퍼 동작 수에 비례시키는 식으로 고치고 Ruling으로 남긴다.
- [ ] **Step 5: 커밋** — `feat(trashsort): motion time model from real robot logs`

### Task 3: 배치 검토 세션과 화면

**Files:**
- Create: `trashsort/plan/session.py`, `trashsort/app/static/plan.html`, `plan.js`
- Modify: `trashsort/app/server.py`(`plan_main`, `parse_plan_args`, `/plan/cmd` = `/setup/cmd`와 같은 처리)
- Test: `tests/test_plan_session.py`, `tests/test_setup_server.py`(plan 경로)

**Interfaces:**
- Consumes: Task 1·2.
- Produces: `python -m trashsort plan [--from <현장 폴더>] [--port 8766] [--no-browser]`. `--from` 폴더의 `site.json`을 `load_site(partial=True)` → 값이 다 있으면 `from_site`, 아니면 `demo()`.
- `PlanSession.snapshot()`: `{"source": "배치 검토", "state": "준비", "reason", "layout": to_dict, "result": {"passed", "items", "timing"}, "workspace", "bins": {cls: 놓는 점}, "frames": 홈 관절 링크 자세, "camera": 기준 장착 카메라 자세, "meshes", "path": 세 경로 자세 위치 이어 붙임, "bad", "marks": {"lines": [outline]}, "log"}`. 시작할 때 한 번 검토.
- 명령 `review` `{"layout": dict}` → `from_dict` 오류면 (False, 문구), 아니면 다시 검토 (True, "합격"/"불합격 n개").
- 화면: 왼쪽 입력(설계 문서 화면 그림의 칸), 가운데 `View3D`, 오른쪽 항목 ✓/✗·문구, 사이클 시간(통별·평균·시간당·내역·"±n%, 정지 시간은 가정 포함"), 저장 칸(Task 4에서 동작). 주소 `#` 없음.

- [ ] **Step 1: 실패하는 시험**
```python
def test_starts_with_demo_review(self):      # PlanSession(demo()).snapshot()["result"]["passed"] True, frames 7개, timing.mean > 0
def test_review_command_updates(self):       # layout 병 통 (900,0) → (True, "불합격 1개"), snapshot result passed False, bad 비어 있지 않음
def test_review_bad_input_message(self):     # layout 집는 통 w "x" → (False, "집는 통 …"), 이전 결과 그대로
def test_plan_args(self):                    # parse_plan_args(["--from", "sites/demo"]).port == 8766
def test_plan_cmd_route(self):               # test_setup_server: POST /plan/cmd → command 호출
```
- [ ] **Step 2: 실패 확인** — Expected: `ModuleNotFoundError: trashsort.plan.session`.
- [ ] **Step 3: 구현** — 위 Interfaces. `node --check plan.js`.
- [ ] **Step 4: 통과 확인** — 시험 OK. `python -m trashsort plan --no-browser --port 8771`을 띄워 헤드리스 Chrome 캡처로 화면 확인(3D·항목·사이클 시간 보임).
- [ ] **Step 5: 커밋** — `feat(trashsort): layout review screen`

### Task 4: 초안 저장과 현장 설정 "초안"

**Files:**
- Modify: `trashsort/plan/session.py`(`save`), `trashsort/setup/state.py`, `trashsort/setup/session.py`, `plan.js`
- Test: `tests/test_plan_session.py`, `tests/test_setup_state.py`, `tests/test_setup_session.py`

**Interfaces:**
- 명령 `save` `{"folder"}`: 폴더에 `setup_state.json`이 있고 `saved`가 비어 있지 않거나, 상태 파일 없이 `site.json`이 있으면 거부("이미 설정된 현장입니다"). 아니면 폴더를 만들고 `site.json`(`{"site": 폴더 이름, **draft_site}`), `layout_report.json`(layout + result), `setup_state.json` `{"saved": {}, "stale": [], "draft": ["home", "bins", "workspace"]}`.
- `state`: `load_state`/`save_state`가 `draft`를 읽고 쓴다(없으면 []). `mark_saved(st, step)`는 `draft`에서 그 단계를 지운다. `label`: 저장 안 됨 + `draft`에 있음 → "초안"(열림·잠김 판단은 저장 안 된 단계와 같음 — 화면 표시만 다름).
- 설정 세션: `bins` 단계가 `draft`에 있으면 `_bins_complete()`는 이번 세션에서 세 통을 모두 `teach_bin` 했을 때만 참(`self._taught: set`).
- 화면(setup.js): "초안" 단계는 노란 테두리.

- [ ] **Step 1: 실패하는 시험**
```python
def test_save_writes_draft(self):             # tmp/new → save → site.json home.joint 6개, setup_state draft 3개, layout_report.json passed
def test_save_refuses_configured_site(self):  # sites/demo 복사 폴더 → (False, "이미 설정된 현장입니다"), site.json 바이트 그대로
def test_draft_label(self):                   # test_setup_state: draft ["home"] → label("home") == "초안"(connect·handeye 저장 뒤), mark_saved("home") → draft에서 빠짐
def test_draft_bins_need_teaching(self):      # test_setup_session: 초안 폴더(통 3개 값 있음) + connect·handeye·home 저장 → teach_bin("can")·bin_dims → steps["bins"] != "저장됨"; 세 통 다 가르치면 "저장됨"
```
- [ ] **Step 2: 실패 확인** — Expected: 4개 FAIL.
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — Expected: OK.
- [ ] **Step 5: 커밋** — `feat(trashsort): layout draft into site setup`

### Task 5: 배치 검토 → 현장 설정 → 운영, 장비 없이

**Files:**
- Modify: `tests/test_setup_e2e.py`(`_setup`·`_run_cycle`을 모듈 함수 `run_setup(test, s, folder)`, `run_cycle(test, folder)`로 빼서 같이 씀)
- Test: `tests/test_plan_e2e.py`(모델 파일 없으면 skip)

- [ ] **Step 1: 시험 작성**
```python
def test_plan_draft_to_running_cycle(self):
    # PlanSession(demo()) → save(tmp/newsite) → SetupSession(tmp/newsite, sim=REPLAY):
    # steps home·bins·workspace == "초안" → run_setup(...) → report passed → run_cycle(...) 한 사이클
```
- [ ] **Step 2: 실행** — Expected: OK(두 e2e 모두).
- [ ] **Step 3: 커밋** — `test(trashsort): layout draft through setup to a running cycle`
