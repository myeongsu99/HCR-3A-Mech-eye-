# 점 저장 → 재생 도구 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 직접교시나 조작반으로 옮긴 HCR-3A 자세를 "점 저장"으로 모아 JSON 파일로 저장하고, PC에서 같은 순서로 안전 검사를 거쳐 재생하는 tkinter 도구를 만든다.

**Architecture:** 로봇 없이 시험할 수 있는 순수 로직(`teach_program`: 자료·파일·30° 분할, `teach_motion`: 관절 이력·점 캡처, `teach_player`: tick 구동 재생 상태 기계)과 창(`teach_panel`)으로 나눈다. 연결·이동·정지·안전 검사는 이전 프로젝트 `hcr3a_remote`의 `RobotSession`을 경로로 불러와 고치지 않고 쓴다. 재생기는 스레드를 만들지 않고, 창의 100ms 갱신 루프가 `session.tick()` 다음에 `player.tick()`을 부른다.

**Tech Stack:** Python 3.11 (`.venv`), 표준 라이브러리(tkinter, json, dataclasses, unittest), `hcr3a_remote` 모듈(`session`, `safety`, `protocol`, `panel_state`).

**Spec:** `docs/superpowers/specs/2026-11-12-teach-replay-design.md`

## Global Constraints

- `hcr3a_remote` 경로: `C:\Users\135\Documents\GitHub\method.system_programming-hcr3a\hcr3a_remote`. 이 폴더의 파일은 고치지 않는다.
- 시험 프레임워크는 `unittest`(이전 프로젝트와 같음). 실행: `.\.venv\Scripts\python.exe -m unittest discover -s teach/tests -t .`
- 파일 형식 문자열 `"hcr3a-teach/1"`, 모델 `"HCR3"`, 기본 점 이름 `P1`, `P2`, …
- 분할: 축당 30° 이하(`safety.MAX_JOINT_STEP`), 구간 수 `ceil(최대 축 차이 / 30)`.
- 도착 판정 0.5°(`panel_state.JOINT_TOLERANCE`), 도착 대기 120초(`panel_state.COMPLETION_TIMEOUT`, `RobotSession` 안의 `MotionTracker`가 판정).
- 점 저장: 마지막 상태 0.5초 이내, 로봇 정지 상태, 최근 0.6초 동안 상태 3개 이상에서 모든 관절 변화 0.05° 이하.
- 재생 시작 거부: 최근 2초 안에 어느 관절이든 0.05°보다 많이 움직였으면 거부.
- 기본 주소 `192.168.10.100`, 포트 `20001`. 속도 입력 범위 10~25%.
- 화면 문구와 사유 문자열은 한국어.
- 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **같은 상태 객체를 여러 번 세는 문제**: 창은 100ms마다 갱신하지만 상태는 200ms마다 온다. 같은 `RobotStatus` 객체를 두 번 넣으면 실제 상태 2개로 "정지"를 판정해 버린다 → `JointHistory.add`는 직전과 같은 객체(`is`)면 무시한다. (Task 2 `test_same_status_object_counted_once`)
2. **미리 계산한 경로로 다음 구간을 보내면 30° 검사에 걸림**: 이전 구간이 0.5° 안에서 멈췄으므로, 다음 구간을 미리 계산한 값으로 보내면 실제 현재값과의 차이가 30.4°가 되어 `safety.check_joint_move`가 거부한다 → 다음 구간은 항상 **현재 실제 관절값**에서 `split_move(...)[0]`으로 계산한다. (Task 3 `test_next_segment_from_actual_joints`)
3. **재생 전에 쌓인 알림 때문에 바로 중단됨**: 연결 때 생긴 알림이 남아 있으면 첫 tick에서 "알림 = 중단" 규칙에 걸린다 → `start()`가 남은 알림을 먼저 비우고 기록으로 돌려준다. (Task 3 `test_start_drains_old_notices`)
4. **NaN/Infinity가 들어간 파일**: 파이썬 `json`은 `NaN`을 읽어 들인다 → 불러오기에서 거부한다. (Task 1 `test_load_rejects_nan`)
5. **재생 중 목록 편집**: 재생 중 점을 지우면 인덱스가 어긋난다 → 재생 중에는 정지 외 모든 편집·이동 버튼을 끈다. (Task 4 `test_edit_buttons_disabled_while_running`)

---

### Task 1: 점 목록과 파일, 30° 분할 (`teach_program`)

**Files:**
- Create: `teach/__init__.py` (빈 파일), `teach/tests/__init__.py` (빈 파일)
- Create: `teach/teach_program.py`
- Create: `programs/.gitkeep`
- Test: `teach/tests/test_teach_program.py`

**Interfaces:**
- Produces:
  - `FORMAT = "hcr3a-teach/1"`
  - `class ProgramError(ValueError)` — `str()`이 사용자에게 보일 사유
  - `@dataclass Point: name: str; joint: List[float]; flange: List[float]; saved_at: str`
  - `@dataclass Program: points: List[Point] = field(default_factory=list); created: str = ""; robot_model: str = "HCR3"`
    - `next_name() -> str` — 기존 이름과 겹치지 않는 가장 작은 `P{n}`
    - `add(point: Point) -> None`, `remove(index: int) -> None`, `move(index: int, delta: int) -> int` (새 인덱스, 범위 밖이면 그대로), `rename(index: int, name: str) -> None` (빈 이름이면 `ProgramError`)
  - `save_program(program: Program, path: str) -> None` (UTF-8, `indent=2`, `created`가 비어 있으면 현재 시각 ISO 초 단위로 채움)
  - `load_program(path: str) -> Program` — 형식 오류면 `ProgramError`
  - `out_of_range(program: Program, ranges: Sequence[Tuple[float, float]]) -> Optional[str]` — 첫 위반 사유 또는 `None`
  - `split_move(start: Sequence[float], end: Sequence[float], max_step: float = 30.0) -> List[List[float]]` — 끝점을 포함한 구간 목표 목록

- [ ] **Step 1: Write the failing tests**

```python
class SplitMoveTests(unittest.TestCase):
    def test_exactly_30_is_one_segment(self):
        self.assertEqual(split_move([0]*6, [30, 0, 0, 0, 0, 0]), [[30, 0, 0, 0, 0, 0]])
    def test_just_over_30_is_two_segments(self):
        segs = split_move([0]*6, [30.01, 0, 0, 0, 0, 0])
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0][0], 15.005)
        self.assertEqual(segs[-1], [30.01, 0, 0, 0, 0, 0])
    def test_largest_axis_sets_count_and_all_axes_interpolate(self):
        segs = split_move([0]*6, [-75, 10, 0, 0, 0, 0])
        self.assertEqual(len(segs), 3)
        self.assertEqual([round(s[0], 6) for s in segs], [-25, -50, -75])
        self.assertTrue(all(abs(b - a) <= 30 for s0, s1 in zip([[0]*6] + segs, segs) for a, b in zip(s0, s1)))
    def test_no_difference_returns_end(self):
        self.assertEqual(split_move([1]*6, [1]*6), [[1]*6])

class ProgramTests(unittest.TestCase):
    def test_next_name_fills_gap(self):   # P1, P3 있으면 P2
    def test_move_clamps_at_edges(self):  # move(0, -1) == 0, 목록 그대로
    def test_rename_empty_rejected(self): # ProgramError
    def test_save_load_roundtrip(self):   # tempfile; 이름·joint·flange·saved_at 동일, format 키 "hcr3a-teach/1"
    def test_load_rejects_wrong_format(self):   # {"format": "x", ...} → ProgramError
    def test_load_rejects_five_joints(self):    # ProgramError
    def test_load_rejects_nan(self):            # 파일 본문에 NaN → ProgramError
    def test_load_rejects_bool_joint(self):     # true는 숫자가 아님 → ProgramError
    def test_out_of_range_reports_axis(self):   # ranges J2 (-10, 10), joint[1]=20 → 사유에 "J2" 포함
    def test_in_range_returns_none(self):
```

각 메서드 본문은 주석의 입력과 기대값 그대로 작성한다.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m unittest teach.tests.test_teach_program -v`
Expected: FAIL (`ModuleNotFoundError: teach.teach_program`)

- [ ] **Step 3: Implement `teach/teach_program.py`**

`split_move`: `n = max(1, ceil(max_diff / max_step - 1e-9))`, `i/n` 비율로 선형 보간, 마지막 원소는 `end`를 그대로 복사. 숫자 검사는 `bool` 제외·`math.isfinite`. `load_program`은 `json.load` 후 `format`, `points` 목록, 각 점의 `joint` 6개·`flange` 6개 숫자, `name` 문자열을 확인한다. `out_of_range` 사유 형식: `"{name}의 J{k} {value}°가 범위({low}~{high}°)를 벗어났습니다"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m unittest teach.tests.test_teach_program -v`
Expected: 모두 OK

- [ ] **Step 5: Commit**

```bash
git add teach/__init__.py teach/tests/__init__.py teach/teach_program.py teach/tests/test_teach_program.py programs/.gitkeep
git commit -m "feat(teach): add program model, JSON file format and 30-degree split"
```

---

### Task 2: 관절 이력과 점 캡처 (`teach_motion`)

**Files:**
- Create: `teach/remote_path.py`
- Create: `teach/teach_motion.py`
- Test: `teach/tests/test_teach_motion.py`

**Interfaces:**
- Consumes: Task 1 `Point`
- Produces:
  - `teach/remote_path.py`: `REMOTE_DIR` 상수(Global Constraints 경로), `ensure() -> None` — 폴더가 없으면 `SystemExit("hcr3a_remote 폴더를 찾을 수 없습니다: <경로>")`, 있으면 `sys.path` 앞에 한 번만 넣는다. 모듈을 import하면 `ensure()`가 실행된다.
  - `class JointHistory(keep_sec: float = 3.0)`:
    - `add(status, now: float) -> None` — 직전과 같은 객체면 무시, `keep_sec`보다 오래된 표본 삭제
    - `last_time: Optional[float]`
    - `stable(now: float, window: float = 0.6, tol: float = 0.05, min_samples: int = 3) -> bool`
    - `moved_within(now: float, window: float = 2.0, tol: float = 0.05) -> bool` — 창 안 표본들의 축별 (최대-최소) 중 하나라도 `tol` 초과면 True
  - `class CaptureRejected(ValueError)`
  - `capture_point(status, history: JointHistory, now: float, name: str, saved_at: str) -> Point` — 조건(Global Constraints "점 저장") 위반 시 `CaptureRejected(사유)`

상태 객체는 `protocol.RobotStatus` 형태(`joint`, `position`, `orientation`, `moving` 속성). 시험에서는 `RobotStatus`를 직접 만든다(`teach.remote_path`를 먼저 import).

- [ ] **Step 1: Write the failing tests**

```python
def st(joint, moving=False):
    return RobotStatus(True, moving, "ROBOT_STATE_MOVING" if moving else "ROBOT_STATE_IDLE",
                       list(joint), [300.0, 0.0, 300.0], [180.0, 0.0, 0.0], speed=0.1)

class JointHistoryTests(unittest.TestCase):
    def test_same_status_object_counted_once(self):
        h = JointHistory(); s = st([0]*6)
        for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6): h.add(s, t)
        self.assertFalse(h.stable(0.6))                    # 실제 표본 1개
    def test_three_still_samples_stable(self):
        h = JointHistory()
        for t in (0.0, 0.2, 0.4): h.add(st([0]*6), t)
        self.assertTrue(h.stable(0.5))
    def test_small_motion_breaks_stability(self):          # 0.06° 변화 → False
    def test_moved_within_two_seconds(self):               # t=0에 J3 +1°, now=1.9 → True; now=2.5 → False
    def test_old_samples_dropped(self):                    # keep_sec=3, t=0 표본은 now=4에서 사라짐

class CapturePointTests(unittest.TestCase):
    def test_capture_ok(self):     # 정지 표본 3개, now=last+0.1 → Point(joint=…, flange=position+orientation, name="P1")
    def test_reject_stale(self):   # now = last_time + 0.6 → CaptureRejected, 사유에 "0.5초"
    def test_reject_moving_state(self):   # status.moving True → CaptureRejected
    def test_reject_not_stable(self):     # 최근 0.6초에 0.1° 변화 → CaptureRejected
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m unittest teach.tests.test_teach_motion -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `teach/remote_path.py` and `teach/teach_motion.py`**

`stable`: `now - window` 이후 표본이 `min_samples`개 이상이고 축별 (최대-최소)가 모두 `tol` 이하. 사유 문구: `"상태가 0.5초 넘게 들어오지 않았습니다"`, `"로봇이 동작 중입니다"`, `"팔이 아직 움직이고 있습니다. 멈춘 뒤 다시 누르세요"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m unittest teach.tests.test_teach_motion -v`
Expected: 모두 OK

- [ ] **Step 5: Commit**

```bash
git add teach/remote_path.py teach/teach_motion.py teach/tests/test_teach_motion.py
git commit -m "feat(teach): add joint history stability checks and point capture"
```

---

### Task 3: 재생 상태 기계 (`teach_player`)

**Files:**
- Create: `teach/teach_player.py`
- Test: `teach/tests/test_teach_player.py`

**Interfaces:**
- Consumes: Task 1 `Program`, `split_move`, `out_of_range`; Task 2 `JointHistory`; `panel_state.JOINT_TOLERANCE`
- Produces:
  - `DIRECT_TEACH_HINT = "직접교시 모드가 켜져 있으면 끄고 다시 시도하세요."`
  - `class TeachPlayer(session, joint_ranges: Callable[[], Sequence[Tuple[float, float]]], history: JointHistory, clock: Callable[[], float] = time.monotonic)`
    - 속성: `state: str` (`"idle" | "running" | "done" | "aborted"`), `reason: Optional[str]`, `index: Optional[int]` (향하는 점), `next_index: int` (한 점씩 재생에서 다음에 갈 점, 기본 0)
    - `check_start(program: Program, index: int) -> Optional[str]` — 거부 사유 또는 `None`
    - `plan(program: Program, index: int) -> Tuple[List[float], List[float], int]` — (현재 관절, 목표 관절, 구간 수). 확인 창 문구용
    - `start(program: Program, index: int, single: bool) -> List[str]` — 시작하고 남은 알림을 비워 기록 줄로 돌려준다. 거부되면 `state="aborted"`, `reason` 설정 후 `[]`
    - `stop() -> None` — `session.stop()` 호출, `running`이면 `aborted`, `reason="정지"`
    - `tick() -> List[str]` — 매번 `session.status()`를 `history`에 넣고, 알림을 비워 기록 줄로 돌려준다. `running`일 때만 진행한다

`session`은 `RobotSession`과 같은 메서드를 쓴다: `move_joint(target)`, `stop()`, `idle() -> bool`, `status()`, `view()`(`.can_move`, `.warnings`), `drain_notices() -> List[str]`. 창은 `session.tick()`을 먼저 부른 뒤 `player.tick()`을 부른다.

**tick 규칙 (`running`일 때, 이 순서로):**
1. 알림이 하나라도 있으면 `session.stop()` → `aborted`, `reason = 첫 알림`. 첫 알림에 `"거부"`가 들어 있으면 `reason`에 `" " + DIRECT_TEACH_HINT`를 붙인다.
2. `view().warnings`가 있으면 `session.stop()` → `aborted`, `reason = 첫 경고`.
3. 명령을 보낸 뒤 아직 `session.idle()`이 False거나 `view().can_move`가 False면 기다린다.
4. 현재 관절이 목표 점의 0.5° 안이면 점 도착: `single`이면 `done`(`next_index = index + 1`), 아니면 다음 점(마지막이면 `done`).
5. 아니면 `seg = split_move(현재 실제 관절, 목표 점 관절)[0]`을 `session.move_joint(seg)`로 보낸다.

`check_start` 거부 조건(첫 번째 사유를 돌려줌): 점 목록이 비었거나 `index` 범위 밖 → `"재생할 점이 없습니다"`; `view().can_move`가 False → `view().warnings[0]` 또는 `"지금은 이동할 수 없습니다"`; `history.moved_within(now)` → `"최근 2초 안에 팔이 움직였습니다. 손을 떼고 기다린 뒤 다시 누르세요"`; `out_of_range(program, joint_ranges())`의 사유.

- [ ] **Step 1: Write the failing tests**

`FakeSession`: `current_status`, `current_view`(`PanelView`), `notices`, `busy`(=`not idle()`), `sent`(보낸 `move_joint` 목표 목록), `stopped`(정지 횟수). `move_joint`는 `sent`에 추가하고 `busy=True`로 둔다. 시험에서 `busy=False`와 `current_status` 교체로 도착을 흉내 낸다.

```python
class PlayerTests(unittest.TestCase):
    def test_full_run_visits_points_in_order(self):
        # 점 [J1=5], [J1=10], 현재 0 → sent[0][0]==5 → 도착 흉내 → sent[1][0]==10 → 도착 → state=="done"
    def test_large_move_split_into_30_degree_segments(self):
        # 목표 J1=70, 현재 0 → sent[0][0] ≈ 23.333; 도착 흉내(23.333) → sent[1][0] ≈ 46.667
    def test_next_segment_from_actual_joints(self):
        # 목표 J1=60, 첫 구간 30 보냄, 실제 29.6에서 도착 처리 → 두 번째 목표 60 (|60-29.6|=30.4 → 2구간: 44.8)
        self.assertAlmostEqual(fake.sent[1][0], 44.8)
    def test_single_step_advances_next_index(self):   # single=True, index 0 도착 → done, next_index==1
    def test_start_drains_old_notices(self):          # notices=["이전 알림"] 상태에서 start → 반환값에 포함, state=="running"
    def test_notice_during_run_aborts_and_stops(self):  # 이동 중 notices=["move_joint 실패: x"] → aborted, stopped==1
    def test_rejected_move_adds_direct_teach_hint(self):  # "move_joint 거부: ..." → reason에 DIRECT_TEACH_HINT 포함
    def test_warning_aborts(self):                      # current_view.warnings=["비상정지가 …"] → aborted, stopped==1
    def test_stop_button(self):                         # stop() → aborted, reason "정지", stopped==1
    def test_start_rejected_when_arm_moved_recently(self):  # history에 1초 전 J2 +1° → check_start 사유에 "2초"
    def test_start_rejected_out_of_range(self):         # ranges J1 (-10, 10), 점 J1=20 → 사유에 "J1"
    def test_start_rejected_when_cannot_move(self):     # can_move=False, warnings=[] → "지금은 이동할 수 없습니다"
    def test_waits_while_session_busy(self):            # busy=True면 tick이 추가로 보내지 않음
    def test_plan_reports_segment_count(self):          # 현재 0, 목표 J4=-75 → 구간 수 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m unittest teach.tests.test_teach_player -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `teach/teach_player.py`**

명령을 보낸 직후에는 `session.idle()`이 아직 True일 수 있다(작업 스레드 시작 전). 그래서 보낸 뒤에는 내부 표시 `_sent = True`를 두고, `idle()`이 한 번 False가 되었거나 `view().can_move`가 False가 된 것을 본 뒤에만 도착 판정을 한다. 단, 0.5초가 지나도 둘 다 보이지 않으면(이동이 이미 끝난 경우) 도착 판정으로 넘어간다.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m unittest teach.tests.test_teach_player -v`
Expected: 모두 OK

- [ ] **Step 5: Run all teach tests**

Run: `.\.venv\Scripts\python.exe -m unittest discover -s teach/tests -t . -v`
Expected: 모두 OK

- [ ] **Step 6: Commit**

```bash
git add teach/teach_player.py teach/tests/test_teach_player.py
git commit -m "feat(teach): add tick-driven replay state machine with abort rules"
```

---

### Task 4: 창 (`teach_panel`)

**Files:**
- Create: `teach/teach_panel.py`
- Test: `teach/tests/test_teach_panel.py`

**Interfaces:**
- Consumes: Task 1 전부, Task 2 `JointHistory`, `capture_point`, `CaptureRejected`, Task 3 `TeachPlayer`; `session.RobotSession`, `panel_state.SAFETY_NOTICE`, `panel_state.STOP_WARNING`
- Produces:
  - `class TeachPanel(root, session, joint_ranges: Callable, confirm=messagebox.askokcancel, ask_open=filedialog.askopenfilename, ask_save=filedialog.asksaveasfilename, clock=time.monotonic)`
    - 핸들러(시험에서 직접 호출): `save_point()`, `delete_point()`, `move_point(delta: int)`, `rename_point(name: str)`, `new_program()`, `save_file()`, `open_file()`, `play_all()`, `play_step()`, `stop()`, `refresh()`, `on_close()`
    - 상태: `program: Program`, `player: TeachPlayer`, `list_box`(선택 인덱스), `log_lines: List[str]`
  - `main() -> None` — `RobotSession(log_dir=teach/logs)`를 만들고 `joint_ranges=lambda: list(session._joint_ranges)`로 넘긴다. `RobotSession`이 관절 범위를 공개하지 않아 내부 속성을 읽는다는 주석을 남긴다. `if __name__ == "__main__": main()`

**화면과 규칙** (스펙 5절):
- 위: 주소(기본 `192.168.10.100`), 포트(`20001`), 연결/해제, 빨간 정지 버튼, `Esc` 바인딩, 경고 줄(`view.warnings` + `player.reason`), 맨 위에 `SAFETY_NOTICE`
- 상태 줄: 서보, 로봇 상태, 속도(%), 관절 6개
- 점 목록(Listbox): `"{번호}. {이름}  J: a b c d e f"` (소수 둘째 자리)
- 버튼: 점 저장, 삭제, 위로, 아래로, 이름 바꾸기(입력칸), 새 목록, 파일 저장, 파일 불러오기, 속도 입력 + 적용(`session.set_speed(값/100)`), 한 점씩 재생, 전체 재생
- 연결: 루프백이 아니면 `confirm("외부 주소 접속", ...)` 후 `session.connect(host, port)`
- 재생 버튼: `player.check_start` 사유가 있으면 기록에 남기고 끝. 없으면 `player.plan`으로 현재·목표·축별 이동량·구간 수를 보여 주는 `confirm("재생 시작", ...)`, 확인하면 `player.start`
- `refresh()`(100ms): `session.tick()` → `player.tick()`의 줄을 기록에 추가 → 버튼 활성화. 재생 중(`player.state == "running"`)에는 정지 외 편집·이동·파일·연결 버튼을 끈다. 연결 전에는 점 저장·재생을 끈다. `view.can_move`가 False면 재생 버튼을 끈다
- `on_close()`: `session.shutdown()`이 False면 `confirm("정지 확인 실패", STOP_WARNING + "\n그래도 닫을까요?")`

- [ ] **Step 1: Write the failing tests**

`hcr3a_remote/tests/test_panel.py`의 `FakeSession` 방식을 따른다(호출 기록, `current_view`, `current_status`, `notices`). `confirm`은 미리 정한 값을 돌려주는 함수, `ask_open`/`ask_save`는 임시 파일 경로를 돌려주는 함수로 넘긴다. tkinter를 만들 수 없는 환경이면 `skipTest`.

```python
class TeachPanelTests(unittest.TestCase):
    def test_save_point_adds_row_when_still(self):     # 정지 상태 3개를 0.2s 간격으로 refresh → save_point → program.points 1개, 이름 "P1"
    def test_save_point_rejected_logs_reason(self):    # 표본 1개뿐 → points 0개, log_lines 마지막에 "움직이고"
    def test_file_roundtrip_through_dialogs(self):     # 점 2개 → save_file → new_program → open_file → points 2개
    def test_play_all_asks_confirm_then_sends(self):   # confirm True → session 호출에 move_joint 포함
    def test_play_cancelled_sends_nothing(self):       # confirm False → move_joint 없음
    def test_edit_buttons_disabled_while_running(self):  # play_all 후 refresh → 삭제·저장·불러오기 버튼 state == "disabled", 정지 버튼 "normal"
    def test_escape_key_stops(self):                   # root.event_generate("<Escape>") → session 호출에 stop
    def test_external_address_needs_confirm(self):     # 주소 192.168.10.100, confirm False → connect 호출 없음
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m unittest teach.tests.test_teach_panel -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `teach/teach_panel.py`**

- [ ] **Step 4: Run all teach tests**

Run: `.\.venv\Scripts\python.exe -m unittest discover -s teach/tests -t . -v`
Expected: 모두 OK

- [ ] **Step 5: 창이 뜨는지 확인 (로봇 연결 안 함)**

Run: `.\.venv\Scripts\python.exe -m teach.teach_panel`
Expected: "HCR-3A 점 저장·재생" 창이 뜨고, 연결 전이라 점 저장·재생 버튼이 꺼져 있다. 닫으면 오류 없이 끝난다.

- [ ] **Step 6: Commit**

```bash
git add teach/teach_panel.py teach/tests/test_teach_panel.py .gitignore
git commit -m "feat(teach): add teach-and-replay panel"
```

`.gitignore`에 `teach/logs/`를 추가한다.

---

### Task 5: 실물 시험 (스펙 6절 3~4단계, 사람이 함께)

RodiSim(스펙 6절 2단계)은 이 PC에 설치 여부가 확인되지 않았다. 있으면 실물 전에 같은 순서로 먼저 하고, 없으면 건너뛴 사실을 기록한다.

**Files:**
- Create: `teach/실물시험_기록.md`

- [ ] **Step 1: 시작 전 점검** — 비상정지 담당자 확인, 작업 반경 비움, 펜던트 속도 확인, 포트 20001 열림 확인(`step1_query.py` 실행 결과가 HCR3).

- [ ] **Step 2: 3단계 — 작은 재생**
  1. `python -m teach.teach_panel` → 연결 → 속도 10% 표시 확인
  2. 현재 자세에서 점 저장(P1). 조작반 관절 조금씩으로 J1 +5° → P2, 다시 +5° → P3 저장
  3. 파일 저장 `programs/test_j1.json` → 새 목록 → 불러오기
  4. 한 점씩 재생으로 P1 → P2 → P3. 매 점에서 상태 줄 관절이 저장 값 0.5° 안인지 확인
  5. P3 → P1 전체 재생 중 정지 버튼 → 로봇이 멈추고 남은 점이 실행되지 않는지 확인
  6. 펜던트에서 직접교시를 켠 채 한 점씩 재생 → 거부되는지, 거부 사유에 직접교시 안내가 나오는지 기록

  Expected: 완성 기준 2~4 충족. 6의 결과(거부됨/그대로 움직임)를 기록에 적는다. 그대로 움직인다면 스펙 2절 "아직 모르는 것"을 갱신하고 다음 단계 전에 사용자와 대응을 정한다.

- [ ] **Step 3: 4단계 — 실제 자세** — 직접교시로 자세 3~5개를 가르치고 저장 → 직접교시 끄기 → 2초 기다림 → 전체 재생.
  Expected: 완성 기준 1~2 충족.

- [ ] **Step 4: Commit**

```bash
git add teach/실물시험_기록.md programs/test_j1.json
git commit -m "test(teach): record real-robot teach-and-replay results"
```
