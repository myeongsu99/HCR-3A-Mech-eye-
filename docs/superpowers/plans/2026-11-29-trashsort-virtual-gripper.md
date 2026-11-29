# 가상 그리퍼 운전 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `gripper.virtual: true`인 현장에서 실물 로봇(플랜지 비움)과 3D가 같은 동작을 하고, 3D의 가상 평행 그리퍼가 실물 카메라 장면의 물건을 잡았는지 판정한다.

**Architecture:** 3D의 로봇은 실물(또는 `--sim`의 SimRobot)이 보고하는 자세 그대로다. 새 순수 모듈 두 개 — 가상 장면·잡기 판정(`core/virtual_grip.py`)과 실물 여유 검사(`core/clearance.py`) — 를 두고, `VirtualGripper`가 기존 그리퍼(IoGripper)를 감싸 열기·닫기를 전달한 뒤 판정한다. 러너는 장면을 넘기고, 경로마다 여유 검사를 하고, 판정을 기록·화면에 낸다.

**Tech Stack:** Python 3.11 + numpy(기존), three.js(기존 정적 파일), unittest.

**Spec:** `docs/superpowers/specs/2026-11-29-trashsort-virtual-gripper-design.md`

## Global Constraints

- 새 파이썬 의존성 없음. `spike/`, `hcr3a_remote` 수정 안 함.
- 가상 그리퍼 치수 = `grasp_plan.GripperSpec` 그대로(최대 벌림 100, 손가락 6×15×45, 몸통 50×85), 길이 130 = `PickConfig.tool_len`, `tip_offset`.
- `gripper.virtual`이 없는 현장의 동작·시험은 바뀌지 않는다(공중 연습 100mm).
- 실물 + `virtual: true` + 그리퍼 `fake` → 켜지 않음.
- 가상 잡기 실패는 사이클을 멈추지 않는다. PLC 확인 실패는 지금처럼 일시정지.
- 문턱값: `REAL_CLEAR = 30.0`, `FOOT_MARGIN = 20.0`, `HIT_POINTS = 15`, 벌림 여유 2mm씩, 높이 여유 5mm, 대상 찾기 반경 30mm, 손가락 끝 작업대 + 3mm.
- 화면 문구는 설계 문서 그대로(아래 각 작업에 적은 문자열).
- 테스트: `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m unittest discover -s tests -q` (전체 약 4분).

## Review Focus

1. 홈 사진에서 검출이 0개이거나 마스크에 뎁스가 거의 없는 물건 → 가상 물건을 만들지 않고 넘어감(예외 없음). → Task 1 `test_build_objects_skips_mask_without_depth`.
2. 놓기 명령이 잡은 물건 없이 옴(가상 잡기 실패 뒤 놓기) → 아무 일 없음, 기록 "가상: 놓을 물건 없음" 없이 조용히. → Task 3 `test_open_without_held_object_is_quiet`.
3. 일시정지 뒤 [계속]으로 닫기 단계가 다시 실행됨 → 같은 물건을 두 번 세지 않음(시도 수는 닫기 한 번당 1). → Task 3 `test_close_twice_counts_twice_but_holds_once`.
4. 실물 + 가상에서 PLC 확인 실패(GripperError) → 판정하지 않고 예외 그대로(러너가 일시정지). → Task 3 `test_inner_failure_skips_judgement`.
5. 점구름이 없는(빈) 장면에서 여유 검사 → 작업대·통 기준만으로 판정, 예외 없음. → Task 2 `test_empty_cloud_uses_table_and_bins_only`.

---

### Task 1: 가상 장면과 잡기 판정 (`core/virtual_grip.py`)

**Files:**
- Create: `trashsort/core/virtual_grip.py`
- Test: `tests/test_virtual_grip.py`

**Interfaces:**
- Produces:
  - `@dataclass VObject: cls: str; T: np.ndarray (4×4, x = 긴 축, 원점 = 가운데); length: float; r: float; r2: float (종이컵 넓은 쪽 반지름, 원통은 r와 같음, x+ 쪽이 r2); state: str = "table" ("table"|"held"|"bin:<cls>")`
  - `@dataclass Scene: objects: List[VObject]; points: np.ndarray (N,3); owner: np.ndarray (N,) int (-1 = 물건 아님); colors: np.ndarray (N,3) uint8; table_z: float`
  - `build_scene(dets, P, valid, img, K, T_cam, table, keep: List[VObject] = (), skip_xy=(), step: int = 6) -> Scene` — `keep`(잡힌·통 안 물건)은 그대로 넣고, `skip_xy`(가상 모드에서 치운 자리) 40mm 안의 검출은 만들지 않음.
  - `@dataclass Judgement: ok: bool; reason: str; target: Optional[int]; point: np.ndarray (손가락 가운데)`
  - `judge_grasp(T_flange, open_w, scene, spec, c) -> Judgement`
  - `release(obj: VObject, T_flange_now, rel, bins, c, table_z) -> VObject` — 통 안쪽 사각형(가운데 ± `c.bin_half`) 안이면 바닥(`c.bin_floor + r`)에 `state="bin:<cls>"`, 아니면 작업대 위 `state="table"`.
  - 상수 `FIND_R = 30.0, WIDTH_MARGIN = 2.0, HEIGHT_MARGIN = 5.0, HIT_POINTS = 15, FLOOR_GAP = 3.0, CUP_R = (25.0, 36.5)`

- [ ] **Step 1: 실패하는 시험 작성** — 합성 장면: 작업대 z=0, 캔 하나(가운데 (300,−80,32.5), 긴 축 = 베이스 x, 길이 120, r 32.5). 플랜지 자세 `cell.tool_T(p, rz, yaw, 0, c)`로 만든다(닫는 방향 = 베이스 y가 되게 yaw 90).

```python
def test_success_when_centered_and_low_enough(self):
    j = vg.judge_grasp(T_at(300, -80, 32.5 - 5), 75.0, scene_can(), SPEC, C)
    self.assertTrue(j.ok, j.reason); self.assertEqual(j.target, 0)
def test_no_object_between_fingers(self):      # 손가락 가운데가 물건에서 40mm
    self.assertEqual(judge_at(300, -40).reason, "손가락 사이에 물건 없음")
def test_opening_too_small(self):              # 벌림 66 < 65 + 4
    self.assertTrue(vg.judge_grasp(T_at(300, -80, 27.5), 66.0, scene_can(), SPEC, C).reason.startswith("벌림 부족"))
def test_offset_hits_object(self):             # 닫는 방향 8mm 어긋남, 벌림 75 → 허용 (75-65)/2 = 5
    self.assertTrue(judge_at(300, -72).reason.startswith("손가락이 물건에 걸림"))
def test_grasping_the_end(self):               # 축 방향 55mm(끝에서 5mm, 손가락 너비 15의 반 7.5 넘음)
    self.assertEqual(judge_at(355, -80).reason, "물건 끝을 잡음")
def test_not_low_enough(self):                 # 손가락 끝 = 가운데 높이(여유 5 모자람)
    self.assertTrue(vg.judge_grasp(T_at(300, -80, 32.5), 75.0, scene_can(), SPEC, C).reason.startswith("잡는 높이 부족"))
def test_finger_hits_neighbour(self):          # 손가락 상자 안에 다른 물건(owner=1, 종이컵) 점 20개
    self.assertEqual(judge_with_points(owner=1).reason, "손가락이 종이컵에 닿음")
def test_finger_hits_bin_wall(self):           # owner=-1, 작업대 + 40 높이 점 20개
    self.assertEqual(judge_with_points(owner=-1).reason, "손가락이 통 벽에 닿음")
def test_fingertip_below_table(self):          # 손가락 끝 z = 작업대 + 1
    self.assertEqual(vg.judge_grasp(T_at(300, -80, 1.0), 75.0, scene_can(), SPEC, C).reason, "손가락이 작업대에 닿음")
def test_build_objects_from_mask(self):        # 합성 마스크(긴 직사각형) → 길이 ±10, 축 방향 ±5°, cls 유지
def test_build_objects_skips_mask_without_depth(self):   # valid가 모두 False → objects 0, 예외 없음
def test_release_inside_bin_lands_on_floor(self):        # 통 가운데 위에서 놓기 → state "bin:can", z = bin_floor + r
def test_release_outside_bin_lands_on_table(self):
```

- [ ] **Step 2: 실행해 실패 확인** — `... -m unittest tests.test_virtual_grip` → ImportError.
- [ ] **Step 3: 구현.** 판정 순서는 설계 문서 "가상 잡기 판정" 1–5 그대로, 이유 문구:
  `"손가락 사이에 물건 없음"`, `f"벌림 부족(폭 {w:.0f} / 벌림 {open_w:.0f})"`, `f"손가락이 물건에 걸림({abs(d):.0f}mm 어긋남)"`, `"물건 끝을 잡음"`, `f"잡는 높이 부족({need:.0f}mm)"`, `f"손가락이 {이름}에 닿음"`(이름 = 한글 물건 이름 / `"통 벽"` / `"작업대"`), 성공 `"성공"`.
  플랜지 좌표: x = 닫는 방향, z = 손가락 방향. 손가락 상자 가운데 x = ±(open_w/2 + 3), y = tip_offset 방향 0, z ∈ [130−45, 130]; 몸통 상자 |x| ≤ open_w/2 + 6, |y| ≤ 25, z ∈ [0, 85]. 폭 = 지름 / |cos θ| (θ = 닫는 방향 수평 성분과 긴 축의 수직선 사이 각), 종이컵 지름은 축 위치에 따라 2r→2r2 선형.
  `build_scene`: 발자국 = `gp.footprint_xy(mask & valid, K, T_cam, tz + r)`(뎁스 있는 화소 50개 미만이면 건너뜀), 축 = 발자국 공분산 최대 고유벡터, 길이 = 축 투영 5–95 백분위 범위, r = `gp.SHAPES[cls].radius`(종이컵은 `CUP_R`, 좁은 쪽 = 발자국 양 끝 20% 폭이 작은 쪽을 x−로). 점 = `P[valid]`를 `step`마다, owner = 그 화소가 속한 검출 번호.
- [ ] **Step 4: 실행해 통과 확인.**
- [ ] **Step 5: 커밋** `feat(trashsort): virtual scene and grasp judgement`

### Task 2: 실물 여유 검사 (`core/clearance.py`)

**Files:**
- Create: `trashsort/core/clearance.py`
- Test: `tests/test_clearance.py`

**Interfaces:**
- Consumes: `vision.hand_T(T_flange, q6, sign)`, `kin.check_poses` 관절 해, Task 1 `Scene.points`.
- Produces:
  - `REAL_CLEAR = 30.0`, `FOOT_MARGIN = 20.0`, `FLANGE_R: float`(Step 3에서 `models/hcr3a/link6.stl`로 잰 6축 끝 외경의 반, 올림)
  - `load_stl_points(path, max_points: int = 400) -> np.ndarray (N,3)` — 이진 STL 꼭짓점, 고르게 솎음.
  - `@dataclass Obstacles: points: np.ndarray (N,3); table_z: float; boxes: List[Tuple[np.ndarray, np.ndarray, float]]` (사각형 네 꼭짓점 xy (4,2), 안쪽 사각형 xy (4,2) 또는 None, 윗면 z) — 집는 통 벽 띠와 담는 통 테두리.
  - `obstacles_from(workspace: dict, bins: Dict[str, Bin], c, points) -> Obstacles` — 집는 통: `source_bin` x,y,deg,w,l + 벽 두께 2.4, 윗면 = table.z + h. 담는 통: 가운데 ± (bin_half + 2), 윗면 `c.bin_top`.
  - `clearance_problems(poses, joints, obs, mount, cam_pts, labels=None) -> List[str]` — 문구 `f"실물 여유 부족 — {label}에서 {'플랜지' | '카메라'}가 {'물건' | '집는 통 벽' | '담는 통' | '작업대'}보다 {gap:.0f}mm 위"`. 첫 문제 하나면 충분(앞에서부터).

- [ ] **Step 1: 실패하는 시험** — 장면: 작업대 0, 집는 통 200×200×60 (가운데 (330,−80)), 캔 점구름(높이 65).

```python
def test_straight_down_grasp_passes(self):     # 손가락 끝 27.5 → 플랜지 157.5: 캔 65 + 30 < 157.5
    self.assertEqual(cl.clearance_problems([T_down(330, -80, 157.5)], [Q], OBS, MOUNT, CAM), [])
def test_tilted_near_wall_rejected_flange(self):   # 40° 기울여 벽에서 15mm → 플랜지 가장자리
    self.assertIn("플랜지", cl.clearance_problems([T_tilt_wall()], [Q_tilt], OBS, MOUNT, CAM)[0])
def test_tilted_camera_near_tall_object_rejected(self):   # 카메라 쪽 옆에 높이 120 점 무더기
    self.assertIn("카메라", cl.clearance_problems([T_tilt_cam()], [Q_tilt], OBS_TALL, MOUNT, CAM)[0])
def test_passing_over_tall_object_rejected(self):   # 플랜지 z 140 아래 높이 120 점
def test_empty_cloud_uses_table_and_bins_only(self):
def test_flange_radius_covers_link6_mesh(self):     # FLANGE_R ≥ link6 끝면 꼭짓점 최대 반경
```

- [ ] **Step 2: 실패 확인.**
- [ ] **Step 3: 구현.** 몸체마다 가장 낮은 점(플랜지 원판 = 끝면 둘레 16점 + 가운데, 카메라 = `hand_T(T, q6, sign) @ X`로 옮긴 `cam_pts`)과 발자국(xy 경계 + `FOOT_MARGIN`) 안 장애물 최고 높이를 비교. 6축 각도는 `joints[k][5]`.
- [ ] **Step 4: 통과 확인.**
- [ ] **Step 5: 커밋** `feat(trashsort): real-robot clearance check for flange and camera`

### Task 3: `VirtualGripper`

**Files:**
- Modify: `trashsort/core/virtual_grip.py`
- Test: `tests/test_virtual_grip.py` (클래스 `VirtualGripperTests`)

**Interfaces:**
- Consumes: Task 1 전부, `IoGripper`/`FakeGripper`(inner), 로봇 `state()`(position, orientation).
- Produces: `class VirtualGripper` — `real = False`, `virtual = True`, `inner`, `io`(= `inner.io` 있으면, 서버가 닫을 목록에 씀), `state()`(inner에 있으면 전달 — 러너의 "그리퍼 열림 확인" 기록 유지),
  `__init__(inner, robot, spec, c, bins)`, `set_scene(scene)`, `open(width_mm)`, `close(force) -> bool`,
  `last: Optional[Judgement]`, `tries: int`, `ok: int`, `width: float`, `held: Optional[int]`, `snapshot() -> dict`
  (`{"width", "flange_T"(16), "objects": [{"cls","T"(16),"length","r","r2","state"}], "mark": {"p","ok","reason","n"} | None, "tries", "ok"}`, `n` = 판정 번호), `disconnect()`(inner에 있으면).

- [ ] **Step 1: 실패하는 시험**
```python
def test_close_delegates_then_judges(self):          # inner = IoGripper(SimPlcIo(delay=0)) → inner 신호 + last.ok
def test_inner_failure_skips_judgement(self):        # inner.close가 GripperError → 그대로 올라감, tries 0
def test_held_object_follows_flange(self):           # 잡은 뒤 로봇을 옮기면 snapshot objects[0].T가 같이 옮겨짐
def test_open_over_bin_places_object(self):          # state "bin:can", held None
def test_open_without_held_object_is_quiet(self):
def test_close_twice_counts_twice_but_holds_once(self):   # tries 2, held 그대로 같은 번호
def test_failed_grasp_leaves_object_on_table(self):
```
- [ ] **Step 2–4:** 실패 확인 → 구현(close: `inner.close` → `T = pose_to_T(robot.state())` → `judge_grasp(T, width, scene, spec, c)` → 성공이면 `rel = inv(T) @ obj.T`, `state="held"`. open: inner.open → 잡은 것 있으면 `release`) → 통과.
- [ ] **Step 5: 커밋** `feat(trashsort): virtual gripper wraps the PLC gripper and judges each grasp`

### Task 4: 설정·드라이버·셀 연결

**Files:**
- Modify: `trashsort/drivers/registry.py` (`make_gripper`, 새 `virtual_problem`)
- Modify: `trashsort/core/cell.py` (`check_mode`, `PickCell.__init__`/`shoot`/`look_in_bin`, `Shot`)
- Modify: `trashsort/app/server.py` (`build`)
- Test: `tests/test_io_gripper.py`, `tests/test_server.py`, `tests/test_cell.py`

**Interfaces:**
- Produces:
  - `registry.virtual_problem(g: dict, sim: bool) -> Optional[str]` — `virtual`가 bool이 아니면 `"site.json의 gripper.virtual: true 또는 false"`, 실물 + virtual + driver ≠ robot_io면 `"가상 그리퍼 운전은 실물에서 그리퍼 신호(로봇 I/O → PLC)가 필요합니다"`.
  - `registry.make_gripper(cfg, sim)`는 그대로 inner를 돌려준다(가상 감싸기는 `server.build`가 로봇을 알고 나서).
  - `cell.check_mode(real: bool, gripper, virtual: bool = False)` — `virtual`이면 통과.
  - `Shot.scene: Optional[Scene] = None`(기본값으로 기존 생성 코드 그대로), `PickCell(..., virtual: bool = False)`, `PickCell.virtual`. `virtual`이면 `shoot()`이 `build_scene`으로 `Shot.scene`을 채운다(`keep` = 그리퍼가 들고 있거나 통 안인 물건, `skip_xy`는 러너가 `cell.skip_xy`로 넣음).
  - `look_in_bin` 기록 끝 문구 조건: `c.air > 0 or self.virtual`.
  - `server.build`: `virtual = bool(cfg.gripper.get("virtual"))`, 문제 있으면 `ConfigError`; `virtual`이면 `PickConfig(air=0.0, ...)`, `gripper = VirtualGripper(inner, robot, GripperSpec(), c, bins)`, `check_mode(True, gripper, virtual=True)`, `PickCell(..., virtual=True)`.
- [ ] **Step 1: 실패하는 시험**
```python
# test_io_gripper.py
def test_virtual_needs_robot_io_on_real(self): self.assertIn("로봇 I/O", registry.virtual_problem({"driver": "fake", "virtual": True}, sim=False))
def test_virtual_fake_allowed_in_sim(self): self.assertIsNone(registry.virtual_problem({"driver": "fake", "virtual": True}, sim=True))
def test_virtual_must_be_bool(self):
# test_server.py
def test_sim_build_with_virtual_gripper_goes_down(self):   # 임시 현장(virtual true) --sim → rn.cell.c.air == 0, rn.cell.virtual, gripper.virtual
def test_real_build_virtual_with_fake_refuses(self):        # make_robot/make_camera 가짜, driver fake + virtual → ConfigError, 연 것 닫힘
# test_cell.py
def test_check_mode_allows_virtual(self):
```
- [ ] **Step 2–4:** 실패 확인 → 구현 → 해당 시험 + 전체 통과(기존 시험 바뀌지 않음).
- [ ] **Step 5: 커밋** `feat(trashsort): gripper.virtual setting wires the virtual gripper and grasp-height runs`

### Task 5: 러너 — 장면, 여유 검사, 판정 기록, 치움 안내, 점구름

**Files:**
- Modify: `trashsort/core/runner.py` (`_run_loop`, `_execute`, `_after_cycle`, `snapshot`, 새 `cloud()`)
- Modify: `trashsort/app/server.py` (`GET /cloud.bin`)
- Test: `tests/test_runner.py` (클래스 `VirtualRunnerTests`), `tests/test_server.py`

**Interfaces:**
- Consumes: Task 2 `clearance_problems`, `obstacles_from`, `load_stl_points`; Task 3 `VirtualGripper`; Task 4 `Shot.scene`, `cell.virtual`.
- Produces:
  - 가상일 때 `_run_loop`: 찍기 전에 `self.cell.skip_xy = list(self._gone)`(가상 모드에서 치운 자리), `shot.scene`이 있으면 `cell.gripper.set_scene(shot.scene)`, 점구름 바이트 갱신(`self._cloud = (n, bytes)`). 경로 후보마다 `_kin_problems` 다음 `clearance_problems(...)`; 걸리면 `"{이름}: 건너뜀 — {문제}"` 기록 후 다음 후보.
  - `_execute`: 닫기 다음 `"가상 잡기 성공"` 또는 `f"가상 잡기 실패: {reason}"`; 놓기 다음(잡은 물건이 있었으면) `f"가상: {이름} → {통} 통"` 또는 `f"가상: {이름}이 통 밖에 떨어짐"`.
  - `_after_cycle`: 실물 + 가상이면 상태 `"대기"`, 사유 `f"가상 잡기 끝 — 실물 {이름}을 집는 통에서 빼 주세요"`, 기존 치움 확인 반복. 실물이고 air 0이고 가상이 아니면 지금처럼 바로 다음.
  - `snapshot()`: `mode` = 공중 연습 / `"가상 그리퍼"` / 실제, 가상이면 `"vg": gripper.snapshot()`, `"cloud": n`.
  - `cloud() -> Optional[bytes]` — `uint32 N` + `float32 xyz × N` + `uint8 rgb × N` (리틀 엔디언), 2만 점 이하로 솎음.
  - 서버 `GET /cloud.bin` → `application/octet-stream`, 없으면 404.
- [ ] **Step 1: 실패하는 시험** (FakeCell에 `virtual=True`, `gripper=VirtualGripper(FakeGripper(0), s, ...)`, `shot.scene` 합성 캔)
```python
def test_virtual_logs_grasp_result_each_cycle(self):     # "가상 잡기 성공" 기록
def test_virtual_failure_does_not_pause(self):           # 장면을 비워 "가상 잡기 실패: 손가락 사이에 물건 없음", 상태가 일시정지 아님
def test_clearance_problem_skips_object(self):           # 높이 200 점 무더기 → "건너뜀 — 실물 여유 부족"
def test_real_virtual_asks_to_remove_by_hand(self):      # source "실물" → 사유 "가상 잡기 끝 — 실물 캔을 집는 통에서 빼 주세요"
def test_snapshot_has_vg_and_mode(self):                 # mode "가상 그리퍼", vg.tries
def test_cloud_bytes_round_trip(self):                   # N과 길이 = 4 + 15N
# test_server.py
def test_cloud_endpoint_404_then_bytes(self):
```
- [ ] **Step 2–4:** 실패 확인 → 구현 → 통과 + 전체.
- [ ] **Step 5: 커밋** `feat(trashsort): runner judges virtual grasps, checks real clearance, serves the point cloud`

### Task 6: 3D 화면과 운영 화면

**Files:**
- Modify: `trashsort/app/static/view3d.js` (`drawGripper(vg)`, `drawObjects(vg.objects)`, `drawMark(vg.mark)`, `loadCloud(n)`, 점구름 켜기·끄기)
- Modify: `trashsort/app/static/app.js`, `trashsort/app/static/index.html`

**Interfaces:**
- Consumes: Task 5 `snapshot.vg`, `snapshot.cloud`, `/cloud.bin`.
- Produces(화면):
  - 그리퍼: `vg.flange_T`에 몸통(50 × (벌림+12) × 85)과 손가락 두 개, 벌림은 0.3초에 걸쳐 바뀜. 물건: 원통/원뿔대, 색 캔 `0xd9a400` 컵 `0x2e9a4a` 병 `0x2f6fd6`. 판정 표시: 손가락 자리 초록/빨강 공 + 이유 글씨 3초.
  - 상태 칸 줄 `가상 잡기` = `성공 {ok} / 시도 {tries}`(가상일 때만 보임). 모드 배지 `실물 + 가상 그리퍼` / `가상 + 가상 그리퍼`. 가상일 때 위쪽 띠 `실물 로봇에는 그리퍼가 없습니다 — 잡기는 3D에서 확인`.
  - 실물 + 가상에서 그 화면의 첫 [시작]: `confirm("로봇 플랜지에 아무것도 달려 있지 않습니까(카메라만)? 잡는 높이까지 내려갑니다.")`, 취소면 보내지 않음.
- [ ] **Step 1:** 구현.
- [ ] **Step 2: 확인** — 임시 현장(`sites/demo` 복사 + `virtual: true`)을 `--sim`으로 띄우고 헤드리스 Chrome으로 사이클 중(닫기 직후) 한 장, 놓은 뒤 한 장 캡처(`tools/manual/shots.py`의 `shot()` 방식). 눈으로: 그리퍼가 물건 높이에 있음, 물건이 통 안에 있음, 점구름 보임, 배지·띠·카운터 보임. 기존 시험 전체 통과.
- [ ] **Step 3: 커밋** `feat(trashsort): 3D virtual gripper, objects and point cloud on the operation screen`

### Task 7: 현장 설정 1단계 선택

**Files:**
- Modify: `trashsort/app/static/setup.html`, `trashsort/app/static/setup.js`, `trashsort/setup/session.py`
- Test: `tests/test_setup_session.py`

**Interfaces:**
- Produces: 1단계 그리퍼 신호 아래 체크 `c-virtual`("가상 그리퍼로 잡기 확인 — 실물 로봇은 플랜지를 비우고 잡는 높이까지 내려감"), `gripperArgs()`에 `virtual: true|false`, `fillConnect`가 채움. 세션 연결이 `registry.virtual_problem(gripper, bool(self.sim))`이면 `"연결 실패: <문구>"` 형식으로 거절하고 저장하지 않음.
- [ ] **Step 1: 실패하는 시험**
```python
def test_connect_saves_virtual_flag(self):          # sim, robot_io + virtual true → site.json gripper.virtual True
def test_connect_refuses_virtual_with_fake_on_real(self):
```
- [ ] **Step 2–4** → **Step 5: 커밋** `feat(trashsort): site setup option for the virtual gripper run`

### Task 8: 끝까지 가상 운전 (e2e)

**Files:**
- Test: `tests/test_virtual_e2e.py`

- [ ] **Step 1: 시험** — `sites/demo`를 임시 폴더로 복사, `gripper = {"driver": "robot_io", ..., "virtual": True}`, `server.build(--sim sites/demo/replay)`, `start()` → 사이클 2개.
```python
def test_two_cycles_grasp_and_place_in_sim(self):
    # 기록에 "그리퍼 열림 확인"·"그리퍼 닫힘 확인"이 사이클마다, "가상 잡기 성공" 1번 이상,
    # 성공한 물건은 snapshot vg.objects에서 state가 "bin:<그 종류>"
```
- [ ] **Step 2:** 실행. 성공이 0이면 판정 문턱값이 아니라 원인(자세·장면 좌표)부터 찾는다(systematic-debugging).
- [ ] **Step 3: 커밋** `test(trashsort): virtual gripper run end to end in sim`

### Task 9: 문서·매뉴얼

**Files:**
- Modify: `docs/trashsort_사양서.md`(새 절 "가상 그리퍼 운전": 목적, 설정, 실물 조건(플랜지 비움, 비상정지 담당자), 판정은 기하 계산이며 실제 그리퍼 성공률이 아님, 여유 검사 30mm), `docs/trashsort_인수시험.md`(새 절 G: G1 시작 확인 창, G2 한 사이클 실물 하강 높이 = 3D, G3 가상 잡기 결과 기록, G4 손으로 빼면 다음 물건 — 모두 ▲)
- Modify: `tools/manual/shots.py`(가상 그리퍼 현장으로 운영 화면 캡처 `v1_virtual_grasp`, `v2_virtual_placed`), `tools/manual/deck_rest.js`(운영 절에 "가상 그리퍼 운전" 슬라이드 1장: 캡처 + 번호 설명 4개 — 그리퍼·물건, 판정 표시, 카운터, 모드 배지·띠), `docs/trashsort_매뉴얼.pptx`(다시 만듦)
- [ ] **Step 1:** 문서 수정, 캡처, PPT 다시 만들고 `render.ps1`로 새 슬라이드 확인(겹침·넘침 없음).
- [ ] **Step 2: 커밋** `docs(trashsort): virtual gripper run in spec, acceptance test and manual`
