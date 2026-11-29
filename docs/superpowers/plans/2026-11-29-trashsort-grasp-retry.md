# 잡기 재시도 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 가상 잡기 실패 시 다른 후보로 최대 3번 시도하고, 끝까지 못 잡은 물건은 미뤄 다른 물건 뒤에 다시 시도한다.

**Architecture:** 잡기 계산이 물건마다 서로 다른 차선 후보(`Grasp.alts`)를 남긴다. 셀에 순수 함수 두 개(재시도 단계, 포기 단계)를 두고, 러너가 닫기 직후 가상 판정을 보고 남은 단계를 바꿔 끼운다. 미룬 물건은 러너가 자리·종류·차례 수로 기억해 물건 고르는 순서에 쓴다.

**Tech Stack:** Python 3.11 + numpy, unittest.

**Spec:** `docs/superpowers/specs/2026-11-29-trashsort-grasp-retry-design.md`

## Global Constraints

- `MAX_TRIES = 3`, `MAX_ROUNDS = 2`, 차선 최대 6개, 서로 다름 = 각도 차 ≥ 15° 또는 기울기 다름 또는 긴 방향 위치 차 ≥ 10mm, 같은 물건 = 같은 종류 + 40mm 안(`cell.REMOVED_RADIUS`).
- 재시도는 그리퍼가 실패를 알려 줄 때만(`getattr(gripper, "virtual", False)` 이고 `gripper.last` 있음). 그 밖의 운전은 바뀌지 않는다.
- 기록 문구: `→ {n}번째 시도({설명})`, `{이름}: 3번 못 잡음 — 다른 물건 먼저, 나중에 다시`, `{이름}: 두 번째에도 못 잡음 — 손으로 고쳐 놓으면 다시 시도`; 대기 사유 `집을 물건 없음 — 못 잡은 물건 {n}개(손으로 고쳐 놓으면 다시 시도)`.
- 테스트: `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m unittest discover -s tests -q`.

## Review Focus

1. 차선이 하나도 없는 물건이 실패 → 바로 포기(홈, 미룸), 예외 없음. → Task 3 `test_no_alternatives_gives_up_at_once`.
2. 재시도 중 일시정지 → [계속]이 바뀐 단계에서 이어 감. → Task 3 `test_pause_during_retry_resumes_new_steps`.
3. 차선 경로가 경로 검사·실물 여유 검사에 걸림 → 그 후보를 건너뛰고 다음 후보. → Task 3 `test_retry_skips_candidate_that_fails_checks`.
4. 미룬 물건이 사진에서 사라짐(사람이 치움) → 기억 지움. → Task 3 `test_deferred_forgotten_when_gone`.
5. 공중 연습(가상 그리퍼 아님)에서는 재시도·미룸 없음. → 기존 시험 그대로(Task 3 끝 전체 시험).

---

### Task 1: 차선 후보 (`grasp_plan.Grasp.alts`)

**Files:** Modify `trashsort/core/grasp_plan.py` (`Grasp`, `plan`); Test `tests/test_grasp_plan.py`

**Interfaces:** Produces `Grasp.alts: List[Grasp]`(기본 빈 목록, 점수 순, 최대 `MAX_ALTS = 6`), `distinct(a: Grasp, b: Grasp) -> bool`.

- [ ] **Step 1: 실패하는 시험**
```python
def test_alternatives_are_ranked_and_distinct(self):
    grasps, _ = run([can_at()], ["can"])
    g = grasps[0]
    self.assertGreaterEqual(len(g.alts), 2)
    self.assertLessEqual(len(g.alts), gp.MAX_ALTS)
    scores = [a.score for a in g.alts]
    self.assertEqual(scores, sorted(scores, reverse=True))
    chosen = [g] + g.alts
    for i, a in enumerate(chosen):
        for b in chosen[:i]:
            self.assertTrue(gp.distinct(a, b))
def test_distinct_rules(self):   # 각도 15° 다름 / 기울기 다름 / 위치 10mm 다름 → True, 각도 5°·위치 5mm → False
```
- [ ] **Step 2–4:** 실패 확인 → `ok`를 점수 순으로 훑어 앞의 것들과 모두 `distinct`인 것만 골라 best 뒤 `alts`로 → 통과.
- [ ] **Step 5: 커밋** `feat(trashsort): grasp planner keeps distinct runner-up candidates`

### Task 2: 재시도·포기 단계 (`cell.retry_steps`, `cell.giveup_steps`)

**Files:** Modify `trashsort/core/cell.py`; Test `tests/test_cell.py`

**Interfaces:**
- `retry_steps(cur: List[Step], new: List[Step]) -> List[Step]` — cur = 실패한 계획(닫기까지 실행됨), new = 차선의 `pick_sequence` 결과.
  반환 `[open(new 벌리기 폭, "벌리기"), move(cur 하강 끝 → cur 접근 끝, "상승"), move(cur 접근 끝 → new 접근 끝, "다른 자리로"), *new[하강부터]]`.
- `giveup_steps(cur: List[Step]) -> List[Step]` — `[open(GripperSpec().max_open, "벌리기"), move(cur 하강 끝 → cur 접근 끝, "상승")]`.
- 접근 끝 = label "접근" 단계의 마지막 자세, 하강 끝 = label "하강" 단계의 마지막 자세. 이동은 `hm.interpolate(..., motion.STEP_MM, motion.STEP_DEG)`.

- [ ] **Step 1: 실패하는 시험** — CAN과 각도만 15° 다른 CAN2로 `pick_sequence` 두 개.
```python
def test_retry_steps_lift_move_then_new_descent(self):
    r = pp.retry_steps(cur, new)
    self.assertEqual([s.label for s in r[:3]], ["벌리기", "상승", "다른 자리로"])
    np.testing.assert_allclose(r[1].poses[-1], approach_end(cur))
    np.testing.assert_allclose(r[2].poses[-1], approach_end(new))
    self.assertEqual([s.label for s in r[3:]], [s.label for s in new[2:]])
def test_giveup_steps_open_and_lift(self):
```
- [ ] **Step 2–4** → **Step 5: 커밋** `feat(trashsort): retry and give-up step sequences`

### Task 3: 러너 재시도와 미룬 물건

**Files:** Modify `trashsort/core/runner.py`; Test `tests/test_runner.py` (`RetryRunnerTests`)

**Interfaces:** Consumes Task 1 `alts`, Task 2 함수. Produces 상수 `MAX_TRIES`, `MAX_ROUNDS`, `self._deferred: List[dict]`(`cls`, `xy`, `rounds`).

- 닫기 직후 가상 실패면 `_retry(p)`: `p["tries"]`(처음 1), `p["alts"]`(처음 `list(g.alts)`). 차선마다 `cell.plan` → `retry_steps` → `_kin_problems` + `_clearance_problems`; 통과한 첫 차선으로 `p["g"], p["steps"], p["i"], p["j"]` 교체, 목표 갱신, 기록 `→ {n}번째 시도(...)`(설명: 각도 차 `각도 {d:+.0f}°`, 기울기 있으면 `기울여 {t:+.0f}°`, 위치 차 있으면 `위치 {o:+.0f}mm`). 남은 차선 없음/시도 다 씀 → `giveup_steps`로 교체, `p["giveup"] = True`.
- `_run_loop`: 실행 뒤 `p.get("giveup")`면 `_defer(g)` 후 홈으로(`_run_home`과 같은 이동), 아니면 `_after_cycle(p["g"])`.
- 물건 고르기: 미루지 않은 것 → 미룬 것(`rounds < MAX_ROUNDS`) 순. `rounds >= MAX_ROUNDS`는 제외, 그것만 남으면 대기 사유. 홈 사진마다 `shot.objects`에 같은 물건이 없는 기억은 지움.

- [ ] **Step 1: 실패하는 시험** (FakeCell `plan`이 종류별 함수면 `plans[cls](g)` 호출하게 확장, 장면은 가상 캔)
```python
def test_failed_grasp_retries_with_alternative_and_succeeds(self):   # 첫 후보 40mm 빗나감, 차선 정확 → "→ 2번째 시도", "가상 잡기 성공", "가상: 캔 → can 통"
def test_three_failures_defer_object_and_go_home(self):            # 후보 3개 모두 빗나감 → "3번 못 잡음 — 다른 물건 먼저", 통에 안 감, 홈 도착
def test_deferred_object_comes_after_others(self):                 # 캔(못 잡음) + 컵(잡힘) → 캔 미룬 뒤 컵 먼저 잡음, 그다음 캔 다시 시도
def test_second_round_failure_waits_with_reason(self):             # 미룬 캔 두 번째 실패 → 대기 "못 잡은 물건 1개"
def test_no_alternatives_gives_up_at_once(self):
def test_retry_skips_candidate_that_fails_checks(self):            # 차선 1이 실물 여유에 걸림 → 차선 2로
def test_pause_during_retry_resumes_new_steps(self):
def test_deferred_forgotten_when_gone(self):
```
- [ ] **Step 2–4:** 실패 확인 → 구현 → 해당 시험 + 전체 통과.
- [ ] **Step 5: 커밋** `feat(trashsort): retry failed virtual grasps and defer stubborn objects`

### Task 4: 문서

**Files:** `docs/trashsort_사양서.md`(6절 가상 그리퍼 운전에 재시도·미룸 한 단락), `tools/manual/deck_rest.js`(가상 그리퍼 운전 슬라이드 메모에 한 문장), `docs/trashsort_매뉴얼.pptx` 다시 만듦.

- [ ] **Step 1:** 수정 → PPT 다시 만들고 렌더 확인. **Step 2: 커밋** `docs(trashsort): grasp retry in spec and manual`
