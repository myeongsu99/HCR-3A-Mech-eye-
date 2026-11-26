# trashsort 제품 구조와 장비 연결 규격

## 제품

`trashsort`: 로봇 솔루션 회사(통합 업체)에 공급하는 재활용품 분류 소프트웨어.
카메라로 집는 통 안의 캔·종이컵·페트병을 찾아 로봇이 종류별 통에 옮긴다. 로봇·카메라·그리퍼·통은 업체가 갖춘다.

- 검증 구성: 한화 HCR-3A + Mech-Eye NANO-GL.
- 다른 로봇·카메라·그리퍼: 아래 연결 규격대로 드라이버를 붙인다.
- 로봇 제어: trashsort가 로봇에 직접 이동 명령을 보낸다.

## 범위

포함
1. `trashsort/` 패키지: 화면 서버 → 반복 사이클 → 촬영·계획·이동 → 장비. 동작은 `spike/` 시제품과 같다.
2. 장비 연결 규격(`trashsort/drivers/base.py`)과 구현 두 가지씩: 실물(HCR-3A, NANO-GL)과 시뮬레이터.
3. 현장 설정 파일 하나(`site.json`).
4. 실행: `python -m trashsort --site sites/demo`(실물), `... --sim <촬영 폴더>`(장비 없이).

제외
- 현장 설정 화면, 배치 시뮬레이터, 매뉴얼, 사양서, 인수 시험(다음 단계).
- 검증 구성 밖의 실물 드라이버, 로봇 프로그램이 주인인 연동 방식, 설치 프로그램·라이선스, 학습 도구.
- 손눈 보정 수집·통 자리 가르치기 도구(설정 도구 단계). 이번엔 보정 결과를 읽는 쪽만.
- `spike/` 수정·삭제.

## 제약

- Windows, Python 3.11. 새 의존성 없음(설정은 JSON).
- HCR-3A 통신은 외부 구성 요소 `hcr3a_remote`를 그대로 쓴다(수정하지 않음).
- 인식 모델(`best.pt`, 45MB)은 저장소 밖, 설정 파일에 경로.
- 로봇에는 한 번에 한 프로그램만 연결.

## 구조

```
trashsort/
  __init__.py            버전
  __main__.py            python -m trashsort → app.server
  config.py              SiteConfig 읽기·쓰기·검사
  drivers/
    base.py              Robot / Camera / Gripper 규격 + RobotState, Frame, RobotModel
    registry.py          설정의 driver 이름 → 클래스
    hcr3a.py             hcr3a_remote 세션 감싸기
    mecheye.py           Mech-Eye 카메라
    gripper.py           FakeGripper, PlcGripper(미완)
    sim.py               SimRobot, ReplayCamera
  core/
    geometry.py          자세·회전·보간·카메라 장착 변환
    kin.py               DH 운동학(RobotModel을 받음): fk, ik, 경로 검사
    vision.py            검출, 작업대 면, 픽셀 → 베이스 좌표
    grasp_plan.py        잡을 자리·충돌 검사
    cell.py              PickCell, 사이클 경로, 통, 촬영 결과, 치움 판정
    motion.py            도착 확인 이동, 홈으로
    runner.py            반복 사이클 상태 기계(시작·일시정지·계속·긴급정지)
  app/
    server.py, static/   운영 화면. 메시는 static/models/<모델 이름>/
  tools/                 CAD → 메시
tests/                   기능 시험 + 드라이버 규격 시험
sites/demo/              데모 현장 설정
pyproject.toml           pip install -e .
```

## 연결 규격

```
Robot
  model: RobotModel            DH, 관절 범위, 홈 관절, 메시 이름, (선택) 자체 fk/ik
  state() -> RobotState|None   position, orientation(플랜지, mm·deg, Rz·Ry·Rx), joint, servo_on, moving,
                               speed(0~1), can_move, warnings
  events() -> [RobotEvent]     쌓인 컨트롤러 알림(거부 rejected / 그 밖 error)을 꺼냄
  move_linear(pos, ori)        보내기만 하고 기다리지 않음
  move_joint(q)
  stop(); set_speed(f); close()
Camera
  K                            3×3 내부 행렬
  capture() -> Frame           rgb(H,W,3 uint8), depth(H,W, mm, 없으면 nan)
  close()
Gripper
  open(width_mm); close(force) -> bool(잡힘); real: bool
  (그리퍼 치수 GripperSpec은 이번엔 core 기본값, 설정 항목화는 설정 도구 단계)
```

- 장비별 내부 처리(HCR의 상태 갱신·알림 등)는 드라이버 안에서 끝낸다.
- 도착 확인·경로 검사·정지 잠금은 core에 있어 어떤 드라이버든 같은 안전 동작을 한다.
- 규격 시험 `tests/test_drivers.py`: 같은 시험을 시뮬레이터 드라이버와 HCR-3A 드라이버(가짜 세션)에 돌린다. 새 드라이버도 이 시험을 통과해야 한다.
- 시뮬레이터 로봇의 `can_move` = 움직이는 중이 아니면 참.

## 현장 설정 (site.json)

```json
{
  "site": "demo",
  "robot":   {"driver": "hcr3a", "host": "192.168.10.100", "speed": 0.20, "sdk_path": "<hcr3a_remote 폴더>"},
  "camera":  {"driver": "mecheye", "mount": "wrist+", "hand_eye": "hand_eye.json", "user_set": "123"},
  "gripper": {"driver": "fake"},
  "model":   "<인식 모델 경로>",
  "home":    {"position": [...], "orientation": [...]},
  "bins":    {"can": {...}, "paper_cup": {...}, "plastic_bottle": {...}},
  "workspace": {"table": [...], "source_bin": {...}}
}
```
- 상대 경로는 site.json 폴더 기준.
- 읽을 때 검사: 빠진 키, 모르는 driver 이름, 없는 파일 → 고칠 곳을 알려 주는 오류.
- `workspace`는 운영 화면이 서버에서 받아 그린다.

## 작업 순서 (단계마다 시험 통과 후 커밋)

1. `pyproject.toml`, `config.py`, `drivers/base.py`, 시뮬레이터 드라이버, 규격 시험.
2. core 수학·인식(geometry, kin, vision, grasp_plan).
3. cell, motion, runner.
4. app/server, static, 메시. `--sim` 전 사이클이 시제품 `--sim`과 같은 기록을 내는지 비교.
5. hcr3a·mecheye 드라이버, `sites/demo`.
6. 실물 연결만(움직이지 않음): 화면의 자세·관절이 펜던트와 맞는지 확인.

## 합격 기준

- 옮긴 기능 시험 전부 통과.
- `--sim` 한 사이클의 기록·경로 점이 시제품과 같음(0.01mm 안).
- 규격 시험이 시뮬레이터·HCR-3A 드라이버 양쪽에서 통과.
- 실물 연결 시 화면 값 = 펜던트 값(펜던트 TCP는 플랜지 +90mm).
