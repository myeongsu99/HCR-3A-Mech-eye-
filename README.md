# trashsort

재활용품(캔·종이컵·페트병) 로봇 분류 소프트웨어 · 버전 0.1.0

3D 카메라로 집는 통 안의 캔·종이컵·페트병을 찾고, 협동 로봇이 종류별 담는 통으로 옮깁니다.
2D 딥러닝 인식(YOLO11m-seg 인스턴스 분할)과 3D 카메라 뎁스를 합쳐 물건마다 위치·높이·굵기를 구하고, 다른 물건이나 통 벽에 닿지 않는 잡을 자리를 계산합니다.

검증 구성: 한화 HCR-3A + Mech-Eye NANO-GL, 그리퍼 신호는 로봇 I/O → PLC.

## 폴더

| 폴더 | 내용 |
|---|---|
| `trashsort/` | 소프트웨어 (운영 화면, 현장 설정 도구, 배치 검토, 장비 드라이버) |
| `trashsort/final/최종보고서.md` | 동작 원리, 기능, 인식 모델, 카메라, 시험 결과 |
| `models/best.pt` | 인식 모델 (YOLO11m-seg, 캔·종이컵·페트병) |
| `sites/demo/` | 데모 현장 설정과 장비 없이 돌려 보는 재생 사진(`replay/`) |
| `docs/` | 사양서, 인수 시험 체크리스트 |
| `tests/` | 자동 시험 (장비 없이 시뮬레이터로) |

## 설치 (운영 PC)

- Windows 11, Python 3.11, NVIDIA GPU(CUDA), Chrome 또는 Edge
- Mech-Eye SDK 2.6.0 (`mecheyeapi`)
- PyTorch (CUDA)

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .
```

실물 HCR-3A에 붙일 때는 로봇 통신 모듈 폴더(`hcr3a_remote`)를 현장 설정 1단계(`site.json`의 `robot.sdk_path`)에 지정합니다.

## 실행

| 명령 | 화면 | 주소 |
|---|---|---|
| `python -m trashsort plan` | 배치 검토 (장비 없이) | http://127.0.0.1:8766 |
| `python -m trashsort setup --site sites/demo` | 현장 설정 1–6단계 | http://127.0.0.1:8765 |
| `python -m trashsort --site sites/demo` | 운영 화면 | http://127.0.0.1:8765 |

명령 끝에 `--sim sites/demo/replay`를 붙이면 장비 없이 시뮬레이터 로봇과 저장된 사진으로 모든 화면을 써 볼 수 있습니다.

## 시험

```powershell
.venv\Scripts\python -m unittest discover -s tests -t .
```

## 안전

화면의 정지·긴급정지는 안전 장치가 아닙니다. 로봇이 움직이는 동안에는 펜던트 비상정지를 누를 사람이 항상 있어야 합니다. 자세한 내용은 `docs/trashsort_사양서.md` 8절.
