# 매뉴얼 PPT 만들기

`docs/trashsort_매뉴얼.pptx`를 장비 없이 다시 만듭니다. 화면이 바뀌면 1–3을 다시 실행합니다.

필요한 것: 저장소 `.venv`, Node.js, Google Chrome(헤드리스 캡처), PowerPoint(4번만).

```powershell
# 저장소 맨 위에서
.venv\Scripts\python.exe tools\manual\shots.py         # 1. 화면 캡처 → tools\manual\shots\ (약 3분)
cd tools\manual; npm ci                                 # 2. 처음 한 번
node deck.js ..\..\docs\trashsort_매뉴얼.pptx           # 3. PPT 만들기
.\render.ps1 ..\..\docs\trashsort_매뉴얼.pptx render   # 4. 슬라이드 그림으로 확인(선택)
```

| 파일 | 내용 |
|---|---|
| `shots.py` | 배치 검토 → 현장 설정 1–6 → 운영 → 가상 그리퍼 운전 화면을 가상 장비로 띄워 캡처하고, `crops.json`의 영역을 잘라 `*_crop.png`를 만듭니다 |
| `crops.json` | 단계 화면에서 잘라 낼 패널 영역(화소 x0, y0, x1, y1). 화면 배치가 바뀌면 고칩니다 |
| `build.js` | 테마·레이아웃·공통 도우미(화면 + 번호 + 설명) |
| `deck.js`, `deck_rest.js` | 슬라이드 내용 |
| `render.ps1` | PowerPoint로 슬라이드를 PNG로 내보냅니다 |
| `apply_theme.js` | 테마 색을 PPT에 씁니다 (Apache-2.0, `LICENSE-apply_theme.txt`) |
| `video_cover.py` | 데모 영상에서 표지 장면(재생 전에 보이는 그림)을 뽑습니다 |

## 데모 영상 (27번 슬라이드)

```powershell
# 영상을 tools\manual\media\demo.mp4 로 둔 뒤, 저장소 맨 위에서
.venv\Scripts\python.exe tools\manual\video_cover.py 5   # 5초 장면을 표지로 (숫자 생략 시 3초)
cd tools\manual; node deck.js ..\..\docs\trashsort_매뉴얼.pptx
```

`media\demo.mp4`가 없으면 자리 표시만 들어갑니다. `media\` 폴더는 커밋하지 않습니다.

**파일:** MP4(H.264), 가로, 720p 이상. PPT 파일이 커지므로 1–2분, 50MB 안쪽으로 줄입니다. 여러 컷은 한 파일로 이어 붙입니다(예: Windows Clipchamp).

**찍을 장면** (공중 운전, 펜던트 비상정지 담당자 대기)

| 순서 | 장면 | 요령 |
|---|---|---|
| 1 | 셀 전체: 로봇, 집는 통, 담는 통 3개, PLC 램프가 한 화면에 | 삼각대로 고정. 램프가 화면 안에 보이게 |
| 2 | 운영 화면에서 [시작] | 화면 녹화(Win+Alt+R)나 어깨 너머로 |
| 3 | 캔·종이컵·페트병 한 사이클씩: 물건 위로 → 닫힘 램프(P45) → 담는 통 위 → 열림 램프(P44) | 1번 구도 그대로. 사이클 사이에 물건을 손으로 치움 |
| 4 | 램프 가까이 (끼워 넣을 컷) | 열림·닫힘이 바뀌는 순간 |
| 5 | [정지 (일시)] → [계속] | 로봇이 멈췄다가 이어 가는 모습 |
