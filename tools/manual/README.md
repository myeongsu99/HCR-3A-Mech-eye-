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
| `shots.py` | 배치 검토 → 현장 설정 1–6 → 운영 화면을 가상 장비로 띄워 캡처하고, `crops.json`의 영역을 잘라 `*_crop.png`를 만듭니다 |
| `crops.json` | 단계 화면에서 잘라 낼 패널 영역(화소 x0, y0, x1, y1). 화면 배치가 바뀌면 고칩니다 |
| `build.js` | 테마·레이아웃·공통 도우미(화면 + 번호 + 설명) |
| `deck.js`, `deck_rest.js` | 슬라이드 내용 |
| `render.ps1` | PowerPoint로 슬라이드를 PNG로 내보냅니다 |
| `apply_theme.js` | 테마 색을 PPT에 씁니다 (Apache-2.0, `LICENSE-apply_theme.txt`) |

데모 영상은 27번 슬라이드 자리에 넣습니다.
