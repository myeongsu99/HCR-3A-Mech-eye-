const B = require("./build.js");
const { pres, C, HEX, W, sec, slide, title, badge, screen, SHOT, table, card, OUT, THEME, applyTheme } = B;

// ================= 표지 =================
sec("시작");
{
  const s = slide("TITLE");
  title(s, "trashsort 설치·운영 매뉴얼");
  s.addText([{ text: "재활용품(캔·종이컵·페트병) 로봇 분류 소프트웨어", options: { breakLine: true } },
             { text: "버전 0.1.0 · 검증 구성: 한화 HCR-3A + Mech-Eye NANO-GL", options: { fontSize: 15 } }],
            { placeholder: "body" });
  s.addNotes("통합 업체 엔지니어용 매뉴얼입니다. 배치 검토부터 설치, 현장 설정, 인수 시험, 운영까지 화면 순서대로 설명합니다.");
}

// ================= 작업 흐름 =================
{
  const s = slide("CONTENT");
  title(s, "작업 흐름");
  const steps = [
    ["배치 검토", "장비 사기 전\n배치가 되는지 계산", "plan"],
    ["설치·배선", "로봇·카메라·PLC\n네트워크와 I/O", ""],
    ["현장 설정", "1 연결 → 6 확인\n설정 보고서", "setup"],
    ["인수 시험", "체크리스트 A–G\n업체·고객 서명", ""],
    ["운영", "시작·정지·긴급정지\n홈으로", "운영"],
  ];
  const x0 = 0.6, bw = 2.2, gap = 0.3, y = 2.3;
  steps.forEach(([h, d], i) => {
    const x = x0 + i * (bw + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: bw, h: 2.4, rectRadius: 0.1,
      fill: { color: i === 2 ? C.accent1 : C.background2 }, line: { color: i === 2 ? C.accent1 : "D5DED8", width: 0.75 },
      objectName: "단계 " + h });
    badge(s, i + 1, x + bw / 2, y - 0.05, 0.28, "단계 번호 " + (i + 1));
    s.addText(h, { x: x + 0.1, y: y + 0.45, w: bw - 0.2, h: 0.6, fontSize: 20, bold: true, align: "center",
                   color: i === 2 ? C.background1 : C.text2, margin: 0, isTextBox: true });
    s.addText(d, { x: x + 0.15, y: y + 1.1, w: bw - 0.3, h: 1.1, fontSize: 13, align: "center",
                   color: i === 2 ? C.background1 : C.text1, margin: 0, isTextBox: true, valign: "top" });
    if (i < steps.length - 1) {
      s.addShape(pres.shapes.RIGHT_ARROW, { x: x + bw + 0.04, y: y + 1.05, w: 0.22, h: 0.3,
        fill: { color: "9AA89F" }, line: { type: "none" }, objectName: "화살표" });
    }
  });
  const cmds = [
    ["배치 검토", "python -m trashsort plan [--from <현장 폴더>]", "http://127.0.0.1:8766"],
    ["현장 설정", "python -m trashsort setup --site <현장 폴더>", "http://127.0.0.1:8765"],
    ["운영", "python -m trashsort --site <현장 폴더>", "http://127.0.0.1:8765"],
  ];
  table(s, [["화면", "실행 명령", "브라우저 주소"], ...cmds], 0.6, 5.2, 12.1, [1.6, 7.0, 3.5], { name: "실행 명령 표" });
  s.addNotes("모든 화면은 PC의 브라우저에서 엽니다. 명령 끝에 --sim <촬영 폴더>를 붙이면 장비 없이 시뮬레이터로 연습할 수 있습니다.");
}

// ================= 구성 =================
{
  const s = slide("CONTENT");
  title(s, "시스템 구성");
  const node = (x, y, w, h, head, sub, fill, txt) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
      line: { color: "B8C4BD", width: 0.75 }, objectName: head });
    s.addText([{ text: head, options: { bold: true, fontSize: 16, breakLine: true } }, { text: sub, options: { fontSize: 12 } }],
      { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: h - 0.2, color: txt, align: "center", valign: "middle", margin: 0, isTextBox: true });
  };
  const line = (x1, y1, x2, y2, label, lx, ly, lw) => {
    s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001,
      h: Math.abs(y2 - y1) || 0.001, flipV: (y2 < y1) !== (x2 < x1), line: { color: "5B6B61", width: 2 },
      objectName: "연결선 " + (label || "그리퍼") });
    if (label) s.addText(label, { x: lx, y: ly, w: lw || 2.2, h: 0.32, fontSize: 12, color: "5B6B61",
      align: "center", margin: 0, isTextBox: true, fill: { color: "FFFFFF" } });
  };
  node(0.6, 2.6, 2.8, 1.6, "운영 PC", "trashsort\n브라우저 화면", C.accent1, C.background1);
  node(5.2, 1.4, 3.0, 1.5, "로봇 제어기", "HCR-3A\n원격 포트 20001", C.background2, C.text1);
  node(5.2, 4.0, 3.0, 1.5, "3D 카메라", "Mech-Eye NANO-GL\n로봇 6축에 장착", C.background2, C.text1);
  node(10.0, 1.4, 2.7, 1.5, "PLC", "예: LS XBC-DR30SU\n열림·닫힘 램프", C.background2, C.text1);
  node(10.0, 4.0, 2.7, 1.5, "그리퍼", "PLC가 구동\n(업체 준비)", C.background2, C.text1);
  line(3.4, 3.0, 5.2, 2.15, "이더넷 (이동·I/O)", 3.15, 2.2, 2.0);
  line(3.4, 3.8, 5.2, 4.75, "이더넷 (사진)", 3.25, 4.45, 1.8);
  line(8.2, 1.9, 10.0, 1.9, "DO0·DO1 → 명령", 8.15, 1.45, 1.9);
  line(8.2, 2.4, 10.0, 2.4, "DI0·DI1 ← 램프", 8.15, 2.5, 1.9);
  line(11.35, 2.9, 11.35, 4.0, "", 0, 0);
  s.addText("화면의 정지·긴급정지는 안전 장치가 아닙니다. 로봇이 움직이는 동안 펜던트 비상정지를 누를 사람이 항상 있어야 합니다.",
    { x: 0.6, y: 6.1, w: 12.1, h: 0.6, fontSize: 14, bold: true, color: C.accent3, margin: 0, isTextBox: true, objectName: "안전 문구" });
  s.addNotes("PC 한 대가 로봇 제어기와 카메라에 이더넷으로 연결됩니다. 그리퍼는 PLC가 움직이고, 로봇 DO로 명령하고 DI로 열림·닫힘을 확인합니다. trashsort는 로봇 이동용과 I/O용으로 연결을 두 개 엽니다.");
}

// ================= 설치 =================
sec("설치");
{
  const s = slide("SECTION");
  title(s, "설치와 배선");
  s.addText("PC 준비 · 그리퍼 신호 배선 · PLC 프로그램", { placeholder: "body" });
}
{
  const s = slide("CONTENT");
  title(s, "PC 준비");
  card(s, 0.6, 1.35, 5.9, 2.6, "요구 사양",
    "Windows 11 · Python 3.11\nNVIDIA GPU (CUDA) — 인식 모델을 GPU에서 실행\nChrome 또는 Edge\n로봇·카메라와 같은 유선 네트워크 (예: 192.168.10.x)", { num: 1 });
  card(s, 6.8, 1.35, 5.9, 2.6, "설치",
    "1) Mech-Eye SDK 2.6.0 설치\n2) trashsort 폴더에서  pip install -e .\n3) PyTorch(CUDA), mecheyeapi 설치\n4) 인식 모델 파일(best.pt)을 PC에 복사", { num: 2 });
  card(s, 0.6, 4.25, 5.9, 2.5, "로봇 준비",
    "펜던트에서 서보 켜기\n원격 연결은 trashsort 하나만 (펜던트 프로그램·다른 원격 프로그램은 끔)\n속도 배율은 0.25 이하만 받습니다", { num: 3 });
  card(s, 6.8, 4.25, 5.9, 2.5, "장비 없이 연습",
    "명령 끝에 --sim sites/demo/replay\n시뮬레이터 로봇 + 저장된 사진으로 모든 화면을 그대로 써 볼 수 있습니다", { num: 4 });
  s.addNotes("현장에 가기 전에 --sim으로 화면을 익혀 두면 설정 시간이 줄어듭니다.");
}
{
  const s = slide("CONTENT");
  title(s, "그리퍼 신호 배선 (로봇 I/O → PLC)");
  table(s, [
    ["로봇 제어기", "PLC (예: LS XBC-DR30SU)", "뜻"],
    ["DO0", "입력 P00", "열기 명령"],
    ["DO1", "입력 P02", "닫기 명령"],
    ["DO 0V", "입력 COM", "입력 회로 공통"],
    ["DI 24V", "출력 COM3 (P44–P47)", "출력 접점 공통"],
    ["DI0", "출력 P44", "열림 (열림 램프)"],
    ["DI1", "출력 P45", "닫힘 (닫힘 램프)"],
  ], 0.6, 1.4, 7.2, [1.8, 3.0, 2.4], { name: "배선표", rowH: 0.5, fontSize: 14 });
  card(s, 8.2, 1.4, 4.5, 2.3, "배선 전에",
    "로봇 제어기와 PLC 전원을 모두 끕니다.\n입력 COM·COM3에 다른 전원(+24V, 0V)이 물려 있으면 떼고 연결합니다. 남겨 두면 단락됩니다.",
    { fill: "FDECEA", line: "F3B9B3", headColor: C.accent3 });
  card(s, 8.2, 3.95, 4.5, 2.25, "확인할 것",
    "로봇 DO: 켜질 때 +24V 출력(소스형)\n로봇 DI: +24V가 들어오면 켜짐\n로봇 사용 설명서의 I/O 절에서 확인합니다.");
  s.addText("번호는 현장 설정 1단계에서 바꿀 수 있습니다 (기본 DO0·DO1, DI0·DI1).",
    { x: 0.6, y: 5.25, w: 7.2, h: 0.4, fontSize: 13, color: "5B6B61", margin: 0, isTextBox: true });
  s.addNotes("로봇 DO가 PLC 입력을 켜고, PLC 출력 접점이 로봇 DI에 24V를 돌려줍니다. 전원은 모두 로봇 제어기 쪽에서 나오므로 따로 0V를 묶지 않습니다.");
}
{
  const s = slide("CONTENT");
  title(s, "PLC 프로그램");
  table(s, [
    ["입력 상태", "P44 (열림)", "P45 (닫힘)"],
    ["P00(열기)만 켜짐", "켬", "끔"],
    ["P02(닫기)만 켜짐", "끔", "켬"],
    ["둘 다 켜짐 / 둘 다 꺼짐", "그대로", "그대로"],
  ], 0.6, 1.5, 7.2, [3.4, 1.9, 1.9], { name: "래더 동작표", rowH: 0.6, fontSize: 15 });
  card(s, 8.2, 1.5, 4.5, 4.2, "trashsort가 하는 일",
    "열기: DO1을 끄고 DO0을 켭니다. 2초 안에 DI0=1, DI1=0이면 확인.\n\n닫기: DO0을 끄고 DO1을 켭니다. 2초 안에 DI1=1, DI0=0이면 확인.\n\n확인이 안 되면 운전을 일시정지하고 사유를 보여 줍니다.");
  s.addText("램프로 열림·닫힘만 확인하므로 잡았는지는 모릅니다. 이 방식에서 로봇은 잡는 높이까지 내려가지 않고 공중에서 사이클을 돕니다.",
    { x: 0.6, y: 4.3, w: 7.2, h: 1.0, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, objectName: "공중 운전 안내" });
  s.addNotes("반대쪽 출력을 먼저 끄기 때문에 두 입력이 동시에 켜지는 순간이 없습니다. 동시에 켜져도 PLC는 상태를 바꾸지 않습니다.");
}

// ================= 배치 검토 =================
sec("배치 검토");
{
  const s = slide("SECTION");
  title(s, "배치 검토");
  s.addText("장비를 사기 전·현장에 가기 전에, 작업대와 통 배치가 되는지 계산합니다 (장비 연결 없음)", { placeholder: "body" });
}
screen("배치 검토 화면", SHOT("p1_plan_pass.png"),
  [[1, 180, 115], [2, 180, 792], [3, 770, 120], [4, 1380, 92], [5, 1380, 555], [6, 1380, 888]],
  [[1, "배치 입력", "작업대, 집는 통(안쪽 바닥), 담는 통 3개, 홈. 로봇 베이스 기준 mm"],
   [2, "검토", "입력값으로 다시 계산합니다"],
   [3, "3D", "로봇(홈), 사진 범위(주황), 통별 경로(파랑), 문제 자세(빨간 점)"],
   [4, "검토 결과", "홈 자세 · 카메라 거리 · 사진 범위 · 통마다 경로 15개"],
   [5, "예상 사이클 시간", "통별 시간, 평균, 시간당 개수 (속도 20%, 실측 맞춤 ±7%)"],
   [6, "초안으로 저장", "현장 폴더에 site.json 초안 저장 → 현장 설정에서 이어서"]],
  { notes: "--from <현장 폴더>로 기존 현장 배치를 불러올 수도 있습니다. 저장한 폴더를 현장 설정 도구로 열면 3·4·5단계가 '초안'으로 표시됩니다." });
screen("불합격일 때", SHOT("p2_plan_fail.png"),
  [[1, 1380, 470], [2, 770, 490], [3, 180, 530]],
  [[1, "빨간 항목", "어느 통의 어느 경로가 왜 안 되는지 문구로 보여 줍니다 (예: 홈에서 431mm > 400mm)"],
   [2, "빨간 점", "갈 수 없는 자세가 3D에 표시됩니다"],
   [3, "고치고 다시 검토", "통 위치를 옮기고 [검토]를 누릅니다. 모든 항목이 ✓이면 합격"]],
  { notes: "예시는 페트병 통을 (900, 0)으로 옮긴 경우입니다. 홈에서 400mm를 넘어 불합격입니다." });

// ================= 현장 설정 =================
sec("현장 설정");
{
  const s = slide("SECTION");
  title(s, "현장 설정");
  s.addText("python -m trashsort setup --site <현장 폴더> · 1 연결 → 2 손눈 보정 → 3 홈 → 4 담는 통 → 5 작업대·집는 통 → 6 확인", { placeholder: "body" });
}
screen("현장 설정 화면 구성", SHOT("s4_handeye_result.png"),
  [[1, 120, 85], [2, 700, 90], [3, 700, 640], [4, 1260, 90], [5, 1370, 236], [6, 1260, 337]],
  [[1, "단계 목록", "순서대로 열립니다. 저장됨 · 열림 · 잠김 · 다시 확인 필요 · 초안"],
   [2, "3D", "로봇·카메라·통·작업대·보정판을 실제 자세대로 그립니다"],
   [3, "조그", "누를 때마다 한 번 이동. 경로 검사에 걸리면 움직이지 않음"],
   [4, "상태와 배지", "준비 · 실행 · 긴급정지, 로봇 연결 · 서보 · 속도 · 그리퍼 상태"],
   [5, "긴급정지 / 정지", "화면에서 멈춤. 안전 장치는 아니므로 펜던트 비상정지 담당자 필수"],
   [6, "단계 내용", "고른 단계의 입력과 버튼"]],
  { crop: false, notes: "로봇은 화면 버튼을 누를 때만 움직이고, 자동으로 이어 가지 않습니다. 앞 단계를 고치면 그 값에 기대는 뒤 단계는 '다시 확인 필요'로 바뀝니다." });
screen("1 연결", SHOT("s2_connect_gripper.png", 1600, 1120),
  [[1, 1190, 420], [2, 1190, 593], [3, 1190, 650], [4, 1190, 708], [5, 1190, 840], [6, 1368, 932], [7, 1368, 980]],
  [[1, "로봇", "IP, 속도 배율(0.25 이하), 통신 모듈 폴더"],
   [2, "카메라와 인식 모델", "카메라 설정 그룹·일련번호, 모델 파일(best.pt) 경로"],
   [3, "그리퍼 신호", "없음(가짜) 또는 로봇 I/O → PLC"],
   [4, "DO·DI 번호", "열기·닫기 명령 DO, 열림·닫힘 확인 DI (배선과 같게)"],
   [5, "가상 그리퍼로 잡기 확인", "설정을 끝낸 뒤, 플랜지를 비우고 켬"],
   [6, "연결 시험 · 저장", "로봇 상태와 카메라 사진 한 장을 확인하고 저장"],
   [7, "그리퍼 열기 / 닫기", "로봇은 움직이지 않고 PLC 램프로 확인. 아래 줄에 DO·DI 상태"]],
  { notes: "연결에 실패하면 원인 문구가 나옵니다(예: 서보가 꺼져 있습니다). 그리퍼 버튼을 누르면 2초 안에 '그리퍼 열림 확인'이 떠야 하고, PLC의 열림 램프가 켜져야 합니다." });
screen("2 손눈 보정 — 준비", SHOT("s3_handeye_preview.png"),
  [[1, 1190, 380], [2, 1190, 460], [3, 1273, 502], [4, 1370, 820]],
  [[1, "보정판 놓기", "A4로 인쇄한 보정판을 작업대에. 카메라 아래 300–450mm"],
   [2, "칸 6개 길이", "인쇄한 보정판의 칸 6개 길이를 자로 재어 입력 (인쇄 배율 보정)"],
   [3, "미리보기", "코너가 12개 이상이면 시작할 수 있습니다"],
   [4, "미리보기 사진", "찾은 코너 수가 사진 위에 표시됩니다"]],
  { notes: "보정판 PDF는 trashsort/setup/charuco 폴더에 있습니다. 인쇄할 때 배율이 바뀌므로 반드시 자로 잰 값을 넣습니다." });
screen("2 손눈 보정 — 수집과 결과", SHOT("s4_handeye_result.png"),
  [[1, 1390, 502, "in"], [2, 1190, 536], [3, 1190, 575], [4, 1368, 643]],
  [[1, "수집 시작 ▲", "로봇이 16자세를 돌며 찍습니다 (약 3분). 비상정지 담당자 필수"],
   [2, "진행", "찍은 자세 수"],
   [3, "결과", "장착 방식, 흩어짐 (합격 2.0mm · 1.0° 이하), 가장 벗어난 자세"],
   [4, "저장", "hand_eye.json 저장. 불합격이면 6단계가 막힙니다"]],
  { notes: "수집은 장착 확인(위로 10mm, 6축 10°)부터 시작합니다. 거부된 자세는 건너뛰고, 연속 3개가 거부되면 멈춥니다." });

// 3·4·5단계와 6단계는 아래 별도 파일 조각에서
require("./deck_rest.js")(B);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})();
