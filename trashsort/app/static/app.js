// trashsort 운영 화면: /events(SSE) 상태로 3D 로봇·상태를 그리고 버튼은 POST /cmd.
// 좌표는 로봇 베이스 기준 mm, z 위. 작업대·집는 통·메시 이름은 서버(site.json)에서 받는다.
"use strict";

const NAMES = { can: "캔", paper_cup: "종이컵", plastic_bottle: "페트병" };
const ENABLE = {                      // 상태별 누를 수 있는 버튼(runner.py와 같음)
  "준비": ["start", "home", "estop"], "실행": ["pause", "estop"], "대기": ["pause", "estop"],
  "일시정지": ["resume", "home", "estop"], "긴급정지": ["reset", "estop"], "연결 안 됨": [],
};

// ---------- 3D (view3d.js) ----------
const view = View3D(document.getElementById("scene"));

// ---------- 상태 ----------
const $ = (id) => document.getElementById(id);
const fmt = (a, d = 1) => (a ? a.map((v) => v.toFixed(d)).join(", ") : "-");
let state = "연결 안 됨", imgSeen = {}, realVirtual = false, flangeConfirmed = false, markN = 0, markTimer = null, cloudOn = true;
function render(s) {
  state = s.state;
  const real = s.source === "실물";
  $("source").textContent = real ? "실물 로봇" : "가상 (장비 없이)";
  $("source").className = "source " + (real ? "real" : "virtual");
  document.body.className = real ? "real" : "virtual";
  document.title = (real ? "[실물] " : "[가상] ") + "trashsort";
  $("state").textContent = s.state;
  $("state").className = "s-" + s.state.split(" ")[0];
  $("reason").textContent = s.reason || "";
  const vg = s.vg || null;
  realVirtual = real && s.mode === "가상 그리퍼";
  const mode = s.mode === "가상 그리퍼" ? `${real ? "실물" : "가상"} + 가상 그리퍼` : s.mode;
  const b = [s.connected ? "로봇 연결됨" : "로봇 연결 안 됨", s.servo ? "서보 켜짐" : "서보 꺼짐",
             s.speed != null ? `속도 ${Math.round(s.speed * 100)}%` : "속도 -", mode];
  $("vbanner").style.display = s.mode === "가상 그리퍼" ? "block" : "none";
  document.querySelectorAll(".vrow").forEach((r) => { r.style.display = vg ? "table-row" : "none"; });
  $("b-cloud").style.display = vg ? "block" : "none";
  if (vg) {
    $("vg-count").textContent = `성공 ${vg.ok} / 시도 ${vg.tries}`;
    if (vg.mark && vg.mark.n !== markN) {        // 닫을 때마다 판정 결과를 3초 보여 줌(일시정지 중에는 계속)
      markN = vg.mark.n;
      $("vmark").textContent = vg.mark.ok ? "가상 잡기 성공" : "가상 잡기 실패: " + vg.mark.reason;
      $("vmark").className = vg.mark.ok ? "ok" : "ng";
      clearTimeout(markTimer);
      const hide = () => {
        if (state.startsWith("일시정지")) { markTimer = setTimeout(hide, 500); return; }
        $("vmark").className = "";
      };
      markTimer = setTimeout(hide, 3000);
    }
  }
  if (s.warnings && s.warnings.length) b.push("경고: " + s.warnings[0]);
  $("badges").innerHTML = b.map((t) => `<span>${t}</span>`).join("");
  $("pos").textContent = s.position ? `(${fmt(s.position)})` : "-";
  $("ori").textContent = s.orientation ? `(${fmt(s.orientation)})` : "-";
  $("joint").textContent = s.joint ? `[${fmt(s.joint)}]` : "-";
  $("home").textContent = s.home_mm != null ? `${s.home_mm.toFixed(1)} mm` : "-";
  $("target").textContent = s.target ? `${NAMES[s.target.cls] || s.target.cls} (${fmt(s.target.center.slice(0, 2), 0)})` : "-";
  const allowed = ENABLE[s.state] || [];
  document.querySelectorAll("button[data-cmd]").forEach((btn) => {
    btn.disabled = !(s.connected && allowed.includes(btn.dataset.cmd));
  });
  const log = $("log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  log.textContent = (s.log || []).join("\n");
  if (atBottom) log.scrollTop = log.scrollHeight;
  for (const name of ["home", "check"]) {
    const n = (s.images || {})[name];
    if (n && n !== imgSeen[name]) { imgSeen[name] = n; $("img-" + name).src = `/img/${name}.jpg?n=${n}`; }
  }
  view.update(s);
}

const es = new EventSource("/events");
es.onmessage = (e) => { $("conn").innerHTML = "<span>서버 연결됨</span>"; render(JSON.parse(e.data)); };
es.onerror = () => {
  $("conn").innerHTML = '<span style="background:#fde2e2">서버 연결 끊김 — 서버 창을 확인하세요</span>';
  document.querySelectorAll("button[data-cmd]").forEach((btn) => { btn.disabled = btn.dataset.cmd !== "estop"; });
};

async function send(cmd) {
  if (cmd === "start" && realVirtual && !flangeConfirmed) {   // 실물 + 가상 그리퍼: 처음 시작 전에 한 번
    if (!confirm("로봇 플랜지에 아무것도 달려 있지 않습니까(카메라만)? 잡는 높이까지 내려갑니다.")) return;
    flangeConfirmed = true;
  }
  try {
    const r = await fetch("/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cmd }) });
    const j = await r.json();
    $("msg").textContent = j.ok ? "" : j.message;
  } catch (err) {
    $("msg").textContent = "명령을 보내지 못함: " + err;
  }
}
document.querySelectorAll("button[data-cmd]").forEach((btn) => btn.addEventListener("click", () => send(btn.dataset.cmd)));
$("b-cloud").addEventListener("click", () => {
  cloudOn = !cloudOn;
  view.showCloud(cloudOn);
  $("b-cloud").textContent = cloudOn ? "점구름 끄기" : "점구름 켜기";
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { e.preventDefault(); send("estop"); }
  else if (e.code === "Space" && (state === "실행" || state === "대기")) { e.preventDefault(); send("pause"); }
});
