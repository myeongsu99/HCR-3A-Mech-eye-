// trashsort 배치 검토 화면: /events(SSE)로 배치·검토 결과를 받고, 명령은 POST /plan/cmd {cmd, args}.
"use strict";

const view = View3D(document.getElementById("scene"));
const $ = (id) => document.getElementById(id);
const NAMES = { can: "캔", paper_cup: "종이컵", plastic_bottle: "페트병" };
let filledFor = null;

async function send(cmd, args) {
  try {
    const r = await fetch("/plan/cmd", { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify({ cmd, args: args || {} }) });
    const j = await r.json();
    $("msg").textContent = j.ok ? "" : j.message;
    return j;
  } catch (err) {
    $("msg").textContent = "명령을 보내지 못함: " + err;
    return { ok: false };
  }
}

function getPath(obj, path) { return path.split(".").reduce((o, k) => (o == null ? o : o[k]), obj); }
function setPath(obj, path, v) {
  const ks = path.split("."), last = ks.pop();
  const o = ks.reduce((a, k) => (a[k] = a[k] || (/^\d$/.test(k) ? [] : {})), obj);
  o[last] = v;
}
function fill(layout) {
  const key = JSON.stringify(layout);
  if (key === filledFor) return;
  filledFor = key;
  document.querySelectorAll("#inputs input[data-k]").forEach((el) => {
    const v = getPath(layout, el.dataset.k);
    el.value = v == null ? "" : Math.round(v * 100) / 100;
  });
}
function readLayout() {
  const out = { table: {}, source_bin: {}, bins: { can: [], paper_cup: [], plastic_bottle: [] }, home: {} };
  document.querySelectorAll("#inputs input[data-k]").forEach((el) => {
    const t = el.value.trim();
    setPath(out, el.dataset.k, t === "" || isNaN(Number(t)) ? t : Number(t));
  });
  return out;
}

function render(s) {
  fill(s.layout);
  const r = s.result || {};
  $("verdict").textContent = r.passed ? "합격 — 이 배치로 됩니다" : "불합격 — 아래 빨간 항목을 고치세요";
  $("verdict").className = r.passed ? "ok" : "ng";
  $("items").innerHTML = (r.items || []).map((i) =>
    `<div class="item ${i.ok ? "ok" : "ng"}"><b>${i.ok ? "✓" : "✗"} ${i.label}</b><span>${i.text}</span></div>`).join("");
  const t = r.timing;
  if (t) {
    $("t-mean").textContent = `평균 약 ${Math.round(t.mean)}초 / 개  ·  시간당 약 ${t.per_hour}개`;
    $("t-detail").textContent = Object.entries(t.per_bin).map(([k, v]) => `${NAMES[k]} 통: ${Math.round(v)}초`).join("\n") +
      `\n내역(평균): 이동 ${Math.round(t.move)}초 · 홈 사진 분석 ${Math.round(t.analysis)}초 · 정지 ${t.stop.toFixed(1)}초` +
      `\n추정 오차: 실측 사이클과 ±${t.error_pct}% 안`;
  } else {
    $("t-mean").textContent = "-";
    $("t-detail").textContent = "홈 자세를 먼저 고치세요";
  }
  $("log").textContent = (s.log || []).join("\n");
  view.update(s);
}

const es = new EventSource("/events");
es.onmessage = (e) => { $("conn").innerHTML = "<span>서버 연결됨</span>"; render(JSON.parse(e.data)); };
es.onerror = () => { $("conn").innerHTML = '<span style="background:#fde2e2">서버 연결 끊김 — 서버 창을 확인하세요</span>'; };

$("b-review").addEventListener("click", () => send("review", { layout: readLayout() }).then((j) => {
  if (j.ok) { filledFor = null; $("msg").textContent = j.message; }
}));
$("b-save").addEventListener("click", () => send("save", { folder: $("save-folder").value.trim() })
  .then((j) => { if (j.ok) $("msg").textContent = j.message; }));
