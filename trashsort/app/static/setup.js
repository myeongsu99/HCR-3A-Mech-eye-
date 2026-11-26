// trashsort 현장 설정 화면: /events(SSE) 상태로 단계·3D를 그리고, 명령은 POST /setup/cmd {cmd, args}.
"use strict";

const view = View3D(document.getElementById("scene"));
const $ = (id) => document.getElementById(id);
const fmt = (a, d = 1) => (a ? a.map((v) => v.toFixed(d)).join(", ") : "-");
let snap = { state: "연결 안 됨", steps: {} };
let selected = "connect";
let filled = false;
const imgSeen = {};
const PANELS = {};                       // 단계별 화면 갱신 함수(뒤 단계가 더함)

async function send(cmd, args) {
  try {
    const r = await fetch("/setup/cmd", { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify({ cmd, args: args || {} }) });
    const j = await r.json();
    $("msg").textContent = j.ok ? "" : j.message;
    return j;
  } catch (err) {
    $("msg").textContent = "명령을 보내지 못함: " + err;
    return { ok: false };
  }
}

function select(step) {
  if ((snap.steps[step] || "잠김") === "잠김") return;
  selected = step;
  document.querySelectorAll("#steps li").forEach((li) => li.classList.toggle("sel", li.dataset.step === step));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("on", p.dataset.panel === step));
}
document.querySelectorAll("#steps li").forEach((li) => li.addEventListener("click", () => select(li.dataset.step)));

function showImage(name, imgId) {
  const n = (snap.images || {})[name];
  if (n && n !== imgSeen[imgId]) { imgSeen[imgId] = n; $(imgId).src = `/img/${name}.jpg?n=${n}`; }
}

function fillConnect(site) {
  if (filled || !site) return;
  filled = true;
  const r = site.robot || {}, c = site.camera || {};
  $("c-site").value = site.site || "";
  if (r.host) $("c-host").value = r.host;
  if (r.speed) $("c-speed").value = r.speed;
  $("c-sdk").value = r.sdk_path || "";
  if (c.user_set) $("c-userset").value = c.user_set;
  $("c-serial").value = c.serial || "";
  $("c-model").value = site.model || "";
}

function render(s) {
  snap = s;
  const real = s.source === "실물";
  $("source").textContent = real ? "실물 로봇" : "가상 (장비 없이)";
  $("source").className = "source " + (real ? "real" : "virtual");
  document.body.className = real ? "real" : "virtual";
  document.title = (real ? "[실물] " : "[가상] ") + "trashsort 현장 설정";
  $("site").innerHTML = `<span>현장: ${(s.site && s.site.site) || "-"}</span>`;
  $("state").textContent = s.state;
  $("state").className = "s-" + s.state.split(" ")[0];
  $("reason").textContent = s.reason || "";
  const b = [s.connected ? "로봇 연결됨" : "로봇 연결 안 됨", s.servo ? "서보 켜짐" : "서보 꺼짐",
             s.speed != null ? `속도 ${Math.round(s.speed * 100)}%` : "속도 -"];
  if (s.warnings && s.warnings.length) b.push("경고: " + s.warnings[0]);
  $("badges").innerHTML = b.map((t) => `<span>${t}</span>`).join("");
  document.querySelectorAll("#steps li").forEach((li) => {
    const st = s.steps[li.dataset.step] || "잠김";
    li.querySelector(".st").textContent = st;
    li.className = st.split(" ")[0] + (li.dataset.step === selected ? " sel" : "");
  });
  const tip = s.tool_tip ? ` · 도구 끝 (${fmt(s.tool_tip)})` : "";
  $("pose").textContent = `플랜지 (${fmt(s.position)}) / (${fmt(s.orientation)})${tip} · 관절 [${fmt(s.joint)}]`;
  const ready = s.connected && s.state === "준비";
  document.querySelectorAll("#jog button").forEach((btn) => { btn.disabled = !ready; });
  $("b-stop").disabled = s.state !== "실행";
  $("b-reset").disabled = s.state !== "긴급정지";
  $("b-connect").disabled = !(s.state === "준비" || s.state === "연결 안 됨");
  const log = $("log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  log.textContent = (s.log || []).join("\n");
  if (atBottom) log.scrollTop = log.scrollHeight;
  fillConnect(s.site);
  showImage("camera", "img-camera");
  for (const fn of Object.values(PANELS)) fn(s);
  view.update(s);
}

const es = new EventSource("/events");
let first = true;
es.onmessage = (e) => {
  $("conn").innerHTML = "<span>서버 연결됨</span>";
  render(JSON.parse(e.data));
  if (first) { first = false; select(location.hash.slice(1) || "connect"); }
};
es.onerror = () => {
  $("conn").innerHTML = '<span style="background:#fde2e2">서버 연결 끊김 — 서버 창을 확인하세요</span>';
};

document.querySelectorAll("button[data-cmd]").forEach((btn) => btn.addEventListener("click", () => send(btn.dataset.cmd)));
$("b-connect").addEventListener("click", () => send("connect", {
  site: $("c-site").value.trim(),
  robot: { driver: "hcr3a", host: $("c-host").value.trim(), speed: parseFloat($("c-speed").value), sdk_path: $("c-sdk").value.trim() },
  camera: Object.assign({ driver: "mecheye", user_set: $("c-userset").value.trim() },
                        $("c-serial").value.trim() ? { serial: $("c-serial").value.trim() } : {}),
  model: $("c-model").value.trim(),
}));

// ---------- 조그 ----------
function jogStep(axis) {
  const v = parseFloat(document.querySelector('input[name="step"]:checked').value);
  const rot = axis === "rz" || /^\d$/.test(axis);
  return rot ? (v === 1 ? 1 : 5) : v;
}
function jog(spec) {
  const [axis, sign] = spec.split(",");
  const joint = /^\d$/.test(axis);
  return send("jog", { kind: joint ? "joint" : "linear", axis: joint ? parseInt(axis, 10) : axis,
                       step: jogStep(axis) * parseInt(sign, 10) });
}
document.querySelectorAll("#jog button[data-jog]").forEach((btn) => btn.addEventListener("click", () => jog(btn.dataset.jog)));
const KEYS = { ArrowLeft: "x,-1", ArrowRight: "x,1", ArrowDown: "y,-1", ArrowUp: "y,1", PageDown: "z,-1", PageUp: "z,1" };
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { e.preventDefault(); send("estop"); return; }
  if (e.code === "Space" && snap.state === "실행") { e.preventDefault(); send("stop"); return; }
  if (KEYS[e.key] && $("jog").contains(document.activeElement)) { e.preventDefault(); jog(KEYS[e.key]); }
});

// ---------- 2 손눈 보정 ----------
$("b-preview").addEventListener("click", () => send("board_preview", { six_mm: parseFloat($("h-six").value) })
  .then((j) => { if (j.ok) $("msg").textContent = j.message; }));
$("b-collect").addEventListener("click", () => send("handeye_start", { six_mm: parseFloat($("h-six").value) }));
$("b-he-save").addEventListener("click", () => send("handeye_save"));
PANELS.handeye = (s) => {
  const he = s.handeye || {};
  const moving = s.state === "실행";
  $("h-progress").textContent = he.total ? `진행 ${he.done} / ${he.total} 자세` : "-";
  const r = he.result;
  if (r) {
    const worst = (r.worst || []).map((p) => `${p.name} ${p.mm.toFixed(2)}mm`).join(", ");
    $("h-result").innerHTML = `장착: ${r.mount}   자세 ${r.samples}개
` +
      `흩어짐: ${r.spread_mm.toFixed(2)} mm / ${r.spread_deg.toFixed(2)}°  → ` +
      `<b style="color:${r.passed ? "var(--ok)" : "var(--stop)"}">${r.passed ? "합격" : "불합격"}</b>
` +
      `카메라 위치(손 좌표): (${fmt(r.position)}) mm
가장 벗어난 자세: ${worst}`;
  } else $("h-result").textContent = "";
  $("b-he-save").disabled = !r || moving;
  $("b-collect").disabled = !(s.connected && s.state === "준비");
  $("b-preview").disabled = !s.connected || moving;
  showImage("preview", "img-preview");
};
