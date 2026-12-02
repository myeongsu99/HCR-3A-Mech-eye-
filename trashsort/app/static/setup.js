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
  const g = site.gripper || {};
  $("c-gripper").value = g.driver === "robot_io" ? "robot_io" : "fake";
  for (const [id, key] of [["c-open-do", "open_do"], ["c-close-do", "close_do"], ["c-open-di", "open_di"], ["c-close-di", "close_di"]]) {
    if (g[key] != null) $(id).value = g[key];
  }
  $("c-virtual").checked = g.virtual === true;
  showGripperIo();
  // 4·5단계 입력칸도 저장된 값으로(기본값 그대로 [저장]을 누르면 저장값을 덮어씀)
  const ws = site.workspace || {}, sb = ws.source_bin || {}, t = ws.table || {};
  if (sb.h != null) $("ws-h").value = sb.h;
  for (const k of ["x0", "x1", "y0", "y1"]) if (t[k] != null) $("ws-" + k).value = t[k];
  if (ws.bin_size != null) $("b-size").value = ws.bin_size;
  if (ws.bin_h != null) $("b-h").value = ws.bin_h;
}

function showGripperIo() {
  $("c-gripper-io").style.display = $("c-gripper").value === "robot_io" ? "" : "none";
}
$("c-gripper").addEventListener("change", showGripperIo);

function gripperArgs() {
  const virtual = $("c-virtual").checked;
  if ($("c-gripper").value !== "robot_io") return { driver: "fake", virtual };
  const n = (id) => parseInt($(id).value, 10);
  return { driver: "robot_io", open_do: n("c-open-do"), close_do: n("c-close-do"),
           open_di: n("c-open-di"), close_di: n("c-close-di"), virtual };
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
  if (s.gripper && s.gripper.driver === "robot_io" && s.connected) b.push("그리퍼 " + s.gripper.state);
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
  const g = s.gripper || {};
  $("b-g-open").disabled = $("b-g-close").disabled = !ready;
  const bits = (a) => (a && a.length ? a.join("") : "-");
  $("g-state").textContent = g.driver === "robot_io"
    ? `그리퍼: ${g.state} · DO0–7 ${bits(g.do)} · DI0–7 ${bits(g.di)}`
    : `그리퍼: ${g.state || "-"}`;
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
  gripper: gripperArgs(),
}));
$("b-g-open").addEventListener("click", async () => {
  const j = await send("gripper_open");
  if (j.ok) $("msg").textContent = j.message;
});
$("b-g-close").addEventListener("click", async () => {
  const j = await send("gripper_close");
  if (j.ok) $("msg").textContent = j.message;
});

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

// ---------- 3 홈 ----------
$("b-set-home").addEventListener("click", () => send("set_home"));
PANELS.home = (s) => {
  const h = s.site && s.site.home;
  $("home-now").textContent = h ? `저장된 홈: (${fmt(h.position)}) / (${fmt(h.orientation)})` +
    (s.home_mm != null ? `\n지금 자리에서 ${s.home_mm.toFixed(1)} mm` : "") : "저장된 홈 없음";
  $("b-set-home").disabled = !(s.connected && s.state === "준비");
  showImage("camera", "img-home-cam");
};

// ---------- 4 담는 통 ----------
const BIN_NAMES = { can: "캔", paper_cup: "종이컵", plastic_bottle: "페트병" };
document.querySelectorAll("button[data-bin]").forEach((btn) => btn.addEventListener("click", () =>
  send("teach_bin", { cls: btn.dataset.bin }).then((j) => { if (j.ok) $("msg").textContent = j.message; })));
$("b-bin-dims").addEventListener("click", () => send("bin_dims", { bin_size: parseFloat($("b-size").value), bin_h: parseFloat($("b-h").value) }));
PANELS.bins = (s) => {
  const bins = (s.site && s.site.bins) || {};
  $("bins-now").textContent = Object.keys(BIN_NAMES).map((k) =>
    `${BIN_NAMES[k]}: ${bins[k] ? `(${fmt(bins[k].point)}) rz ${bins[k].rz}` : "기록 안 됨"}`).join("\n");
  document.querySelectorAll("button[data-bin]").forEach((btn) => { btn.disabled = !(s.connected && s.state === "준비"); });
};

// ---------- 5 작업대·집는 통 ----------
let corners = [];
function drawCorners() {
  const img = $("img-workspace"), cv = $("ws-canvas");
  if (!img.naturalWidth) return;
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  cv.style.height = img.clientHeight + "px";
  const g = cv.getContext("2d");
  g.clearRect(0, 0, cv.width, cv.height);
  g.strokeStyle = g.fillStyle = "#ff7a00"; g.lineWidth = 4; g.font = "bold 36px sans-serif";
  corners.forEach(([u, v], i) => { g.beginPath(); g.arc(u, v, 10, 0, 7); g.fill(); g.fillText(String(i + 1), u + 14, v - 14); });
  if (corners.length > 1) {
    g.beginPath(); g.moveTo(...corners[0]);
    corners.slice(1).forEach((p) => g.lineTo(...p));
    if (corners.length === 4) g.closePath();
    g.stroke();
  }
  $("ws-n").textContent = `모서리 ${corners.length} / 4`;
}
$("img-workspace").addEventListener("load", () => { corners = []; drawCorners(); });
$("img-workspace").addEventListener("click", (e) => {      // 사진은 object-fit: contain — 실제 그림 영역으로 환산
  const img = e.target, r = img.getBoundingClientRect();
  const s = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
  const ox = (r.width - img.naturalWidth * s) / 2, oy = (r.height - img.naturalHeight * s) / 2;
  const u = (e.clientX - r.left - ox) / s, v = (e.clientY - r.top - oy) / s;
  if (u < 0 || v < 0 || u > img.naturalWidth || v > img.naturalHeight || corners.length >= 4) return;
  corners.push([Math.round(u), Math.round(v)]);
  drawCorners();
});
$("b-ws-clear").addEventListener("click", () => { corners = []; drawCorners(); });
$("b-ws-photo").addEventListener("click", () => send("workspace_photo").then((j) => { if (j.ok) $("msg").textContent = j.message; }));
$("b-ws-save").addEventListener("click", () => send("workspace_save", {
  corners, source_h: parseFloat($("ws-h").value),
  table: { x0: parseFloat($("ws-x0").value), x1: parseFloat($("ws-x1").value), y0: parseFloat($("ws-y0").value), y1: parseFloat($("ws-y1").value) },
}).then((j) => { if (j.ok) $("msg").textContent = j.message; }));
PANELS.workspace = (s) => {
  $("ws-z").textContent = s.table_z != null ? `작업대 높이 ${s.table_z.toFixed(1)} mm` : "작업대 높이 -";
  $("b-ws-photo").disabled = !(s.connected && s.state === "준비");
  $("b-ws-save").disabled = corners.length !== 4 || s.table_z == null;
  showImage("workspace", "img-workspace");
};

// ---------- 6 확인 ----------
$("b-va-photo").addEventListener("click", () => send("verify_a_photo"));
$("b-va-ok").addEventListener("click", () => send("verify_a", { ok: true }));
$("b-va-ng").addEventListener("click", () => send("verify_a", { ok: false }));
$("b-vb-start").addEventListener("click", () => send("verify_b_start", { six_mm: parseFloat($("vb-six").value) }));
$("b-vb-save").addEventListener("click", () => send("verify_b", { error_mm: parseFloat($("vb-mm").value) })
  .then((j) => { if (j.ok) $("msg").textContent = j.message; }));
$("b-vc-start").addEventListener("click", () => send("verify_c_start"));
PANELS.verify = (s) => {
  const v = s.verify || {}, ready = s.connected && s.state === "준비";
  ["b-va-photo", "b-vb-start", "b-vc-start"].forEach((id) => { $(id).disabled = !ready; });
  showImage("verify_a", "img-verify-a");
  const sum = v.summary ? Object.entries(v.summary).map(([k, n]) => `${BIN_NAMES[k] || k} ${n}`).join(" · ") : "";
  $("va-summary").textContent = (sum ? `찾은 것: ${sum}\n` : "") + `판정: ${v.a || "-"}`;
  const c = v.c || {};
  $("vc-result").textContent = Object.keys(BIN_NAMES).map((k) => `${BIN_NAMES[k]}: ${c[k] || "-"}`).join("\n");
  const r = s.report;
  $("report").innerHTML = r ? `<b>설정 보고서 (${r.date})</b>: <b style="color:${r.passed ? "var(--ok)" : "var(--stop)"}">` +
    `${r.passed ? "합격" : "불합격"}</b>` + (r.reasons && r.reasons.length ? "\n" + r.reasons.join("\n") : "") +
    `\n손눈 ${r.hand_eye ? r.hand_eye.spread_mm.toFixed(2) + "mm" : "-"} · 확인 b ${r.verify.b_mm != null ? r.verify.b_mm + "mm" : "-"}` : "설정 보고서 없음";
};
