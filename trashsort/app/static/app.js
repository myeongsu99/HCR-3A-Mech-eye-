// trashsort 운영 화면: /events(SSE) 상태로 3D 로봇·상태를 그리고 버튼은 POST /cmd.
// 좌표는 로봇 베이스 기준 mm, z 위. 작업대·집는 통·메시 이름은 서버(site.json)에서 받는다.
"use strict";

const NAMES = { can: "캔", paper_cup: "종이컵", plastic_bottle: "페트병" };
let TABLE_Z = 0;
let BIN = { size: 164, h: 100 };
const ENABLE = {                      // 상태별 누를 수 있는 버튼(runner.py와 같음)
  "준비": ["start", "home", "estop"], "실행": ["pause", "estop"], "대기": ["pause", "estop"],
  "일시정지": ["resume", "home", "estop"], "긴급정지": ["reset", "estop"], "연결 안 됨": [],
};

// ---------- 3D ----------
THREE.Object3D.DefaultUp.set(0, 0, 1);
const host = document.getElementById("scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xdde2e7);
const camera = new THREE.PerspectiveCamera(38, 1.6, 10, 10000);
camera.position.set(-650, -1050, 950);
const orbit = new THREE.OrbitControls(camera, renderer.domElement);
orbit.target.set(250, -150, 150);
orbit.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a939c, 0.85));
const sun = new THREE.DirectionalLight(0xffffff, 0.7);
sun.position.set(-300, -600, 1400);
scene.add(sun);
const mat = (color, extra) => new THREE.MeshStandardMaterial(Object.assign({ color, roughness: 0.7, metalness: 0.05 }, extra || {}));

function box(w, l, h, color, x, y, z, rotDeg, wire) {
  const g = new THREE.BoxGeometry(w, l, h);
  const m = wire ? new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color }))
                 : new THREE.Mesh(g, mat(color, { transparent: true, opacity: 0.55 }));
  m.position.set(x, y, z + h / 2);
  m.rotation.z = THREE.MathUtils.degToRad(rotDeg || 0);
  scene.add(m);
  return m;
}
let workspaceDrawn = false;
function drawWorkspace(ws) {
  if (workspaceDrawn || !ws || !ws.table) return;
  workspaceDrawn = true;
  const T = ws.table;
  TABLE_Z = T.z;
  if (ws.bin_size) BIN = { size: ws.bin_size, h: ws.bin_h || BIN.h };
  const table = new THREE.Mesh(new THREE.PlaneGeometry(T.x1 - T.x0, T.y0 - T.y1), mat(0xb9c0c7));
  table.position.set((T.x0 + T.x1) / 2, (T.y0 + T.y1) / 2, T.z);
  scene.add(table);
  const S = ws.source_bin;
  if (S) box(S.w, S.l, S.h, 0x6b7680, S.x, S.y, T.z, S.deg, true);
}
const binMeshes = {};
const BIN_COLOR = { can: 0xd9a400, paper_cup: 0x2e9a4a, plastic_bottle: 0x2f6fd6 };

const links = [];
const robotMat = mat(0xe9ecef, { metalness: 0.15 });
const loader = new THREE.STLLoader();
for (let i = 0; i < 7; i++) {
  const holder = new THREE.Group();
  holder.matrixAutoUpdate = false;
  scene.add(holder);
  links.push(holder);
}
// 카메라(tools/camera_to_mesh.py, 카메라 좌표계 기준). 위치는 서버가 손눈 보정으로 계산해 준다
const cameraHolder = new THREE.Group();
cameraHolder.matrixAutoUpdate = false;
cameraHolder.visible = false;
scene.add(cameraHolder);
let meshesLoaded = false;
function loadMeshes(m) {                       // 로봇·카메라 모델 이름별 폴더: /static/models/<이름>/
  if (meshesLoaded || !m) return;
  meshesLoaded = true;
  links.forEach((holder, i) => loader.load(`/static/models/${m.robot}/link${i}.stl`, (geo) => {
    geo.computeVertexNormals();
    holder.add(new THREE.Mesh(geo, i % 2 ? robotMat : mat(0xc9ced4, { metalness: 0.15 })));
  }));
  if (m.camera) loader.load(`/static/models/${m.camera}/camera.stl`, (geo) => {
    geo.computeVertexNormals();
    cameraHolder.add(new THREE.Mesh(geo, mat(0x3d434a, { metalness: 0.3, roughness: 0.5 })));
  });
}
const pathLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x1f6feb }));
scene.add(pathLine);
const badGroup = new THREE.Group();
scene.add(badGroup);
const targetMark = new THREE.Mesh(new THREE.SphereGeometry(12, 16, 12), mat(0xff8800));
targetMark.visible = false;
scene.add(targetMark);

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();
(function loop() { renderer.render(scene, camera); requestAnimationFrame(loop); })();

function drawRobot(frames) {
  if (!frames || frames.length !== 7) return;
  frames.forEach((f, i) => { links[i].matrix.set(...f); links[i].matrixWorldNeedsUpdate = true; });
}
function drawCamera(T) {
  cameraHolder.visible = !!T;
  if (T) { cameraHolder.matrix.set(...T); cameraHolder.matrixWorldNeedsUpdate = true; }
}
function drawBins(bins) {
  for (const [cls, p] of Object.entries(bins || {})) {
    if (binMeshes[cls]) continue;
    binMeshes[cls] = box(BIN.size, BIN.size, BIN.h, BIN_COLOR[cls] || 0x888888, p[0], p[1], TABLE_Z, 0, true);
  }
}
let lastPathKey = "";
function drawPath(path, bad) {
  const key = JSON.stringify([path.length, path[0], bad.length]);
  if (key === lastPathKey) return;
  lastPathKey = key;
  pathLine.geometry.dispose();
  pathLine.geometry = new THREE.BufferGeometry().setFromPoints(path.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
  badGroup.clear();
  for (const p of bad) {
    const s = new THREE.Mesh(new THREE.SphereGeometry(14, 12, 10), mat(0xd32f2f));
    s.position.set(p[0], p[1], p[2]);
    badGroup.add(s);
  }
}

// ---------- 상태 ----------
const $ = (id) => document.getElementById(id);
const fmt = (a, d = 1) => (a ? a.map((v) => v.toFixed(d)).join(", ") : "-");
let state = "연결 안 됨", imgSeen = {};
function render(s) {
  state = s.state;
  const real = s.source === "실물";
  $("source").textContent = real ? "실물 로봇" : "가상 (로봇 연결 안 됨)";
  $("source").className = "source " + (real ? "real" : "virtual");
  document.body.className = real ? "real" : "virtual";
  document.title = (real ? "[실물] " : "[가상] ") + "trashsort";
  $("state").textContent = s.state;
  $("state").className = "s-" + s.state.split(" ")[0];
  $("reason").textContent = s.reason || "";
  const b = [s.connected ? "로봇 연결됨" : "로봇 연결 안 됨", s.servo ? "서보 켜짐" : "서보 꺼짐",
             s.speed != null ? `속도 ${Math.round(s.speed * 100)}%` : "속도 -", s.mode];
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
  loadMeshes(s.meshes);
  drawWorkspace(s.workspace);
  drawRobot(s.frames);
  drawCamera(s.camera);
  drawBins(s.bins);
  drawPath(s.path || [], s.bad || []);
  if (s.target) { targetMark.visible = true; targetMark.position.set(...s.target.center); } else targetMark.visible = false;
}

const es = new EventSource("/events");
es.onmessage = (e) => { $("conn").innerHTML = "<span>서버 연결됨</span>"; render(JSON.parse(e.data)); };
es.onerror = () => {
  $("conn").innerHTML = '<span style="background:#fde2e2">서버 연결 끊김 — 서버 창을 확인하세요</span>';
  document.querySelectorAll("button[data-cmd]").forEach((btn) => { btn.disabled = btn.dataset.cmd !== "estop"; });
};

async function send(cmd) {
  try {
    const r = await fetch("/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cmd }) });
    const j = await r.json();
    $("msg").textContent = j.ok ? "" : j.message;
  } catch (err) {
    $("msg").textContent = "명령을 보내지 못함: " + err;
  }
}
document.querySelectorAll("button[data-cmd]").forEach((btn) => btn.addEventListener("click", () => send(btn.dataset.cmd)));
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { e.preventDefault(); send("estop"); }
  else if (e.code === "Space" && (state === "실행" || state === "대기")) { e.preventDefault(); send("pause"); }
});
