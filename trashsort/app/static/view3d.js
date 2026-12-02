// trashsort 3D 화면(운영·현장 설정 공용). 좌표는 로봇 베이스 기준 mm, z 위.
// View3D(host).update(snap): 서버 snapshot의 meshes·workspace·frames·camera·bins·path·bad·target을 그린다.
"use strict";

function View3D(host) {
  THREE.Object3D.DefaultUp.set(0, 0, 1);
  let TABLE_Z = 0;
  let BIN = { size: 164, h: 100 };
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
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

  function box(parent, w, l, h, color, x, y, z, rotDeg, wire) {
    const g = new THREE.BoxGeometry(w, l, h);
    const m = wire ? new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color }))
                   : new THREE.Mesh(g, mat(color, { transparent: true, opacity: 0.55 }));
    m.position.set(x, y, z + h / 2);
    m.rotation.z = THREE.MathUtils.degToRad(rotDeg || 0);
    parent.add(m);
    return m;
  }

  const wsGroup = new THREE.Group();
  scene.add(wsGroup);
  let wsKey = "";
  function drawWorkspace(ws) {
    const key = JSON.stringify(ws || null);
    if (key === wsKey) return;
    wsKey = key;
    wsGroup.clear();
    binKey = "";                                   // 작업대 높이·통 크기가 바뀌면 통도 다시
    if (!ws || !ws.table) return;
    const T = ws.table;
    TABLE_Z = T.z;
    if (ws.bin_size) BIN = { size: ws.bin_size, h: ws.bin_h || BIN.h };
    const table = new THREE.Mesh(new THREE.PlaneGeometry(T.x1 - T.x0, T.y0 - T.y1), mat(0xb9c0c7));
    table.position.set((T.x0 + T.x1) / 2, (T.y0 + T.y1) / 2, T.z);
    wsGroup.add(table);
    const S = ws.source_bin;
    if (S) box(wsGroup, S.w, S.l, S.h, 0x6b7680, S.x, S.y, T.z, S.deg, true);
  }

  const BIN_COLOR = { can: 0xd9a400, paper_cup: 0x2e9a4a, plastic_bottle: 0x2f6fd6 };
  const binGroup = new THREE.Group();
  scene.add(binGroup);
  let binKey = "";
  function drawBins(bins) {
    const key = JSON.stringify(bins || {});
    if (key === binKey) return;
    binKey = key;
    binGroup.clear();
    for (const [cls, p] of Object.entries(bins || {})) {
      box(binGroup, BIN.size, BIN.size, BIN.h, BIN_COLOR[cls] || 0x888888, p[0], p[1], TABLE_Z, 0, true);
    }
  }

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
  // 보정판(현장 설정): 4×4 행 순서 자세, 크기 w × h mm
  const boardMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat(0xffffff, { side: THREE.DoubleSide }));
  boardMesh.matrixAutoUpdate = false;
  boardMesh.visible = false;
  scene.add(boardMesh);
  // 점·테두리(현장 설정: 사진 테두리, 클릭한 모서리)
  const markGroup = new THREE.Group();
  scene.add(markGroup);

  // ---------- 가상 그리퍼 운전(snap.vg): 그리퍼·가상 물건·판정 표시·점구름 ----------
  const GRIP = { finger: [6, 15, 45], body: [50, 85], len: 130 };   // grasp_plan.GripperSpec, 도구 길이
  const gripHolder = new THREE.Group();
  gripHolder.matrixAutoUpdate = false;
  gripHolder.visible = false;
  scene.add(gripHolder);
  const gripMat = mat(0x5c6670, { metalness: 0.3, roughness: 0.5 });
  const gripBody = new THREE.Mesh(new THREE.BoxGeometry(1, GRIP.body[0], GRIP.body[1]), gripMat);
  gripBody.position.z = GRIP.body[1] / 2;
  const fingers = [-1, 1].map(() => {
    const f = new THREE.Mesh(new THREE.BoxGeometry(GRIP.finger[0], GRIP.finger[1], GRIP.finger[2]), mat(0x343a40));
    f.position.z = GRIP.len - GRIP.finger[2] / 2;
    return f;
  });
  const gripInner = new THREE.Group();             // 손가락 끝 오프셋(tip)만큼 옮김
  gripInner.add(gripBody, ...fingers);
  gripHolder.add(gripInner);
  let gripWidth = 100, gripTarget = 100;
  function layoutGripper() {
    gripBody.scale.x = gripWidth + 2 * GRIP.finger[0];
    fingers.forEach((f, i) => { f.position.x = (i ? 1 : -1) * (gripWidth / 2 + GRIP.finger[0] / 2); });
  }
  layoutGripper();
  const objGroup = new THREE.Group();
  scene.add(objGroup);
  let objKey = "";
  const objMeshes = [];
  const markBall = new THREE.Mesh(new THREE.SphereGeometry(10, 16, 12), mat(0x2f9e44));
  markBall.visible = false;
  scene.add(markBall);
  let markN = 0, markUntil = 0;
  const cloud = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 5, vertexColors: true }));
  scene.add(cloud);
  let cloudN = 0, cloudWanted = true;

  function drawVirtual(vg) {
    gripHolder.visible = !!vg;
    objGroup.visible = !!vg;
    if (!vg) { markBall.visible = false; return; }
    gripHolder.matrix.set(...vg.flange_T);
    gripHolder.matrixWorldNeedsUpdate = true;
    gripInner.position.set(vg.tip[0], vg.tip[1], 0);
    gripTarget = vg.width;
    const key = JSON.stringify(vg.objects.map((o) => [o.cls, o.length, o.r, o.r2]));
    if (key !== objKey) {                          // 물건 모양이 바뀔 때만 다시 만든다(자세는 매번)
      objKey = key;
      objGroup.clear();
      objMeshes.length = 0;
      for (const o of vg.objects) {
        const geo = new THREE.CylinderGeometry(o.r2, o.r, o.length, 28);   // y축 → 긴 축 x로(넓은 쪽 x+)
        geo.rotateZ(-Math.PI / 2);
        const m = new THREE.Mesh(geo, mat(BIN_COLOR[o.cls] || 0x888888, { roughness: 0.45 }));
        m.matrixAutoUpdate = false;
        objGroup.add(m);
        objMeshes.push(m);
      }
    }
    vg.objects.forEach((o, i) => { objMeshes[i].matrix.set(...o.T); objMeshes[i].matrixWorldNeedsUpdate = true; });
    if (vg.mark && vg.mark.n !== markN) {
      markN = vg.mark.n;
      markUntil = performance.now() + 3000;
      markBall.material.color.setHex(vg.mark.ok ? 0x2f9e44 : 0xd32f2f);
      markBall.position.set(...vg.mark.p);
    }
    markBall.visible = performance.now() < markUntil;
  }

  async function loadCloud(n) {                    // 홈 사진마다 번호가 바뀜 → /cloud.bin 한 번 받기
    if (!n || n === cloudN) return;
    cloudN = n;
    try {
      const buf = await (await fetch("/cloud.bin")).arrayBuffer();
      const N = new DataView(buf).getUint32(0, true);
      const xyz = new Float32Array(buf, 4, N * 3);
      const rgb = new Uint8Array(buf, 4 + N * 12, N * 3);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(xyz, 3));
      g.setAttribute("color", new THREE.BufferAttribute(rgb, 3, true));
      cloud.geometry.dispose();
      cloud.geometry = g;
    } catch (e) { cloudN = 0; }
  }
  function showCloud(on) { cloudWanted = on; cloud.visible = on; }

  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();
  (function loop() {
    if (Math.abs(gripWidth - gripTarget) > 0.1) {    // 손가락 벌림은 0.3초쯤에 걸쳐 바뀜
      gripWidth += (gripTarget - gripWidth) * 0.2;
      layoutGripper();
    }
    renderer.render(scene, camera);
    requestAnimationFrame(loop);
  })();

  function drawRobot(frames) {
    if (!frames || frames.length !== 7) return;
    frames.forEach((f, i) => { links[i].matrix.set(...f); links[i].matrixWorldNeedsUpdate = true; });
  }
  function drawCamera(T) {
    cameraHolder.visible = !!T;
    if (T) { cameraHolder.matrix.set(...T); cameraHolder.matrixWorldNeedsUpdate = true; }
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
  function drawBoard(b) {                          // {T: 16개, w, h} | null
    boardMesh.visible = !!b;
    if (!b) return;
    const M = new THREE.Matrix4().set(...b.T);
    const C = new THREE.Matrix4().makeTranslation(b.w / 2, b.h / 2, 0).multiply(new THREE.Matrix4().makeScale(b.w, b.h, 1));
    boardMesh.matrix.copy(M.multiply(C));
    boardMesh.matrixWorldNeedsUpdate = true;
  }
  let markKey = "";
  function drawMarks(marks) {                      // {lines: [[p,p,...]], points: [p]}
    const key = JSON.stringify(marks || null);
    if (key === markKey) return;
    markKey = key;
    markGroup.clear();
    if (!marks) return;
    for (const pts of marks.lines || []) {
      const g = new THREE.BufferGeometry().setFromPoints(pts.concat([pts[0]]).map((p) => new THREE.Vector3(...p)));
      markGroup.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xe8590c })));
    }
    for (const p of marks.points || []) {
      const s = new THREE.Mesh(new THREE.SphereGeometry(6, 12, 10), mat(0xe8590c));
      s.position.set(...p);
      markGroup.add(s);
    }
  }
  function update(s) {
    loadMeshes(s.meshes);
    drawWorkspace(s.workspace);
    drawRobot(s.frames);
    drawCamera(s.camera);
    drawBins(s.bins);
    drawPath(s.path || [], s.bad || []);
    if (s.target) { targetMark.visible = true; targetMark.position.set(...s.target.center); } else targetMark.visible = false;
    drawBoard(s.board || null);
    drawMarks(s.marks || null);
    drawVirtual(s.vg || null);
    cloud.visible = !!s.vg && cloudWanted;
    if (s.vg) loadCloud(s.cloud);
  }
  return { update, drawWorkspace, drawBins, drawBoard, drawMarks, showCloud };
}
