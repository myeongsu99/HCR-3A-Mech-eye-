/* HCR-3A 가상 분류 작업대: 계산 부분(화면 없음). 웹페이지(index.html)와 node 시험(test_core.js)이 같이 쓴다.
 * 로봇 자세·경로·확인 자세는 파이썬 pick_place.py를 그대로 옮김(vectors.json으로 맞춤 확인).
 * 잡을 자리는 grasp_plan.py의 규칙(후보·걸림·밀어 넣기·점수)을 정답 물건 모양에 적용한 간단판(사진·뎁스 대신).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.SimCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const D = Math.PI / 180;

  // ---- 설정값(파이썬과 같음) ----
  const HOME = { pos: [231.9, -122.1, 395.1], ori: [180.0, 0.0, -110.65] };
  const HOME_Q6 = 27.43;
  const J1_LATERAL = 148.7;
  const SIGN = 1;
  const X = [  // spike/calib/hand_eye_result.json  카메라 = 플랜지 · Rz(−q6) · X
    [0.9950424055796768, 0.007282831232457452, -0.09918453240021702, 24.07810737784243],
    [-0.006511435653245367, 0.9999460032359148, 0.008098877592259293, -93.03738855637688],
    [0.0992381595150968, -0.007412892941375496, 0.995036098196591, -102.69613524946635],
    [0, 0, 0, 1]];
  const K = { fx: 1809.73, fy: 1810.08, cx: 637.53, cy: 535.47, W: 1280, H: 1024 };
  const REACH = { min: 200.0, max: 440.0, zFloor: 80.0, travel: 400.0 };
  const STEP_MM = 80.0, STEP_DEG = 20.0, AROUND_MARGIN = 40.0;
  const TABLE_Z = -12.0;
  const PICK = {           // PickConfig
    tool_len: 130.0, approach: 80.0, transit_clear: 70.0, bin_top: 90.0, open_extra: 10.0, air: 0.0,
    tip_offset: [0, 0], check_drop: true, check_height: 560.0, bin_floor: -10.0, bin_half: 80.0,
  };
  const SPEC = { max_open: 100.0, finger_thick: 6.0, finger_width: 15.0, finger_len: 45.0, margin: 5.0, body_width: 50.0, body_len: 85.0 };
  const SHAPES = {         // grasp_plan.SHAPES + 화면용 치수
    can: { radius: 32.5, frac: 0.5, len: 120, rBot: 32.5, rTop: 32.5 },
    paper_cup: { radius: 29.5, frac: 0.35, len: 76, rBot: 25, rTop: 36.5 },
    plastic_bottle: { radius: 32.5, frac: 0.4, len: 210, rBot: 32.5, rTop: 32.5 },   // 500mL 가정
  };
  const CLASSES = ["can", "paper_cup", "plastic_bottle"];
  const FORCE = { can: "strong", plastic_bottle: "strong", paper_cup: "gentle" };
  const BINS = {           // DEFAULT_BINS: 놓는 점(통 가운데), rz
    can: { point: [170.0, -360.0, 135.0], rz: -110.65 },
    paper_cup: { point: [320.0, 230.0, 135.0], rz: -110.65 },
    plastic_bottle: { point: [140.0, 230.0, 135.0], rz: -110.65 },
  };
  const SOURCE = { cx: 326.0, cy: -83.0, ang: 5.6, w: 200.0, l: 240.0, depth: 60.0, wall: 2.4, floor: 2.4 };
  const SOURCE_FLOOR = TABLE_Z + SOURCE.floor;
  const ANGLES = [0, -15, 15, -30, 30], OFFSETS = [0, -10, 10, -20, 20];
  const TIP_BELOW = 5.0, OBST_TOL = 2.0, PUSH_ROOM_Z = 5.0, EDGE = 5;
  // 기울여 잡기(grasp_plan.TILTS 등): 벽 옆 물건을 물건 긴 축 둘레로 기울여 잡는다
  const TILTS = [20, -20, 30, -30, 35, -35, 40, -40], TILT_TIP_AHEAD = 0.0, FLOOR_GAP = 3.0, TILT_SCORE = 80.0;
  const OPT = { tilt: true };   // 웹페이지에서 끄고 켬(비교용)

  // ---- 행렬 ----
  const eye = () => [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  const clone = (T) => T.map((r) => r.slice());
  function mul(A, B) {
    const n = A.length, m = B[0].length, k = B.length, C = [];
    for (let i = 0; i < n; i++) {
      C.push([]);
      for (let j = 0; j < m; j++) { let s = 0; for (let t = 0; t < k; t++) s += A[i][t] * B[t][j]; C[i].push(s); }
    }
    return C;
  }
  const rx = (a) => [[1, 0, 0], [0, Math.cos(a), -Math.sin(a)], [0, Math.sin(a), Math.cos(a)]];
  const ry = (a) => [[Math.cos(a), 0, Math.sin(a)], [0, 1, 0], [-Math.sin(a), 0, Math.cos(a)]];
  const rz = (a) => [[Math.cos(a), -Math.sin(a), 0], [Math.sin(a), Math.cos(a), 0], [0, 0, 1]];
  const eulerToR = (x, y, z) => mul(mul(rz(z * D), ry(y * D)), rx(x * D));
  function RtoEuler(R) {
    const y = Math.asin(Math.max(-1, Math.min(1, -R[2][0])));
    return [Math.atan2(R[2][1], R[2][2]) / D, y / D, Math.atan2(R[1][0], R[0][0]) / D];
  }
  function poseToT(pos, ori) {
    const R = eulerToR(...ori), T = eye();
    for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) T[i][j] = R[i][j]; T[i][3] = pos[i]; }
    return T;
  }
  const rotT = (T) => [T[0].slice(0, 3), T[1].slice(0, 3), T[2].slice(0, 3)];
  const posT = (T) => [T[0][3], T[1][3], T[2][3]];
  const yawOf = (T) => Math.atan2(T[1][0], T[0][0]) / D;
  const wrap = (a) => ((((a + 180) % 360) + 360) % 360) - 180;
  const hyp = Math.hypot;
  function rotzT(deg) { const T = eye(), R = rz(deg * D); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) T[i][j] = R[i][j]; return T; }
  const wristT = (Tf, q6, sign) => mul(Tf, rotzT(-sign * q6));

  // 축-각 ↔ 회전(로드리게스)
  function rodrigues(R) {
    const c = Math.max(-1, Math.min(1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2)), th = Math.acos(c);
    if (th < 1e-12) return [0, 0, 0];
    if (Math.PI - th < 1e-6) {           // 180°
      const xx = Math.sqrt(Math.max(0, (R[0][0] + 1) / 2)), yy = Math.sqrt(Math.max(0, (R[1][1] + 1) / 2)), zz = Math.sqrt(Math.max(0, (R[2][2] + 1) / 2));
      let v = [xx, Math.sign(R[0][1] || 1) * yy, Math.sign(R[0][2] || 1) * zz];
      if (xx < 1e-6) v = [0, yy, Math.sign(R[1][2] || 1) * zz];
      return v.map((q) => q * th);
    }
    const s = 2 * Math.sin(th);
    return [(R[2][1] - R[1][2]) / s * th, (R[0][2] - R[2][0]) / s * th, (R[1][0] - R[0][1]) / s * th];
  }
  function fromRvec(v) {
    const th = hyp(...v);
    if (th < 1e-15) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const [x, y, z] = v.map((q) => q / th), c = Math.cos(th), s = Math.sin(th), C = 1 - c;
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
      [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
      [z * x * C - y * s, z * y * C + x * s, c + z * z * C]];
  }
  const transpose3 = (R) => [[R[0][0], R[1][0], R[2][0]], [R[0][1], R[1][1], R[2][1]], [R[0][2], R[1][2], R[2][2]]];
  function stepOk(a, b) {
    const pa = posT(a), pb = posT(b);
    const dx = pb[0] - pa[0], dy = pb[1] - pa[1], dz = pb[2] - pa[2];   // numpy norm과 같은 계산(경계 80mm에서 같은 답)
    if (Math.sqrt(dx * dx + dy * dy + dz * dz) > STEP_MM) return false;
    const ea = RtoEuler(rotT(a)), eb = RtoEuler(rotT(b));
    return Math.max(...ea.map((v, i) => Math.abs(wrap(v - eb[i])))) <= STEP_DEG;
  }
  /** hm.interpolate(a, b, depth=0): a 빼고 b 넣은 중간 자세들. */
  function interpolate(a, b) {
    const Ra = rotT(a), Rb = rotT(b), pa = posT(a), pb = posT(b);
    const v = rodrigues(mul(transpose3(Ra), Rb)), t = [0, 1, 2].map((i) => pb[i] - pa[i]);
    if (hyp(...v) < 1e-12 && hyp(...t) < 1e-9) return [];
    for (let n = 1; n <= 1000; n++) {
      const steps = [];
      for (let i = 1; i <= n; i++) {
        if (i === n) { steps.push(clone(b)); break; }
        const s = i / n, R = mul(Ra, fromRvec(v.map((q) => q * s))), T = eye();
        for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) T[r][c] = R[r][c]; T[r][3] = pa[r] + t[r] * s; }
        steps.push(T);
      }
      let ok = true, prev = a;
      for (const S of steps) { if (!stepOk(prev, S)) { ok = false; break; } prev = S; }
      if (ok) return steps;
    }
    throw new Error("나눠도 제한을 맞출 수 없습니다");
  }

  /** 화면 움직임용: a→b 사이 s(0–1) 자세(회전은 축-각으로 고르게). */
  function lerpPose(a, b, s) {
    const Ra = rotT(a), v = rodrigues(mul(transpose3(Ra), rotT(b))), R = mul(Ra, fromRvec(v.map((q) => q * s)));
    const pa = posT(a), pb = posT(b), T = eye();
    for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) T[r][c] = R[r][c]; T[r][3] = pa[r] + (pb[r] - pa[r]) * s; }
    return T;
  }
  /** a→b 회전 각도(도). */
  const rotAngle = (a, b) => hyp(...rodrigues(mul(transpose3(rotT(a)), rotT(b)))) / D;
  /** 손가락 끝 가운데(도구 축으로 tool_len). */
  const tipOf = (T) => [0, 1, 2].map((r) => T[r][3] + T[r][2] * PICK.tool_len);

  // ---- 6축·카메라 ----
  function estimateJ1(T) {
    const x = T[0][3], y = T[1][3];
    return (Math.atan2(y, x) + Math.asin(Math.min(1, J1_LATERAL / hyp(x, y)))) / D;
  }
  function estimateQ6(T, homeT, q6Home, sign) {
    return q6Home + sign * (wrap(estimateJ1(T) - estimateJ1(homeT)) - wrap(yawOf(T) - yawOf(homeT)));
  }
  const homeT = () => poseToT(HOME.pos, HOME.ori);
  function cameraT(Tf, q6) {
    const q = q6 === undefined ? estimateQ6(Tf, homeT(), HOME_Q6, SIGN) : q6;
    return mul(wristT(Tf, q, SIGN), X);
  }
  /** 베이스 점 → 화소 (u, v, 카메라 z). */
  function project(p, C) {
    const d = [p[0] - C[0][3], p[1] - C[1][3], p[2] - C[2][3]];
    const pc = [0, 1, 2].map((j) => C[0][j] * d[0] + C[1][j] * d[1] + C[2][j] * d[2]);
    return [K.fx * pc[0] / pc[2] + K.cx, K.fy * pc[1] / pc[2] + K.cy, pc[2]];
  }
  /** 화소 광선이 높이 z 평면과 만나는 점. */
  function pixelToPlane(u, v, C, z) {
    const r = [(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1];
    const w = [0, 1, 2].map((i) => C[i][0] * r[0] + C[i][1] * r[1] + C[i][2] * r[2]);
    const s = (z - C[2][3]) / w[2];
    return [C[0][3] + s * w[0], C[1][3] + s * w[1], z];
  }
  function checkPose(b, hT, c, q6Home) {
    const target = [b.point[0], b.point[1]], camZ = c.bin_floor + c.check_height;
    const T = clone(hT);
    T[0][3] = target[0]; T[1][3] = target[1]; T[2][3] = camZ - 100.0;
    for (let k = 0; k < 30; k++) {
      const C = mul(wristT(T, estimateQ6(T, hT, q6Home, SIGN), SIGN), X);
      const t = (c.bin_floor - C[2][3]) / C[2][2];
      T[0][3] += target[0] - (C[0][3] + t * C[0][2]);
      T[1][3] += target[1] - (C[1][3] + t * C[1][2]);
      T[2][3] += camZ - C[2][3];
    }
    const r = hyp(T[0][3], T[1][3]);
    const rOk = Math.min(Math.max(r, REACH.min + AROUND_MARGIN), REACH.max - 10.0);
    T[0][3] *= rOk / r; T[1][3] *= rOk / r;
    return T;
  }

  // ---- 경로 ----
  function checkPoint(p, home) {
    const out = [], r = hyp(p[0], p[1]);
    if (r < REACH.min) out.push(`베이스에서 ${r.toFixed(0)}mm < ${REACH.min.toFixed(0)}mm (특이점)`);
    if (r > REACH.max) out.push(`베이스에서 ${r.toFixed(0)}mm > ${REACH.max.toFixed(0)}mm (특이점)`);
    if (p[2] < REACH.zFloor) out.push(`플랜지 높이 ${p[2].toFixed(0)}mm < 하한 ${REACH.zFloor.toFixed(0)}mm`);
    const tr = hyp(p[0] - home[0], p[1] - home[1], p[2] - home[2]);
    if (tr > REACH.travel) out.push(`홈에서 ${tr.toFixed(0)}mm > ${REACH.travel.toFixed(0)}mm`);
    return out;
  }
  function checkPath(poses, home) {
    for (const T of poses) { const p = checkPoint(posT(T), home); if (p.length) return p; }
    return [];
  }
  function yawToRz(yaw, homeRz) {
    let r = yaw;
    while (r - homeRz > 90) r -= 180;
    while (r - homeRz < -90) r += 180;
    return r;
  }
  function pointingT(target, hover, rzDeg, off) {
    const ori = [180, 0, rzDeg], R = eulerToR(...ori);
    const sh = [0, 1, 2].map((i) => R[i][0] * off[0] + R[i][1] * off[1]);
    return poseToT([target[0] - sh[0], target[1] - sh[1], target[2] + hover], ori);
  }
  const go = (a, t, label) => { const p = interpolate(a, t); return { kind: "move", poses: p.length ? p : [t], label }; };
  function around(a, t, label) {
    const direct = go(a, t, label);
    if (Math.min(...direct.poses.map((T) => hyp(T[0][3], T[1][3]))) >= REACH.min + AROUND_MARGIN) return direct;
    const [xa, ya, za] = posT(a), [xt, yt, zt] = posT(t);
    const ta = Math.atan2(ya, xa), tt = Math.atan2(yt, xt);
    let dt = tt - ta; dt = ((((dt + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
    const n = Math.max(2, Math.ceil(Math.abs(dt) / (15 * D)));
    const ra = hyp(xa, ya), rt = hyp(xt, yt);
    let poses = [], prev = a;
    for (let k = 1; k <= n; k++) {
      const s = k / n, w = clone(t);
      if (k < n) {
        const r = Math.max(ra + (rt - ra) * s, REACH.min + AROUND_MARGIN);
        w[0][3] = r * Math.cos(ta + dt * s); w[1][3] = r * Math.sin(ta + dt * s); w[2][3] = za + (zt - za) * s;
      }
      poses = poses.concat(go(prev, w, label).poses);
      prev = w;
    }
    return { kind: "move", poses, label };
  }
  /** grasp_plan.tool_axes → [c3, a3, along]. */
  function toolAxes(yaw, tilt) {
    const y = yaw * D, t = tilt * D, ch = [Math.cos(y), Math.sin(y), 0];
    return [[Math.cos(t) * ch[0], Math.cos(t) * ch[1], Math.sin(t)], [Math.sin(t) * ch[0], Math.sin(t) * ch[1], -Math.cos(t)], [-Math.sin(y), Math.cos(y), 0]];
  }
  const add3 = (p, v, k) => [p[0] + v[0] * k, p[1] + v[1] * k, p[2] + v[2] * k];
  /** grasp_plan.gripper_boxes: [손가락, 손가락, 몸통] 각 {c, axes:[c3, along, a3], half}. */
  function gripperBoxes(g) {
    const tilt = g.tilt || 0, [c3, a3, along] = toolAxes(g.yaw, tilt), axes = [c3, along, a3];
    const base = add3(g.center, a3, tilt === 0 ? TIP_BELOW : TILT_TIP_AHEAD), out = [];
    for (const sd of [1, -1]) {
      const tip = add3(base, c3, sd * (g.open_w / 2 + SPEC.finger_thick / 2));
      out.push({ c: add3(tip, a3, -SPEC.finger_len / 2), axes, half: [SPEC.finger_thick / 2, SPEC.finger_width / 2, SPEC.finger_len / 2] });
    }
    const palm = add3(base, a3, -SPEC.finger_len);
    out.push({ c: add3(palm, a3, -SPEC.body_len / 2), axes, half: [g.open_w / 2 + SPEC.finger_thick, SPEC.body_width / 2, SPEC.body_len / 2] });
    return out;
  }
  /** 상자 위 점들: 각 축을 n등분한 격자(꼭짓점 포함). n 기본 = 꼭짓점 8개. */
  function boxPoints(b, n) {
    const [ni, nj, nk] = n || [1, 1, 1], out = [];
    for (let i = 0; i <= ni; i++) for (let j = 0; j <= nj; j++) for (let k = 0; k <= nk; k++) {
      const f = [(2 * i / ni - 1) * b.half[0], (2 * j / nj - 1) * b.half[1], (2 * k / nk - 1) * b.half[2]];
      out.push([0, 1, 2].map((r) => b.c[r] + b.axes[0][r] * f[0] + b.axes[1][r] * f[1] + b.axes[2][r] * f[2]));
    }
    return out;
  }
  /** pick_place.tool_T: 손가락 끝 가운데 p에 기울인 도구를 두는 플랜지 T. */
  function toolT(p, rzDeg, yaw, tilt, c) {
    const t = Math.cos((rzDeg - yaw) * D) > 0 ? tilt : -tilt;
    const [x, a3] = toolAxes(rzDeg, t);
    const y = [a3[1] * x[2] - a3[2] * x[1], a3[2] * x[0] - a3[0] * x[2], a3[0] * x[1] - a3[1] * x[0]];
    const T = eye(), o = c.tip_offset, L = c.tool_len;
    for (let r = 0; r < 3; r++) {
      T[r][0] = x[r]; T[r][1] = y[r]; T[r][2] = a3[r];
      T[r][3] = p[r] + (r === 2 ? c.air : 0) - (x[r] * o[0] + y[r] * o[1] + a3[r] * L);
    }
    return T;
  }
  /** pick_place.pick_sequence. g = {cls, center:[x,y,z], yaw, open_w}. → {steps, problems} */
  function pickSequence(g, hT, bins, c, objectTop, q6Home, targetCls) {
    const homeRz = Math.round(yawOf(hT) * 1e6) / 1e6, home = posT(hT);
    const rzG = yawToRz(g.yaw, homeRz), b = bins[targetCls || g.cls];
    let transit = Math.max(c.bin_top, objectTop) + c.transit_clear;
    transit = Math.max(transit, g.center[2] + c.approach);
    const tip = (x, y, z, r) => pointingT([x, y, z + c.air], c.tool_len, r, c.tip_offset);
    const [x, y, z] = g.center, tilt = g.tilt || 0;
    let pre, down, lift;
    if (tilt === 0) { pre = tip(x, y, z + c.approach, rzG); down = tip(x, y, z, rzG); lift = tip(x, y, transit, rzG); }
    else {               // 기울여 잡기: 손가락 방향으로 들어가 잡고, 같은 기울기로 위로
      const a3 = toolAxes(g.yaw, tilt)[1];
      pre = toolT(add3([x, y, z], a3, -c.approach), rzG, g.yaw, tilt, c); down = toolT([x, y, z], rzG, g.yaw, tilt, c);
      lift = toolT([x, y, transit], rzG, g.yaw, tilt, c);
    }
    const above = tip(b.point[0], b.point[1], transit, b.rz), drop = tip(b.point[0], b.point[1], b.point[2], b.rz);
    const cls = targetCls || g.cls;
    const steps = [go(hT, pre, "접근"), { kind: "open", poses: [], arg: g.open_w + (tilt === 0 ? c.open_extra : 0), label: "벌리기" },
      go(pre, down, "하강"), { kind: "close", poses: [], arg: FORCE[g.cls] || "strong", label: "닫기" },
      go(down, lift, "상승"), around(lift, above, `${cls} 통 위로`), go(above, drop, "통 안으로"),
      { kind: "open", poses: [], arg: SPEC.max_open, label: "놓기" }, go(drop, above, "통 위로")];
    if (c.check_drop) {
      const chk = checkPose(b, hT, c, q6Home === undefined ? HOME_Q6 : q6Home);
      steps.push(around(above, chk, "확인 자세로"), { kind: "check", poses: [], arg: cls, label: "확인" }, around(chk, hT, "홈으로"));
    } else steps.push(around(above, hT, "홈으로"));
    let problems = [];
    for (const s of steps) if (s.kind === "move") problems = problems.concat(checkPath(s.poses, home).map((p) => `${s.label}: ${p}`));
    return { steps, problems };
  }
  /** 못 잡았을 때: 잡는 높이에서 이동 높이로 올라가 홈으로(자동 반복 실패 처리). */
  function abortSequence(fromT, hT, transitZ) {
    const up = clone(fromT); up[2][3] = transitZ;
    return [go(fromT, up, "빈손으로 상승"), around(up, hT, "홈으로")];
  }

  function binContents(items, b, half) {
    const out = {};
    for (const [cls, p] of items) if (Math.abs(p[0] - b.point[0]) <= half && Math.abs(p[1] - b.point[1]) <= half) out[cls] = (out[cls] || 0) + 1;
    return out;
  }
  function dropVerdict(cls, counts, before) {
    const n = counts[cls] || 0;
    if (n === 0) return "missing";
    return before === null || before === undefined || n > before ? "in" : "unchanged";
  }

  // ---- 물건과 잡을 자리(정답 모양으로) ----
  /** 무작위(같은 번호면 같은 장면). */
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  /** 물건 위에서 본 모양(볼록 다각형). 누운 물건: 긴 방향 a(바닥→입구/목), 서 있는 물건: 8각형. */
  function footprint(o) {
    const s = SHAPES[o.cls];
    if (o.standing) {
      const r = s.rTop, pts = [];
      for (let k = 0; k < 8; k++) pts.push([o.x + r * Math.cos(k * Math.PI / 4), o.y + r * Math.sin(k * Math.PI / 4)]);
      return pts;
    }
    const a = [Math.cos(o.theta * D), Math.sin(o.theta * D)], b = [-a[1], a[0]], h = s.len / 2;
    const P = (t, w) => [o.x + a[0] * t + b[0] * w, o.y + a[1] * t + b[1] * w];
    return [P(-h, -s.rBot), P(h, -s.rTop), P(h, s.rTop), P(-h, s.rBot)];
  }
  function topZ(o) { const s = SHAPES[o.cls]; return o.z - (o.standing ? s.len / 2 : s.radius) + (o.standing ? s.len : 2 * s.radius); }
  function rectPoly(c, u, hu, hv) {
    const v = [-u[1], u[0]];
    return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => [c[0] + u[0] * hu * i + v[0] * hv * j, c[1] + u[1] * hu * i + v[1] * hv * j]);
  }
  function polysOverlap(A, B) {           // 볼록 다각형 분리축
    for (const P of [A, B]) {
      for (let i = 0; i < P.length; i++) {
        const p = P[i], q = P[(i + 1) % P.length], n = [q[1] - p[1], p[0] - q[0]];
        let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
        for (const x of A) { const d = x[0] * n[0] + x[1] * n[1]; a0 = Math.min(a0, d); a1 = Math.max(a1, d); }
        for (const x of B) { const d = x[0] * n[0] + x[1] * n[1]; b0 = Math.min(b0, d); b1 = Math.max(b1, d); }
        if (a1 < b0 || b1 < a0) return false;
      }
    }
    return true;
  }
  /** 집는 통 안쪽(베이스 xy)으로 옮긴 좌표 → 안이면 true. */
  function toSource(p) {
    const c = Math.cos(-SOURCE.ang * D), s = Math.sin(-SOURCE.ang * D), dx = p[0] - SOURCE.cx, dy = p[1] - SOURCE.cy;
    return [c * dx - s * dy, s * dx + c * dy];
  }
  const insideSource = (poly, shrink) => poly.every((p) => { const q = toSource(p); return Math.abs(q[0]) <= SOURCE.w / 2 - shrink && Math.abs(q[1]) <= SOURCE.l / 2 - shrink; });
  function sourceToBase(u, v) {
    const c = Math.cos(SOURCE.ang * D), s = Math.sin(SOURCE.ang * D);
    return [SOURCE.cx + c * u - s * v, SOURCE.cy + s * u + c * v];
  }
  /** 같은 번호로 30번까지 다시 놓아 보고 가장 많이 들어간 장면. */
  function makeScene(counts, standingFrac, seed) {
    const want = CLASSES.reduce((n, c) => n + (counts[c] || 0), 0);
    let best = [];
    for (let k = 0; k < 30 && best.length < want; k++) {
      const objs = placeOnce(counts, standingFrac, (seed * 7919 + k * 104729) >>> 0);
      if (objs.length > best.length) best = objs;
    }
    return best;
  }
  /** 집는 통 크기 바꾸기(실험용, mm). */
  function setSource(w, l) { SOURCE.w = w; SOURCE.l = l; }
  function placeOnce(counts, standingFrac, seed) {
    const R = rng(seed), objs = [];
    let id = 0;
    const order = [];
    for (const cls of CLASSES) for (let k = 0; k < (counts[cls] || 0); k++) order.push(cls);
    order.sort((x, y) => SHAPES[y].len - SHAPES[x].len);      // 큰 것부터(작은 통이라 나중에 큰 게 안 들어감)
    for (const cls of order) {
      // 놓을 수 있는 자리 후보 중 벽에 가장 가까운 곳(물건은 굴러서 벽 쪽에 모임 → 남은 자리가 넓게 남음)
      let best = null, bestScore = -Infinity;
      for (let tries = 0, found = 0; tries < 3000 && found < 60; tries++) {
        const standing = R() < standingFrac;
        const [x, y] = sourceToBase((R() - 0.5) * SOURCE.w, (R() - 0.5) * SOURCE.l);
        const s = SHAPES[cls];
        // 좁은 통에서는 대부분 벽과 거의 나란히 눕는다(70%: 통 축 ± 25°, 나머지는 아무 방향)
        const theta = R() < 0.7 ? SOURCE.ang + 90 * Math.floor(R() * 4) + (R() - 0.5) * 50 : R() * 360;
        const o = { id, cls, standing, x, y, theta, z: SOURCE_FLOOR + (standing ? s.len / 2 : s.radius), state: "source" };
        const fp = footprint(o);
        if (!insideSource(fp, 1)) continue;
        const grown = rectPoly([x, y], [Math.cos(theta * D), Math.sin(theta * D)], (standing ? s.rTop : s.len / 2) + 1, s.rTop + 1);   // 물건끼리 닿아도 됨(1mm)
        if (objs.some((q) => polysOverlap(grown, footprint(q)))) continue;
        found++;
        const q = toSource([x, y]);
        const score = Math.max(Math.abs(q[0]) / SOURCE.w, Math.abs(q[1]) / SOURCE.l) + 0.3 * R();
        if (score > bestScore) { best = o; bestScore = score; }
      }
      if (best) { objs.push(best); id++; }
    }
    return objs;
  }

  /** grasp_plan.analytic_candidates + check를 정답 모양에. dets = [{obj, cls, conf}] (cls는 인식이 붙인 종류).
   * 반환 {grasps(점수 순, 물건마다 하나), rejected:[{det, reason}]} */
  function planGrasps(dets, world, homeCam) {
    const grasps = [], rejected = [];
    dets.forEach((d, i) => {
      const o = d.obj, shape = SHAPES[d.cls];
      if (!shape) { rejected.push({ det: i, reason: `모르는 종류 ${d.cls}` }); return; }
      const fp = footprint(o);
      if (fp.some((p) => { const [u, v] = project([p[0], p[1], SOURCE_FLOOR], homeCam); return u < EDGE || v < EDGE || u > K.W - EDGE || v > K.H - EDGE; })) {
        rejected.push({ det: i, reason: "화면 가장자리에 걸림" }); return;
      }
      if (o.standing) { rejected.push({ det: i, reason: "서 있음(서 있는 물건 잡기는 아직 안 만듦)" }); return; }
      // 실제 모양(o.cls)으로 폭을 재고, 인식한 종류(d.cls)의 반지름·잡는 곳 규칙을 쓴다(헷갈리면 잘못 잡음)
      const real = SHAPES[o.cls];
      const a = [Math.cos(o.theta * D), Math.sin(o.theta * D)], b = [-a[1], a[0]], h = real.len / 2;
      const s0 = -h + shape.frac * real.len;
      const halfW = (t) => real.rBot + (real.rTop - real.rBot) * (t + h) / real.len;
      const z = SOURCE_FLOOR + shape.radius;
      const others = world.filter((q) => q !== o && q.state === "source");
      const otherPolys = others.map((q) => ({ q, poly: footprint(q), top: topZ(q) }));
      const cands = [];
      for (const off of OFFSETS) {
        const p = s0 + off;
        if (!(-h + SPEC.finger_width / 2 <= p && p <= h - SPEC.finger_width / 2)) continue;
        for (const ang of ANGLES) {
          const t = ang * D, closing = [b[0] * Math.cos(t) + a[0] * Math.sin(t), b[1] * Math.cos(t) + a[1] * Math.sin(t)];
          const w = 2 * halfW(p) / Math.cos(t);
          const ctr = [o.x + a[0] * p, o.y + a[1] * p];
          const yaw = ((Math.atan2(closing[1], closing[0]) / D) % 180 + 180) % 180;
          const g = { det: i, obj: o, cls: d.cls, center: [ctr[0], ctr[1], z], yaw, open_w: w + 2 * SPEC.margin, axis_off: off, ang_off: ang, conf: d.conf, tilt: 0 };
          cands.push(g);
          if (ang === 0 && OPT.tilt) for (const tl of TILTS) cands.push(Object.assign({}, g, { tilt: tl }));
        }
      }
      const graded = cands.map((g) => grade(g, otherPolys, z));
      const ok = graded.filter((g) => g.state);
      if (ok.length) grasps.push(ok.reduce((m, g) => (g.score > m.score ? g : m)));
      else {
        const cnt = {};
        graded.forEach((g) => { cnt[g.reason] = (cnt[g.reason] || 0) + 1; });
        const why = Object.entries(cnt).sort((x, y) => y[1] - x[1])[0];
        rejected.push({ det: i, reason: why ? why[0] : "후보 없음" });
      }
    });
    grasps.sort((x, y) => y.score - x.score);
    return { grasps, rejected };
  }
  /** 점 p가 물건 o(정답 모양) 안인가. 누운 것은 원뿔대, 서 있는 것은 세운 원기둥. */
  function insideObj(p, o) {
    const s = SHAPES[o.cls];
    if (o.standing) return hyp(p[0] - o.x, p[1] - o.y) <= s.rTop && p[2] >= o.z - s.len / 2 && p[2] <= o.z + s.len / 2;
    const a = [Math.cos(o.theta * D), Math.sin(o.theta * D), 0], d = [p[0] - o.x, p[1] - o.y, p[2] - o.z];
    const t = d[0] * a[0] + d[1] * a[1];
    if (Math.abs(t) > s.len / 2) return false;
    const r = s.rBot + (s.rTop - s.rBot) * (t + s.len / 2) / s.len;
    return hyp(d[0] - a[0] * t, d[1] - a[1] * t, d[2]) <= r;
  }
  /** 집는 통 벽: 테두리 아래인데 안쪽 밖이면 벽(또는 벽 너머). */
  function inWall(p) {
    if (p[2] >= TABLE_Z + SOURCE.depth) return false;
    const q = toSource(p);
    return Math.abs(q[0]) > SOURCE.w / 2 || Math.abs(q[1]) > SOURCE.l / 2;
  }
  /** grasp_plan.check_tilted를 정답 모양에(뎁스 점 대신 통 벽·바닥·다른 물건 모양). */
  function gradeTilted(g, others) {
    if (g.open_w > SPEC.max_open) return Object.assign({}, g, { reason: `벌림 폭 초과(${g.open_w.toFixed(0)} > ${SPEC.max_open.toFixed(0)}mm)` });
    const boxes = gripperBoxes(g);
    if (Math.min(...boxes.map((b) => Math.min(...boxPoints(b).map((p) => p[2])))) < SOURCE_FLOOR + FLOOR_GAP)
      return Object.assign({}, g, { reason: "기울이면 아래 손가락이 바닥에 닿음" });
    const hit = (b, n) => boxPoints(b, n).some((p) => inWall(p) || others.some((o) => insideObj(p, o)));
    if (hit(boxes[0], [2, 2, 9]) || hit(boxes[1], [2, 2, 9])) return Object.assign({}, g, { reason: "기울여도 손가락 자리에 벽/물체" });
    if (hit(boxes[2], [6, 4, 8])) return Object.assign({}, g, { reason: "기울이면 그리퍼 몸통이 걸림" });
    const score = 2.0 - Math.abs(g.tilt) / TILT_SCORE - Math.abs(g.axis_off) / 40.0 + 0.2 * g.conf;
    return Object.assign({}, g, { state: "clear", clearance: 0, score });
  }
  function grade(g, otherPolys, centerZ) {
    if (g.tilt) return gradeTilted(g, otherPolys.map((o) => o.q));
    if (g.open_w > SPEC.max_open) return Object.assign({}, g, { reason: `벌림 폭 초과(${g.open_w.toFixed(0)} > ${SPEC.max_open.toFixed(0)}mm)` });
    const t = g.yaw * D, c = [Math.cos(t), Math.sin(t)];
    const tipZ = Math.max(SOURCE_FLOOR + 3.0, centerZ - TIP_BELOW);
    const high = otherPolys.filter((o) => o.top > tipZ + OBST_TOL);
    const wallHit = (poly) => !insideSource(poly, 0);
    const sides = [1, -1].map((sd) => {
      const s = [c[0] * sd, c[1] * sd], fc = [g.center[0] + s[0] * (g.open_w / 2 + SPEC.finger_thick / 2), g.center[1] + s[1] * (g.open_w / 2 + SPEC.finger_thick / 2)];
      const poly = rectPoly(fc, s, SPEC.finger_thick / 2, SPEC.finger_width / 2);
      return { s, fc, wall: wallHit(poly), hits: high.filter((o) => polysOverlap(poly, o.poly)) };
    });
    let clearance = 10.0, wedges = 0;
    for (let k = 0; k < 2; k++) {
      const { s, fc, wall, hits } = sides[k];
      if (wall) return Object.assign({}, g, { reason: "손가락 자리에 벽/모르는 물체" });
      if (!hits.length) {
        for (const extra of [2, 4, 6, 8, 10]) {
          const poly = rectPoly([fc[0] + s[0] * extra / 2, fc[1] + s[1] * extra / 2], s, SPEC.finger_thick / 2 + extra / 2, SPEC.finger_width / 2);
          if (wallHit(poly) || high.some((o) => polysOverlap(poly, o.poly))) { clearance = Math.min(clearance, extra - 2); break; }
        }
        continue;
      }
      let neighboursMove = true;
      for (const j of hits) {
        const far = Math.max(...j.poly.map((p) => (p[0] - g.center[0]) * s[0] + (p[1] - g.center[1]) * s[1]));
        const hw = (SPEC.finger_thick + SPEC.margin) / 2;
        const room = rectPoly([g.center[0] + s[0] * (far + hw), g.center[1] + s[1] * (far + hw)], s, hw, SPEC.finger_width / 2);
        const blockers = otherPolys.filter((o) => o !== j && o.top > SOURCE_FLOOR + PUSH_ROOM_Z);
        if (wallHit(room) || blockers.some((o) => polysOverlap(room, o.poly)) || polysOverlap(room, footprint(g.obj))) neighboursMove = false;
      }
      const targetMoves = !sides[1 - k].hits.length && !sides[1 - k].wall;
      if (!(neighboursMove || targetMoves)) return Object.assign({}, g, { reason: "옆 물건도 잡을 물건도 비킬 자리 없음" });
      wedges++;
      clearance = 0;
    }
    const state = wedges === 0 ? "clear" : "wedge";
    const score = 2.0 - 0.6 * wedges + clearance / 20.0 - Math.abs(g.axis_off) / 40.0 - Math.abs(g.ang_off) / 60.0 + 0.2 * g.conf;
    return Object.assign({}, g, { state, clearance, score });
  }

  return {
    HOME, HOME_Q6, J1_LATERAL, SIGN, X, K, REACH, STEP_MM, STEP_DEG, AROUND_MARGIN, TABLE_Z, PICK, SPEC, SHAPES, CLASSES, FORCE,
    BINS, SOURCE, SOURCE_FLOOR, D,
    mul, eye, clone, eulerToR, poseToT, posT, rotT, yawOf, wrap, wristT, interpolate,
    estimateJ1, estimateQ6, homeT, cameraT, project, pixelToPlane, checkPose,
    checkPath, yawToRz, pickSequence, abortSequence, binContents, dropVerdict,
    lerpPose, rotAngle, tipOf, TILTS, OPT, toolAxes, gripperBoxes, boxPoints, toolT, insideObj, inWall,
    rng, footprint, topZ, setSource, rectPoly, polysOverlap, insideSource, toSource, sourceToBase, makeScene, planGrasps,
  };
});
