/* sim_core.js가 파이썬 실제 코드와 같은 답을 내는지(vectors.json) + 잡을 자리 간단판 시험.
 * 실행: node spike/sim/test_core.js   (기준값 다시 만들기: python spike/sim/make_vectors.py) */
"use strict";
const path = require("path");
const S = require("./sim_core.js");
const V = require(path.join(__dirname, "vectors.json"));
let fails = 0, passes = 0;
function ok(cond, msg) { if (cond) passes++; else { fails++; console.log("FAIL:", msg); } }
function close(a, b, tol, msg) {
  const fa = [].concat(...[].concat(a)), fb = [].concat(...[].concat(b));
  const flat = (x) => (Array.isArray(x) ? x.flat(3) : [x]);
  const A = flat(a), B = flat(b);
  const d = Math.max(...A.map((v, i) => Math.abs(v - B[i])));
  ok(A.length === B.length && d <= tol, `${msg} (차이 ${d})`);
}
const hT = S.poseToT(V.home[0], V.home[1]);
close(S.X, V.X, 1e-12, "손눈 X");
for (const [k, T] of Object.entries(V.check_pose)) close(S.checkPose(S.BINS[k], hT, S.PICK, S.HOME_Q6), T, 1e-4, `확인 자세 ${k}`);
for (const q of V.q6) close(S.estimateQ6(S.poseToT(q.pos, q.ori), hT, S.HOME_Q6, 1), q.q6, 1e-9, `q6 ${q.pos}`);
for (const [y, r] of V.yaw_to_rz) close(S.yawToRz(y, -110.65), r, 1e-9, `yaw_to_rz ${y}`);
for (const sq of V.sequences) {
  const c = Object.assign({}, S.PICK, { air: sq.air });
  const { steps, problems } = S.pickSequence({ cls: sq.cls, center: sq.center, yaw: sq.yaw, open_w: sq.open_w, tilt: sq.tilt }, hT, S.BINS, c, sq.top, S.HOME_Q6);
  ok(JSON.stringify(problems) === JSON.stringify(sq.problems), `${sq.cls} 범위 문제 ${problems}`);
  ok(steps.length === sq.steps.length, `${sq.cls} 단계 수 ${steps.length} != ${sq.steps.length}`);
  steps.forEach((s, i) => {
    const p = sq.steps[i];
    ok(s.kind === p.kind && s.label === p.label, `${sq.cls} ${i} 단계 ${s.label}`);
    ok(s.poses.length === p.n, `${sq.cls} ${s.label} 나눈 수 ${s.poses.length} != ${p.n}`);
    if (p.first) { close(s.poses[0], p.first, 1e-4, `${sq.cls} ${s.label} 첫 자세`); close(s.poses[s.poses.length - 1], p.last, 1e-4, `${sq.cls} ${s.label} 끝 자세`); }
    if (p.arg !== null && typeof p.arg !== "object") ok(s.arg === p.arg || Math.abs(s.arg - p.arg) < 1e-9, `${sq.cls} ${s.label} arg ${s.arg} != ${p.arg}`);
  });
}
// 기울여 잡기 상자(손가락 2 + 몸통) 꼭짓점
ok(JSON.stringify(S.TILTS) === JSON.stringify(V.tilts), "기울기 후보");
for (const bx of V.boxes) {
  const got = S.gripperBoxes({ center: bx.center, yaw: bx.yaw, open_w: bx.open_w, tilt: bx.tilt }).map((b) => S.boxPoints(b));
  close(got, bx.corners, 1e-6, `상자 꼭짓점 tilt ${bx.tilt}`);
}
// 잡을 자리 간단판
const homeCam = S.cameraT(hT, S.HOME_Q6);
{ // 혼자 누운 캔(통 가운데): clear, 직각, 벌림 = 65 + 10
  const o = { id: 0, cls: "can", standing: false, x: 326, y: -83, theta: 20, z: S.SOURCE_FLOOR + 32.5, state: "source" };
  const r = S.planGrasps([{ obj: o, cls: "can", conf: 0.9 }], [o], homeCam);
  ok(r.grasps.length === 1 && r.grasps[0].state === "clear", "혼자 누운 캔 clear");
  close(r.grasps[0].open_w, 75, 1e-9, "캔 벌림");
  close(Math.abs(S.wrap(r.grasps[0].yaw - 110) % 180), 0, 1e-9, "닫는 방향 = 긴 방향 + 90");
}
const wallCan = (gap, extra) => {   // 통 +v 벽과 나란히 누운 캔, 벽과 틈 gap
  const [x, y] = S.sourceToBase(0, S.SOURCE.l / 2 - 32.5 - gap);
  return { id: 0, cls: "can", standing: false, x, y, theta: 5.6, z: S.SOURCE_FLOOR + 32.5, state: "source" };
};
const wallDir = () => { const a = S.sourceToBase(0, 1), b = S.sourceToBase(0, 0); return [a[0] - b[0], a[1] - b[1]]; };
{ // 벽과 틈 1.5mm: 기울이기 끄면 거절, 켜면 35~40° 기울여 위쪽 손가락이 벽 쪽
  const o = wallCan(1.5);
  S.OPT.tilt = false;
  let r = S.planGrasps([{ obj: o, cls: "can", conf: 0.9 }], [o], homeCam);
  ok(r.grasps.length === 0 && /벽/.test(r.rejected[0].reason), `기울이기 끔: 벽 옆 캔 거절 ${JSON.stringify(r.rejected)}`);
  S.OPT.tilt = true;
  r = S.planGrasps([{ obj: o, cls: "can", conf: 0.9 }], [o], homeCam);
  ok(r.grasps.length === 1 && Math.abs(r.grasps[0].tilt) >= 35, `기울이기 켬: 벽 옆 캔 잡음 ${JSON.stringify(r.rejected)} ${r.grasps.map((g) => g.tilt)}`);
  if (r.grasps.length) {
    const [c3] = S.toolAxes(r.grasps[0].yaw, r.grasps[0].tilt), w = wallDir();
    ok((c3[0] * w[0] + c3[1] * w[1]) * c3[2] > 0, "위쪽 손가락이 벽 쪽");
    const { problems } = S.pickSequence(r.grasps[0], hT, S.BINS, S.PICK, 50, S.HOME_Q6);
    ok(problems.length === 0, `기울인 경로 범위 안 ${problems}`);
  }
}
{ // 틈 9mm: 가장 덜 기울인 20°
  const o = wallCan(9);
  const r = S.planGrasps([{ obj: o, cls: "can", conf: 0.9 }], [o], homeCam);
  ok(r.grasps.length === 1 && Math.abs(r.grasps[0].tilt) === 20, `틈 9mm → 20° (${r.grasps.map((g) => g.tilt)})`);
}
{ // 벽 반대쪽에 캔이 붙어 있으면 몸통/손가락이 걸려 기울여 잡기도 안 됨
  const o = wallCan(1.5), [x, y] = S.sourceToBase(0, S.SOURCE.l / 2 - 32.5 - 1.5 - 66);
  const n = Object.assign({}, o, { id: 1, x, y });
  const r = S.planGrasps([{ obj: o, cls: "can", conf: 0.9 }, { obj: n, cls: "can", conf: 0.9 }], [o, n], homeCam);
  ok(!r.grasps.some((g) => g.det === 0), `벽과 캔 사이에 낀 캔은 못 잡음 ${r.grasps.map((g) => g.det + ":" + g.tilt)}`);
}
{ // 서 있는 컵 → 거절(아직 안 만듦)
  const o = { id: 0, cls: "paper_cup", standing: true, x: 326, y: -83, theta: 0, z: S.SOURCE_FLOOR + 38, state: "source" };
  const r = S.planGrasps([{ obj: o, cls: "paper_cup", conf: 0.9 }], [o], homeCam);
  ok(r.grasps.length === 0 && /서 있음/.test(r.rejected[0].reason), "서 있는 컵 거절");
}
{ // 같은 무작위 번호 → 같은 장면, 통 안·안 겹침
  const N = { can: 1, paper_cup: 1, plastic_bottle: 1 };
  const a = S.makeScene(N, 0, 7), b = S.makeScene(N, 0, 7);
  ok(JSON.stringify(a) === JSON.stringify(b), "같은 번호 같은 장면");
  let full = 0;
  for (let seed = 1; seed <= 50; seed++) full += S.makeScene(N, 0, seed).length === 3 ? 1 : 0;
  ok(full >= 48, `기본 3개(캔·컵·병 하나씩)가 다 들어가는 장면 ${full}/50`);
  ok(a.every((o) => S.insideSource(S.footprint(o), 0)), "모두 통 안");
  ok(a.every((o, i) => a.every((q, j) => i === j || !S.polysOverlap(S.footprint(o), S.footprint(q)))), "안 겹침");
}
ok(S.dropVerdict("can", { can: 1 }, null) === "in" && S.dropVerdict("can", { can: 2 }, 2) === "unchanged" && S.dropVerdict("can", {}, 2) === "missing", "판정");
console.log(`${passes} 통과, ${fails} 실패`);
process.exit(fails ? 1 : 0);
