// trashsort 설치·운영 매뉴얼 (화면 캡처 + UI 설명). node build.js <out.pptx>
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const SHOTS = path.join(__dirname, "shots");
const OUT = process.argv[2] || path.join(__dirname, "trashsort_매뉴얼.pptx");
const FONT = "맑은 고딕";
const THEME = {
  name: "trashsort",
  headFontFace: FONT, bodyFontFace: FONT,
  colors: {
    dk1: "1E2A24", lt1: "FFFFFF", dk2: "17392B", lt2: "EEF3EF",
    accent1: "2E7D57", accent2: "F2A900", accent3: "C62828", accent4: "3B6FD8",
    accent5: "7A8A80", accent6: "8CC63F", hlink: "2E7D57", folHlink: "5B6B61",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                 // 13.333 × 7.5 in
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "trashsort 설치·운영 매뉴얼";
pres.author = "trashsort";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5;

// ---------- 레이아웃 ----------
pres.defineSlideMaster({
  title: "TITLE", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.4, fontSize: 44, bold: true, align: "left",
                                color: C.background1, fontFace: FONT, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 11.7, h: 1.6, fontSize: 18, align: "left",
                                color: "CFE3D8", fontFace: FONT, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.9, w: 11.7, h: 1.2, fontSize: 40, bold: true, align: "left",
                                color: C.background1, fontFace: FONT, valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.2, w: 11.7, h: 1.0, fontSize: 18, align: "left",
                                color: "CFE3D8", fontFace: FONT, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.3, h: 0.75, fontSize: 30, bold: true, align: "left",
                                color: C.text2, fontFace: FONT, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.35, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "7A8A80", fontFace: FONT, align: "right" },
});

// ---------- 도우미 ----------
let section = "";
function sec(title) { section = title; pres.addSection({ title }); }
function slide(master) { return pres.addSlide({ masterName: master, sectionTitle: section }); }
function title(s, t) { s.addText(t, { placeholder: "title" }); }

function badge(s, n, x, y, r, name) {
  s.addShape(pres.shapes.OVAL, { x: x - r, y: y - r, w: 2 * r, h: 2 * r, fill: { color: C.accent2 },
    line: { color: C.text1, width: 1.25 }, objectName: name || `번호 ${n}` });
  s.addText(String(n), { x: x - r, y: y - r, w: 2 * r, h: 2 * r, fontSize: r >= 0.2 ? 16 : r >= 0.16 ? 13 : 10, bold: true,
    color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `번호 글자 ${n}` });
}

// 화면 캡처 + 번호 + 오른쪽 설명.  shot: {file, w, h, crop?}  marks: [[n, px, py]]  items: [[n, 제목, 설명]]
function screen(t, shot, marks, items, opt = {}) {
  const s = slide("CONTENT");
  title(s, t);
  let file = shot.file, sw = shot.w, sh = shot.h, ox = 0, oy = 0;
  const crop = opt.crop === false ? null : CROPS[shot.file.replace(".png", "")];
  if (crop) {
    file = shot.file.replace(".png", "_crop.png"); ox = crop[0]; oy = crop[1]; sw = crop[2] - crop[0]; sh = crop[3] - crop[1];
  }
  const box = opt.box || (crop ? { x: 0.95, y: 1.25, w: 4.7, h: 5.8 } : { x: 0.5, y: 1.25, w: 8.3, h: 5.75 });
  const scale = Math.min(box.w / sw, box.h / sh);
  const iw = sw * scale, ih = sh * scale;
  const ix = box.x, iy = box.y;
  s.addImage({ path: path.join(SHOTS, file), x: ix, y: iy, w: iw, h: ih, objectName: "화면 캡처",
               altText: t + " 화면" });
  s.addShape(pres.shapes.RECTANGLE, { x: ix, y: iy, w: iw, h: ih, fill: { type: "none" },
    line: { color: "C9D3CD", width: 0.75 }, objectName: "캡처 테두리" });
  const offCrop = [];
  for (const [n, px, py, where] of marks) {   // 잘라 넣은 화면: 번호는 그림 왼쪽 여백에 (글자를 가리지 않게)
    if (crop && (px < crop[0] || px > crop[2] || py < crop[1] || py > crop[3])) { offCrop.push([n, px, py]); continue; }
    const gutter = (crop && opt.gutter !== false || opt.gutter === true) && where !== "in";
    badge(s, n, gutter ? ix - 0.27 : ix + (px - ox) * scale, iy + (py - oy) * scale, crop || opt.gutter ? 0.2 : 0.18);
  }
  const cx = opt.textX || (ix + iw + 0.45);
  let cw = W - 0.5 - cx;
  if (crop) {                                   // 오른쪽 위: 전체 화면 축소판 + 잘라낸 곳 표시
    const tw = 2.9, k = tw / shot.w, th = shot.h * k, tx = W - 0.5 - tw, ty = 1.25;
    s.addImage({ path: path.join(SHOTS, shot.file), x: tx, y: ty, w: tw, h: th, objectName: "전체 화면 축소판",
                 altText: "전체 화면에서의 위치" });
    s.addShape(pres.shapes.RECTANGLE, { x: tx + crop[0] * k, y: ty + crop[1] * k, w: (crop[2] - crop[0]) * k,
      h: Math.min(crop[3], shot.h) * k - crop[1] * k, fill: { type: "none" }, line: { color: C.accent2, width: 2 },
      objectName: "잘라낸 곳" });
    for (const [n, px, py] of offCrop) badge(s, n, tx + px * k, ty + py * k, 0.13, `축소판 번호 ${n}`);
    s.addText("전체 화면에서의 위치", { x: tx, y: ty + th + 0.05, w: tw, h: 0.3, fontSize: 10, color: "7A8A80",
      margin: 0, isTextBox: true, align: "left" });
    cw = tx - 0.3 - cx;
  }
  let y = box.y + 0.05;
  const gap = opt.gap || Math.min(0.95, (box.h - 0.1 - (opt.lead ? (opt.leadH || 0.95) + 0.1 : 0)) / Math.max(items.length, 1));
  if (opt.lead) {
    const lh = opt.leadH || 0.95;
    s.addText(opt.lead, { x: cx, y, w: cw, h: lh, fontSize: 13, color: C.text1, margin: 0, isTextBox: true,
                          valign: "top", objectName: "안내" });
    y += lh + 0.1;
  }
  for (const [n, head, desc] of items) {
    badge(s, n, cx + 0.18, y + 0.2, 0.16, `설명 번호 ${n}`);
    s.addText([{ text: head, options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } },
               { text: desc, options: { fontSize: 13, color: C.text1 } }],
              { x: cx + 0.45, y, w: cw - 0.45, h: gap - 0.08, margin: 0, valign: "top", isTextBox: true,
                paraSpaceAfter: 2, objectName: `설명 ${n}` });
    y += gap;
  }
  if (opt.notes) s.addNotes(opt.notes);
  return s;
}

const SHOT = (file, w = 1600, h = 1000) => ({ file, w, h });
const CROPS = require("./crops.json");

// 표 하나 (머리 행 진하게)
function table(s, rows, x, y, w, colW, opt = {}) {
  const fs = opt.fontSize || 13;
  const data = rows.map((r, i) => r.map((c) => ({ text: c, options: i === 0
    ? { bold: true, color: C.background1, fill: { color: C.accent1 }, fontSize: fs }
    : { color: C.text1, fill: { color: i % 2 ? C.background1 : C.background2 }, fontSize: fs } })));
  s.addTable(data, { x, y, w, colW, border: { type: "solid", color: "C9D3CD", pt: 0.75 }, fontFace: FONT,
                     valign: "middle", margin: [4, 6, 4, 6], rowH: opt.rowH || 0.42, objectName: opt.name || "표" });
}

function card(s, x, y, w, h, head, body, opt = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: opt.fill || C.background2 },
    line: { color: opt.line || "D5DED8", width: 0.75 }, objectName: "카드 " + head });
  if (opt.num !== undefined) badge(s, opt.num, x + 0.38, y + 0.4, 0.2, "카드 번호 " + opt.num);
  const tx = opt.num !== undefined ? x + 0.75 : x + 0.25;
  s.addText(head, { x: tx, y: y + 0.18, w: w - (tx - x) - 0.2, h: 0.45, fontSize: 16, bold: true,
                    color: opt.headColor || C.text2, margin: 0, isTextBox: true, valign: "middle", objectName: "카드 제목" });
  s.addText(body, { x: x + 0.25, y: y + 0.75, w: w - 0.45, h: h - 0.9, fontSize: 15, color: C.text1, margin: 0,
                    isTextBox: true, valign: "top", objectName: "카드 내용", paraSpaceAfter: 3 });
}

module.exports = { pres, C, HEX, W, H, sec, slide, title, badge, screen, SHOT, table, card, FONT, THEME, OUT, applyTheme };
