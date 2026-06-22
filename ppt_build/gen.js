const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const Fa = require("react-icons/fa");

// ---------- palette ----------
const C = {
  dark:   "151233",  // deep indigo (dark bg)
  dark2:  "211C4D",
  light:  "F6F5FB",  // light bg
  card:   "FFFFFF",
  ink:    "1E1B3A",  // near-black text
  body:   "44415F",  // body text
  muted:  "8B88A8",  // muted
  primary:"5B4FE9",  // vivid indigo-violet
  primaryD:"3F36B0",
  pink:   "EC4899",
  cyan:   "06B6D4",
  line:   "E4E2F0",
};
// emotion colors
const E = {
  joy:"F59E0B", sad:"3B82F6", anger:"EF4444", anxiety:"8B5CF6", surprise:"10B981",
  embarrass:"14B8A6", hurt:"6366F1",
};

const HFONT = "Arial Black";
const BFONT = "Calibri";

// ---------- icon rasterizer ----------
async function icon(IconComponent, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(
    React.createElement(IconComponent, { color, size: String(size) })
  );
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}

(async () => {
  const p = new pptxgen();
  p.layout = "LAYOUT_WIDE"; // 13.3 x 7.5
  p.author = "3조";
  p.title = "한국어 감정 분석 시스템";
  const W = 13.3, H = 7.5;

  // pre-render icons
  const ic = {
    brain:   await icon(Fa.FaBrain, "#FFFFFF"),
    brainP:  await icon(Fa.FaBrain, "#" + C.primary),
    db:      await icon(Fa.FaDatabase, "#FFFFFF"),
    filter:  await icon(Fa.FaFilter, "#FFFFFF"),
    lang:    await icon(Fa.FaLanguage, "#FFFFFF"),
    net:     await icon(Fa.FaProjectDiagram, "#FFFFFF"),
    chart:   await icon(Fa.FaChartBar, "#FFFFFF"),
    target:  await icon(Fa.FaBullseye, "#" + C.pink),
    users:   await icon(Fa.FaUsers, "#" + C.primary),
    warn:    await icon(Fa.FaExclamationTriangle, "#" + C.pink),
    warnW:   await icon(Fa.FaExclamationTriangle, "#FFFFFF"),
    check:   await icon(Fa.FaCheckCircle, "#10B981"),
    robot:   await icon(Fa.FaRobot, "#FFFFFF"),
    term:    await icon(Fa.FaTerminal, "#FFFFFF"),
    music:   await icon(Fa.FaMusic, "#" + C.cyan),
    bolt:    await icon(Fa.FaBolt, "#" + C.pink),
    cube:    await icon(Fa.FaCubes, "#FFFFFF"),
    flask:   await icon(Fa.FaFlask, "#FFFFFF"),
    rocket:  await icon(Fa.FaRocket, "#FFFFFF"),
    search:  await icon(Fa.FaSearch, "#FFFFFF"),
  };

  const shadow = () => ({ type: "outer", color: "1E1B3A", blur: 9, offset: 3, angle: 90, opacity: 0.10 });

  // ---- reusable helpers ----
  function lightBase(slide, kicker, title) {
    slide.background = { color: C.light };
    // top kicker bar
    slide.addShape(p.shapes.RECTANGLE, { x: 0, y: 0, w: 0.22, h: H, fill: { color: C.primary } });
    slide.addText(kicker.toUpperCase(), {
      x: 0.7, y: 0.42, w: 9, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true,
      color: C.pink, charSpacing: 3, margin: 0,
    });
    slide.addText(title, {
      x: 0.7, y: 0.72, w: 12, h: 0.7, fontFace: HFONT, fontSize: 28, color: C.ink, margin: 0,
    });
  }
  function pageNum(slide, n) {
    slide.addText(String(n).padStart(2, "0"), {
      x: W - 1.0, y: H - 0.55, w: 0.6, h: 0.35, align: "right",
      fontFace: BFONT, fontSize: 11, color: C.muted, bold: true,
    });
    slide.addText("감정 분석 시스템 · 3조", {
      x: 0.7, y: H - 0.55, w: 5, h: 0.35, fontFace: BFONT, fontSize: 10, color: C.muted,
    });
  }
  function chip(slide, x, y, w, h, color, label, txtcolor = "FFFFFF") {
    slide.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color }, rectRadius: h/2, line: { type: "none" } });
    slide.addText(label, { x, y, w, h, align: "center", valign: "middle", fontFace: BFONT, fontSize: 11, bold: true, color: txtcolor, margin: 0 });
  }
  function iconBadge(slide, x, y, d, bg, iconData, iconpad) {
    slide.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y, w: d, h: d, fill: { color: bg }, rectRadius: 0.12, line: { type: "none" }, shadow: shadow() });
    const ip = iconpad ?? d*0.26;
    slide.addImage({ data: iconData, x: x+ip, y: y+ip, w: d-2*ip, h: d-2*ip });
  }

  // ============================================================
  // SLIDE 1 — TITLE (dark)
  // ============================================================
  let s = p.addSlide();
  s.background = { color: C.dark };
  // soft accent shapes
  s.addShape(p.shapes.OVAL, { x: 9.7, y: -2.2, w: 6, h: 6, fill: { color: C.primary, transparency: 70 }, line: { type: "none" } });
  s.addShape(p.shapes.OVAL, { x: 11.0, y: 4.2, w: 4.5, h: 4.5, fill: { color: C.pink, transparency: 80 }, line: { type: "none" } });
  // emotion dots motif
  const emo = [["기쁨", E.joy], ["슬픔", E.sad], ["분노", E.anger], ["불안", E.anxiety], ["놀람", E.surprise]];
  emo.forEach((e, i) => {
    const x = 1.0 + i*0.62;
    s.addShape(p.shapes.OVAL, { x, y: 1.35, w: 0.44, h: 0.44, fill: { color: e[1] }, line: { type: "none" } });
  });
  s.addText("KOREAN EMOTION ANALYSIS", {
    x: 1.0, y: 2.05, w: 10, h: 0.35, fontFace: BFONT, fontSize: 13, bold: true, color: C.cyan, charSpacing: 4, margin: 0,
  });
  s.addText("한국어 텍스트\n감정 분석 시스템", {
    x: 0.95, y: 2.45, w: 11, h: 2.0, fontFace: HFONT, fontSize: 46, color: "FFFFFF", lineSpacingMultiple: 1.0, margin: 0,
  });
  s.addText([
    { text: "딥러닝 기반 ", options: { color: "C9C6E8" } },
    { text: "5감정 분류", options: { color: C.cyan, bold: true } },
    { text: "  →  감정 기반 맞춤형 음악 추천", options: { color: "C9C6E8" } },
  ], { x: 1.0, y: 4.55, w: 11, h: 0.5, fontFace: BFONT, fontSize: 18, margin: 0 });
  // team chips
  const team = [["정진명", "PM · 데이터"], ["양은총", "Engineer · 모델"], ["윤동호", "Analyst · 평가"]];
  team.forEach((t, i) => {
    const x = 1.0 + i*3.0;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y: 5.55, w: 2.7, h: 0.95, fill: { color: C.dark2 }, rectRadius: 0.12, line: { color: C.primary, width: 1 } });
    s.addText(t[0], { x: x+0.25, y: 5.68, w: 2.3, h: 0.35, fontFace: BFONT, fontSize: 16, bold: true, color: "FFFFFF", margin: 0 });
    s.addText(t[1], { x: x+0.25, y: 6.04, w: 2.3, h: 0.3, fontFace: BFONT, fontSize: 11, color: C.cyan, margin: 0 });
  });
  s.addText("딥러닝 프로그램  |  팀 프로젝트  |  2026", { x: 1.0, y: 6.85, w: 8, h: 0.3, fontFace: BFONT, fontSize: 11, color: C.muted, margin: 0 });

  // ============================================================
  // SLIDE 2 — OVERVIEW
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Project Overview", "프로젝트 개요");
  // left: goal card
  s.addShape(p.shapes.RECTANGLE, { x: 0.7, y: 1.75, w: 6.2, h: 4.9, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
  s.addShape(p.shapes.RECTANGLE, { x: 0.7, y: 1.75, w: 0.12, h: 4.9, fill: { color: C.pink } });
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 1.05, y: 2.05, w: 0.7, h: 0.7, fill: { color: "FCE7F3" }, rectRadius: 0.12, line: { type: "none" } });
  s.addImage({ data: ic.target, x: 1.22, y: 2.22, w: 0.36, h: 0.36 });
  s.addText("목표", { x: 1.95, y: 2.05, w: 4.5, h: 0.7, valign: "middle", fontFace: HFONT, fontSize: 18, color: C.ink, margin: 0 });
  s.addText("사용자의 한국어 문장을 입력받아 감정을 자동 분류하고, 분류된 감정에 어울리는 음악을 추천하는 시스템을 구축한다.", {
    x: 1.1, y: 2.95, w: 5.5, h: 1.0, fontFace: BFONT, fontSize: 14.5, color: C.body, lineSpacingMultiple: 1.15, margin: 0,
  });
  s.addText("핵심 산출물", { x: 1.1, y: 4.0, w: 5, h: 0.35, fontFace: BFONT, fontSize: 12, bold: true, color: C.pink, margin: 0 });
  [
    "한국어 감정 분류 모델 (5감정)",
    "데이터 수집 → 전처리 → 학습 → 평가 파이프라인",
    "실시간 추론 데모 (터미널 인터페이스)",
  ].forEach((t, i) => {
    s.addImage({ data: ic.check, x: 1.1, y: 4.42 + i*0.62, w: 0.28, h: 0.28 });
    s.addText(t, { x: 1.5, y: 4.38 + i*0.62, w: 5.2, h: 0.4, fontFace: BFONT, fontSize: 13.5, color: C.body, valign: "middle", margin: 0 });
  });
  // right: team + stack
  s.addShape(p.shapes.RECTANGLE, { x: 7.2, y: 1.75, w: 5.4, h: 2.55, fill: { color: C.dark }, line: { type: "none" }, shadow: shadow() });
  s.addImage({ data: ic.users, x: 7.5, y: 2.0, w: 0.4, h: 0.4 });
  s.addText("팀 구성 · 역할", { x: 8.05, y: 2.0, w: 4, h: 0.4, fontFace: HFONT, fontSize: 16, color: "FFFFFF", margin: 0 });
  const roles = [["정진명", "PM", "데이터 수집·전처리, 보고서"], ["양은총", "Engineer", "MLP 모델 설계·학습"], ["윤동호", "Analyst", "성능 평가·시각화"]];
  roles.forEach((r, i) => {
    const y = 2.62 + i*0.54;
    s.addText(r[0], { x: 7.5, y, w: 1.4, h: 0.45, fontFace: BFONT, fontSize: 13, bold: true, color: "FFFFFF", valign: "middle", margin: 0 });
    s.addText(r[1], { x: 8.55, y: y+0.04, w: 1.2, h: 0.38, align: "center", valign: "middle", fontFace: BFONT, fontSize: 10, bold: true, color: C.dark, fill: { color: C.cyan }, margin: 0 });
    s.addText(r[2], { x: 9.85, y, w: 2.7, h: 0.45, fontFace: BFONT, fontSize: 11, color: "C9C6E8", valign: "middle", margin: 0 });
  });
  // right bottom: tech stack
  s.addShape(p.shapes.RECTANGLE, { x: 7.2, y: 4.55, w: 5.4, h: 2.1, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
  s.addText("기술 스택", { x: 7.5, y: 4.75, w: 4, h: 0.35, fontFace: HFONT, fontSize: 15, color: C.ink, margin: 0 });
  const stack = ["Python", "PyTorch", "scikit-learn", "kiwipiepy", "Transformers", "BERT", "Colab", "Matplotlib"];
  stack.forEach((t, i) => {
    const col = i % 4, row = Math.floor(i/4);
    chip(s, 7.5 + col*1.27, 5.25 + row*0.62, 1.18, 0.45, i<4 ? C.primary : C.pink, t);
  });
  pageNum(s, 2);

  // ============================================================
  // SLIDE 3 — PIPELINE
  // ============================================================
  s = p.addSlide();
  lightBase(s, "System Architecture", "전체 파이프라인");
  s.addText("원문 텍스트가 5단계를 거쳐 감정 레이블로 변환됩니다.", { x: 0.7, y: 1.55, w: 11, h: 0.4, fontFace: BFONT, fontSize: 14, color: C.muted, margin: 0 });
  const steps = [
    ["01", ic.db, "데이터 수집", "AI Hub 2개 데이터셋\n약 218만 건", C.primary],
    ["02", ic.filter, "전처리", "감정 매핑 · 정제\n클래스 균형 조정", C.primaryD],
    ["03", ic.lang, "형태소·벡터화", "kiwipiepy POS\nTF-IDF 10,000차원", C.cyan],
    ["04", ic.net, "MLP 학습", "PyTorch 신경망\n5감정 분류", C.pink],
    ["05", ic.chart, "성능 평가", "Accuracy · F1\nConfusion Matrix", "8B5CF6"],
  ];
  const cw = 2.28, gap = 0.18, startX = 0.7, topY = 2.4, ch = 3.3;
  steps.forEach((st, i) => {
    const x = startX + i*(cw+gap);
    s.addShape(p.shapes.RECTANGLE, { x, y: topY, w: cw, h: ch, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
    s.addShape(p.shapes.RECTANGLE, { x, y: topY, w: cw, h: 0.14, fill: { color: st[4] } });
    iconBadge(s, x + cw/2 - 0.45, topY + 0.42, 0.9, st[4], st[1], 0.24);
    s.addText(st[0], { x: x+0.15, y: topY+0.2, w: 0.8, h: 0.4, fontFace: HFONT, fontSize: 16, color: C.line, margin: 0 });
    s.addText(st[2], { x: x+0.1, y: topY+1.5, w: cw-0.2, h: 0.5, align: "center", fontFace: HFONT, fontSize: 15, color: C.ink, margin: 0 });
    s.addText(st[3], { x: x+0.1, y: topY+2.05, w: cw-0.2, h: 1.0, align: "center", fontFace: BFONT, fontSize: 11.5, color: C.body, lineSpacingMultiple: 1.1, margin: 0 });
    if (i < steps.length-1) {
      s.addShape(p.shapes.CHEVRON, { x: x + cw + gap/2 - 0.12, y: topY + ch/2 - 0.16, w: 0.22, h: 0.32, fill: { color: C.muted }, line: { type: "none" } });
    }
  });
  // result bar
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 0.7, y: 6.05, w: 11.9, h: 0.85, fill: { color: C.dark }, rectRadius: 0.12, line: { type: "none" } });
  s.addText([
    { text: "출력  ", options: { color: C.cyan, bold: true } },
    { text: "기쁨 · 슬픔 · 분노 · 불안 · 놀람", options: { color: "FFFFFF", bold: true } },
    { text: "   5클래스 감정 확률", options: { color: "C9C6E8" } },
  ], { x: 0.7, y: 6.05, w: 11.9, h: 0.85, align: "center", valign: "middle", fontFace: BFONT, fontSize: 16, margin: 0 });
  pageNum(s, 3);

  // ============================================================
  // SLIDE 4 — DATA COLLECTION
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Step 1 · Data Collection", "데이터 수집");
  // two dataset cards
  const ds = [
    ["134-1", "감정이 태깅된 자유대화 (성인)", "TL/VL · 실내+실외", "약 198만 건", C.primary],
    ["046", "공감형 대화", "기쁨·당황·분노 등 주제별", "약 19만 건", C.pink],
  ];
  ds.forEach((d, i) => {
    const x = 0.7 + i*3.15;
    s.addShape(p.shapes.RECTANGLE, { x, y: 1.75, w: 2.95, h: 2.5, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
    s.addShape(p.shapes.RECTANGLE, { x, y: 1.75, w: 2.95, h: 0.62, fill: { color: d[4] } });
    s.addText("AI Hub · " + d[0], { x: x+0.2, y: 1.75, w: 2.6, h: 0.62, valign: "middle", fontFace: HFONT, fontSize: 14, color: "FFFFFF", margin: 0 });
    s.addText(d[1], { x: x+0.2, y: 2.5, w: 2.6, h: 0.65, fontFace: BFONT, fontSize: 13.5, bold: true, color: C.ink, margin: 0 });
    s.addText(d[2], { x: x+0.2, y: 3.18, w: 2.6, h: 0.4, fontFace: BFONT, fontSize: 11, color: C.muted, margin: 0 });
    s.addText(d[3], { x: x+0.2, y: 3.62, w: 2.6, h: 0.5, fontFace: HFONT, fontSize: 17, color: d[4], margin: 0 });
  });
  s.addText("※ 오디오(wav, TS_/VS_)는 제외하고 텍스트 라벨링 데이터만 사용", { x: 0.7, y: 4.45, w: 6.1, h: 0.4, fontFace: BFONT, fontSize: 11.5, italic: true, color: C.muted, margin: 0 });
  // funnel stats on right
  s.addShape(p.shapes.RECTANGLE, { x: 7.1, y: 1.75, w: 5.5, h: 4.9, fill: { color: C.dark }, line: { type: "none" }, shadow: shadow() });
  s.addText("데이터 규모", { x: 7.45, y: 2.0, w: 4, h: 0.4, fontFace: HFONT, fontSize: 16, color: "FFFFFF", margin: 0 });
  const funnel = [
    ["전체 원본", "2,184,599", "건", C.cyan, 4.7],
    ["균형 조정 후", "518,840", "건  (감정별 103,768)", C.pink, 3.6],
  ];
  funnel.forEach((f, i) => {
    const y = 2.65 + i*1.35;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 7.45, y, w: f[4], h: 1.1, fill: { color: C.dark2 }, rectRadius: 0.1, line: { color: f[3], width: 1 } });
    s.addText(f[0], { x: 7.7, y: y+0.12, w: 4, h: 0.3, fontFace: BFONT, fontSize: 11, color: "C9C6E8", margin: 0 });
    s.addText([{ text: f[1], options: { bold: true, color: "FFFFFF", fontSize: 26 } }, { text: " " + f[2], options: { color: f[3], fontSize: 12 } }], { x: 7.7, y: y+0.42, w: 4.4, h: 0.55, fontFace: HFONT, margin: 0 });
  });
  s.addShape(p.shapes.CHEVRON, { x: 9.3, y: 4.05, w: 0.4, h: 0.32, rotate: 90, fill: { color: C.muted }, line: { type: "none" } });
  // split row
  const split = [["학습", "70%", "363,188"], ["검증", "15%", "77,826"], ["테스트", "15%", "77,826"]];
  split.forEach((sp, i) => {
    const x = 7.45 + i*1.83;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y: 5.5, w: 1.68, h: 0.95, fill: { color: C.primary }, rectRadius: 0.1, line: { type: "none" } });
    s.addText(sp[1], { x, y: 5.58, w: 1.68, h: 0.4, align: "center", fontFace: HFONT, fontSize: 18, color: "FFFFFF", margin: 0 });
    s.addText(sp[0] + " · " + sp[2], { x, y: 6.02, w: 1.68, h: 0.35, align: "center", fontFace: BFONT, fontSize: 10, color: "E5E3F5", margin: 0 });
  });
  pageNum(s, 4);

  // ============================================================
  // SLIDE 5 — LABEL MAPPING & PREPROCESS
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Step 1 · Preprocessing", "감정 레이블 매핑 & 전처리");
  // emotion mapping cards (5)
  const emap = [
    ["기쁨", E.joy, "기쁨 · 사랑스러움", "기쁨"],
    ["슬픔", E.sad, "슬픔 · 상처", "슬픔 · 상처"],
    ["분노", E.anger, "화남", "분노"],
    ["불안", E.anxiety, "두려움", "불안"],
    ["놀람", E.surprise, "놀라움", "당황"],
  ];
  emap.forEach((e, i) => {
    const x = 0.7 + i*2.4;
    s.addShape(p.shapes.RECTANGLE, { x, y: 1.8, w: 2.22, h: 2.35, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
    s.addShape(p.shapes.RECTANGLE, { x, y: 1.8, w: 2.22, h: 0.7, fill: { color: e[1] } });
    s.addText(String(i), { x: x+0.12, y: 1.82, w: 0.6, h: 0.35, fontFace: HFONT, fontSize: 12, color: "FFFFFF", transparency: 40, margin: 0 });
    s.addText(e[0], { x, y: 1.8, w: 2.22, h: 0.7, align: "center", valign: "middle", fontFace: HFONT, fontSize: 20, color: "FFFFFF", margin: 0 });
    s.addText("134-1", { x: x+0.15, y: 2.62, w: 1.9, h: 0.25, fontFace: BFONT, fontSize: 9.5, bold: true, color: C.muted, margin: 0 });
    s.addText(e[2], { x: x+0.15, y: 2.85, w: 1.95, h: 0.5, fontFace: BFONT, fontSize: 12.5, color: C.body, margin: 0 });
    s.addText("046", { x: x+0.15, y: 3.35, w: 1.9, h: 0.25, fontFace: BFONT, fontSize: 9.5, bold: true, color: C.muted, margin: 0 });
    s.addText(e[3], { x: x+0.15, y: 3.58, w: 1.95, h: 0.5, fontFace: BFONT, fontSize: 12.5, color: C.body, margin: 0 });
  });
  s.addText([{ text: "※  ", options: { color: C.pink, bold: true } }, { text: "‘없음 · 중립’ 레이블은 제거", options: {} }], { x: 0.7, y: 4.35, w: 6, h: 0.35, fontFace: BFONT, fontSize: 12, italic: true, color: C.muted, margin: 0 });
  // preprocess steps
  s.addShape(p.shapes.RECTANGLE, { x: 0.7, y: 4.9, w: 11.9, h: 1.95, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
  s.addText("전처리 단계 (preprocess.py)", { x: 1.0, y: 5.05, w: 6, h: 0.4, fontFace: HFONT, fontSize: 14, color: C.ink, margin: 0 });
  const pp = [
    ["정제", "특수문자 제거 · 공백 정규화", C.primary],
    ["감정 매핑", "원본 레이블 → 5클래스 통합", C.cyan],
    ["균형 조정", "감정별 동일 개수 샘플링", C.pink],
    ["분할 저장", "train / valid / test (7:1.5:1.5)", "8B5CF6"],
  ];
  pp.forEach((q, i) => {
    const x = 1.0 + i*2.92;
    s.addShape(p.shapes.OVAL, { x, y: 5.6, w: 0.34, h: 0.34, fill: { color: q[2] }, line: { type: "none" } });
    s.addText(String(i+1), { x, y: 5.6, w: 0.34, h: 0.34, align: "center", valign: "middle", fontFace: HFONT, fontSize: 13, color: "FFFFFF", margin: 0 });
    s.addText(q[0], { x: x+0.45, y: 5.55, w: 2.4, h: 0.4, fontFace: BFONT, fontSize: 13.5, bold: true, color: C.ink, valign: "middle", margin: 0 });
    s.addText(q[1], { x, y: 6.05, w: 2.75, h: 0.7, fontFace: BFONT, fontSize: 11, color: C.body, lineSpacingMultiple: 1.05, margin: 0 });
  });
  pageNum(s, 5);

  // ============================================================
  // SLIDE 6 — TOKENIZE + TF-IDF
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Step 2 · Feature Extraction", "형태소 분석 + TF-IDF 벡터화");
  // left: POS
  s.addShape(p.shapes.RECTANGLE, { x: 0.7, y: 1.8, w: 5.2, h: 4.9, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
  iconBadge(s, 1.0, 2.1, 0.66, C.primary, ic.lang, 0.16);
  s.addText("kiwipiepy 형태소 분석", { x: 1.8, y: 2.18, w: 4, h: 0.5, fontFace: HFONT, fontSize: 15, color: C.ink, valign: "middle", margin: 0 });
  s.addText("KoNLPy가 Python 3.13에서 빌드 실패 → kiwipiepy로 대체. 의미어 중심 5개 품사만 추출.", {
    x: 1.0, y: 2.95, w: 4.6, h: 0.8, fontFace: BFONT, fontSize: 12.5, color: C.body, lineSpacingMultiple: 1.15, margin: 0 });
  const pos = [["NNG", "일반 명사"], ["NNP", "고유 명사"], ["VA", "형용사"], ["VV", "동사"], ["MAG", "일반 부사"]];
  pos.forEach((q, i) => {
    const y = 3.95 + i*0.52;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 1.0, y, w: 1.15, h: 0.42, fill: { color: C.dark }, rectRadius: 0.06, line: { type: "none" } });
    s.addText(q[0], { x: 1.0, y, w: 1.15, h: 0.42, align: "center", valign: "middle", fontFace: "Consolas", fontSize: 13, bold: true, color: C.cyan, margin: 0 });
    s.addText(q[1], { x: 2.3, y, w: 3, h: 0.42, valign: "middle", fontFace: BFONT, fontSize: 13, color: C.body, margin: 0 });
  });
  // right: TF-IDF flow + result
  s.addShape(p.shapes.RECTANGLE, { x: 6.2, y: 1.8, w: 6.4, h: 2.85, fill: { color: C.dark }, line: { type: "none" }, shadow: shadow() });
  s.addText("TF-IDF 벡터화", { x: 6.5, y: 2.05, w: 5, h: 0.4, fontFace: HFONT, fontSize: 15, color: "FFFFFF", margin: 0 });
  s.addText([
    { text: "“오늘 너무 행복해”", options: { color: C.cyan, breakLine: true } },
    { text: "↓  형태소 토큰", options: { color: C.muted, fontSize: 11, breakLine: true } },
    { text: "오늘  행복  하다", options: { color: "FFFFFF", breakLine: true } },
    { text: "↓  TfidfVectorizer (max_features=10,000, min_df=2)", options: { color: C.muted, fontSize: 11, breakLine: true } },
    { text: "[ 0.0, 0.41, 0.0, … , 0.38 ]", options: { color: C.pink } },
  ], { x: 6.5, y: 2.55, w: 5.8, h: 2.0, fontFace: "Consolas", fontSize: 13, lineSpacingMultiple: 1.25, margin: 0 });
  // output dims
  const dims = [["X_train", "363,188 × 10,000"], ["X_valid", "77,826 × 10,000"], ["X_test", "77,826 × 10,000"]];
  dims.forEach((d, i) => {
    const x = 6.2 + i*2.18;
    s.addShape(p.shapes.RECTANGLE, { x, y: 4.95, w: 2.04, h: 1.75, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
    s.addShape(p.shapes.RECTANGLE, { x, y: 4.95, w: 2.04, h: 0.1, fill: { color: C.cyan } });
    s.addText(d[0], { x: x+0.15, y: 5.2, w: 1.8, h: 0.4, fontFace: "Consolas", fontSize: 13, bold: true, color: C.primary, margin: 0 });
    s.addText("희소 행렬", { x: x+0.15, y: 5.62, w: 1.8, h: 0.3, fontFace: BFONT, fontSize: 10, color: C.muted, margin: 0 });
    s.addText(d[1], { x: x+0.15, y: 5.95, w: 1.8, h: 0.6, fontFace: BFONT, fontSize: 11.5, bold: true, color: C.ink, lineSpacingMultiple: 1.0, margin: 0 });
  });
  pageNum(s, 6);

  // ============================================================
  // SLIDE 7 — MLP MODEL
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Step 3 · Model", "PyTorch MLP 모델 학습");
  // left: layer diagram
  s.addText("모델 구조", { x: 0.7, y: 1.7, w: 4, h: 0.4, fontFace: HFONT, fontSize: 15, color: C.ink, margin: 0 });
  const layers = [
    ["Input", "10,000", C.muted, 3.0],
    ["Hidden 1", "256  ·  ReLU + Dropout 0.3", C.primary, 2.4],
    ["Hidden 2", "128  ·  ReLU + Dropout 0.3", C.primary, 2.0],
    ["Hidden 3", "64  ·  ReLU", C.primaryD, 1.7],
    ["Output", "5  ·  Softmax", C.pink, 1.4],
  ];
  layers.forEach((l, i) => {
    const y = 2.2 + i*0.82;
    const lw = l[3];
    const x = 0.7 + (3.5 - lw)/2 + 0.4;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y, w: lw, h: 0.62, fill: { color: l[2] }, rectRadius: 0.08, line: { type: "none" }, shadow: shadow() });
    s.addText([{ text: l[0] + "  ", options: { bold: true, color: "FFFFFF", fontSize: 12.5 } }, { text: l[1], options: { color: "FFFFFF", fontSize: 10 } }], { x: x+0.1, y, w: lw-0.2, h: 0.62, align: "center", valign: "middle", fontFace: BFONT, margin: 0 });
    if (i < layers.length-1) s.addShape(p.shapes.CHEVRON, { x: 0.7+1.95, y: y+0.62, w: 0.3, h: 0.18, rotate: 90, fill: { color: C.line }, line: { type: "none" } });
  });
  // right: training settings
  s.addShape(p.shapes.RECTANGLE, { x: 5.4, y: 1.7, w: 7.2, h: 3.45, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
  iconBadge(s, 5.7, 1.95, 0.6, C.pink, ic.flask, 0.15);
  s.addText("학습 설정", { x: 6.45, y: 2.0, w: 4, h: 0.45, fontFace: HFONT, fontSize: 15, color: C.ink, valign: "middle", margin: 0 });
  const cfg = [
    ["손실 함수", "CrossEntropyLoss"], ["옵티마이저", "Adam (lr = 0.001)"],
    ["배치 크기", "64"], ["최대 에포크", "100"],
    ["Early Stopping", "patience = 10"], ["LR 스케줄", "ReduceLROnPlateau ×0.5"],
  ];
  cfg.forEach((q, i) => {
    const col = i % 2, row = Math.floor(i/2);
    const x = 5.75 + col*3.45, y = 2.7 + row*0.78;
    s.addText(q[0], { x, y, w: 3.3, h: 0.3, fontFace: BFONT, fontSize: 11, bold: true, color: C.pink, margin: 0 });
    s.addText(q[1], { x, y: y+0.3, w: 3.3, h: 0.4, fontFace: BFONT, fontSize: 13.5, color: C.ink, margin: 0 });
  });
  // bottom strip: device note
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 5.4, y: 5.4, w: 7.2, h: 1.3, fill: { color: C.dark }, rectRadius: 0.12, line: { type: "none" } });
  s.addImage({ data: ic.rocket, x: 5.7, y: 5.7, w: 0.5, h: 0.5 });
  s.addText("실행 환경", { x: 6.35, y: 5.6, w: 5, h: 0.35, fontFace: BFONT, fontSize: 12, bold: true, color: C.cyan, margin: 0 });
  s.addText("Mac Apple Silicon은 device='mps'로 GPU 가속 · 대규모 학습은 Colab T4 GPU 권장 · CrossEntropyLoss + Adam 표준 조합", { x: 6.35, y: 5.95, w: 6.0, h: 0.7, fontFace: BFONT, fontSize: 12, color: "E5E3F5", lineSpacingMultiple: 1.1, margin: 0 });
  pageNum(s, 7);

  // ============================================================
  // SLIDE 8 — INITIAL RESULTS / DIAGNOSIS (dark)
  // ============================================================
  s = p.addSlide();
  s.background = { color: C.dark };
  s.addShape(p.shapes.RECTANGLE, { x: 0, y: 0, w: 0.22, h: H, fill: { color: C.pink } });
  s.addText("RESULTS & DIAGNOSIS", { x: 0.7, y: 0.5, w: 9, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: C.pink, charSpacing: 3, margin: 0 });
  s.addText("1차 결과와 문제 진단", { x: 0.7, y: 0.82, w: 11, h: 0.7, fontFace: HFONT, fontSize: 28, color: "FFFFFF", margin: 0 });
  // accuracy journey
  const jrny = [["1차 (발화 단위)", "33", "%", E.anger, "Macro F1 0.31"], ["2차 (중간 청킹)", "48", "%", E.joy, "Macro F1 0.48"], ["목표", "80", "%", E.surprise, "Macro F1 0.75"]];
  jrny.forEach((j, i) => {
    const x = 0.7 + i*2.55;
    s.addShape(p.shapes.RECTANGLE, { x, y: 1.95, w: 2.3, h: 2.45, fill: { color: C.dark2 }, line: { color: j[3], width: 1 }, });
    s.addText(j[0], { x: x+0.15, y: 2.12, w: 2.0, h: 0.55, fontFace: BFONT, fontSize: 11.5, bold: true, color: "C9C6E8", lineSpacingMultiple: 1.0, margin: 0 });
    s.addText([{ text: j[1], options: { fontSize: 50, bold: true, color: j[3] } }, { text: j[2], options: { fontSize: 22, color: j[3] } }], { x: x+0.1, y: 2.7, w: 2.1, h: 1.0, align: "center", fontFace: HFONT, margin: 0 });
    s.addText(j[4], { x: x+0.15, y: 3.9, w: 2.0, h: 0.35, align: "center", fontFace: BFONT, fontSize: 10.5, color: C.muted, margin: 0 });
    if (i < 2) s.addShape(p.shapes.CHEVRON, { x: x+2.32, y: 2.95, w: 0.22, h: 0.4, fill: { color: C.cyan }, line: { type: "none" } });
  });
  // diagnosis cards on right
  const diag = [
    ["텍스트가 너무 짧음", "발화 단위로 쪼개 ‘안돼’, ‘그’ 같은 무의미 텍스트 대량 포함 (중앙값 14자)"],
    ["벡터가 너무 희소", "비0 값 비율 0.027% · 행당 평균 2.7개뿐 → 학습할 정보 부족"],
    ["표현력 한계 (48% 천장)", "1~2 에포크에 최고 도달, 규제를 강화해도 동일 → TF-IDF 정보 상한"],
  ];
  diag.forEach((d, i) => {
    const y = 2.0 + i*1.55;
    s.addShape(p.shapes.RECTANGLE, { x: 8.55, y, w: 4.05, h: 1.35, fill: { color: C.dark2 }, line: { type: "none" } });
    s.addShape(p.shapes.RECTANGLE, { x: 8.55, y, w: 0.1, h: 1.35, fill: { color: C.pink } });
    s.addImage({ data: ic.warnW, x: 8.78, y: y+0.2, w: 0.32, h: 0.32 });
    s.addText(d[0], { x: 9.2, y: y+0.16, w: 3.3, h: 0.4, fontFace: BFONT, fontSize: 13.5, bold: true, color: "FFFFFF", valign: "middle", margin: 0 });
    s.addText(d[1], { x: 8.78, y: y+0.6, w: 3.65, h: 0.7, fontFace: BFONT, fontSize: 11, color: "C9C6E8", lineSpacingMultiple: 1.1, margin: 0 });
  });
  // conclusion bar
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 0.7, y: 4.75, w: 7.55, h: 1.95, fill: { color: C.primary }, rectRadius: 0.12, line: { type: "none" } });
  s.addImage({ data: ic.search, x: 1.0, y: 5.05, w: 0.5, h: 0.5 });
  s.addText("진단 결론", { x: 1.65, y: 5.0, w: 5, h: 0.45, fontFace: HFONT, fontSize: 16, color: "FFFFFF", valign: "middle", margin: 0 });
  s.addText("문제는 과적합이 아니라 입력 표현의 한계다. TF-IDF는 단어 빈도 기반이라 어순·문맥·부정(否定)을 못 잡는다. “안 슬퍼”와 “슬퍼”가 거의 같은 벡터가 되어, 모델 용량을 키워도 ~48~50%가 천장이다.", { x: 1.0, y: 5.55, w: 7.0, h: 1.05, fontFace: BFONT, fontSize: 13, color: "FFFFFF", lineSpacingMultiple: 1.15, margin: 0 });
  pageNum(s, 8);

  // ============================================================
  // SLIDE 9 — IMPROVEMENT OPTIONS
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Improvement Strategy", "성능 개선 방향 — 3가지 선택지");
  const opts = [
    ["A", "사전학습 모델 파인튜닝", C.primary, "★ 80% 목표 시 유일한 현실안", ["KcELECTRA / KoBERT 활용", "형태소·TF-IDF 단계 불필요", "원문 text 그대로 입력", "기대 정확도 80%대"], true],
    ["B", "TF-IDF + MLP 소폭 개선", C.cyan, "MLP 유지 제약 시 (50~53%)", ["n-gram·max_features 확대", "sublinear_tf 적용", "클래스 가중치로 편향 억제", "천장은 비슷, 몇 %p 개선"], false],
    ["C", "데이터 품질 개선", C.pink, "A·B와 병행 가능", ["‘놀람’ 데이터 보강", "구두점(!?~) 보존 검토", "5감정 분리 가능성 점검", "적은 비용, 즉시 적용"], false],
  ];
  opts.forEach((o, i) => {
    const x = 0.7 + i*4.0;
    s.addShape(p.shapes.RECTANGLE, { x, y: 1.8, w: 3.8, h: 4.85, fill: { color: C.card }, line: o[6] ? { color: o[2], width: 2 } : { type: "none" }, shadow: shadow() });
    s.addShape(p.shapes.RECTANGLE, { x, y: 1.8, w: 3.8, h: 0.95, fill: { color: o[2] } });
    s.addShape(p.shapes.OVAL, { x: x+0.25, y: 2.0, w: 0.55, h: 0.55, fill: { color: "FFFFFF" }, line: { type: "none" } });
    s.addText(o[0], { x: x+0.25, y: 2.0, w: 0.55, h: 0.55, align: "center", valign: "middle", fontFace: HFONT, fontSize: 22, color: o[2], margin: 0 });
    s.addText("방법 " + o[0], { x: x+0.95, y: 1.92, w: 2.7, h: 0.35, fontFace: BFONT, fontSize: 11, color: "FFFFFF", margin: 0 });
    s.addText(o[1], { x: x+0.95, y: 2.2, w: 2.75, h: 0.55, fontFace: HFONT, fontSize: 12.5, color: "FFFFFF", lineSpacingMultiple: 0.95, margin: 0 });
    s.addText(o[3], { x: x+0.2, y: 2.95, w: 3.45, h: 0.6, fontFace: BFONT, fontSize: 12, bold: true, italic: true, color: o[2], lineSpacingMultiple: 1.0, margin: 0 });
    o[4].forEach((t, j) => {
      s.addShape(p.shapes.OVAL, { x: x+0.25, y: 3.72 + j*0.65 + 0.06, w: 0.12, h: 0.12, fill: { color: o[2] }, line: { type: "none" } });
      s.addText(t, { x: x+0.5, y: 3.72 + j*0.65, w: 3.15, h: 0.55, fontFace: BFONT, fontSize: 12, color: C.body, valign: "top", margin: 0 });
    });
  });
  pageNum(s, 9);

  // ============================================================
  // SLIDE 10 — FINAL PIVOT: BERT (dark)
  // ============================================================
  s = p.addSlide();
  s.background = { color: C.dark };
  s.addShape(p.shapes.OVAL, { x: 10.2, y: -2.0, w: 6, h: 6, fill: { color: C.primary, transparency: 72 }, line: { type: "none" } });
  s.addText("FINAL DECISION", { x: 0.7, y: 0.5, w: 9, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: C.cyan, charSpacing: 3, margin: 0 });
  s.addText("최종 전환 — BERT 임베딩 + Enhanced MLP", { x: 0.7, y: 0.82, w: 12, h: 0.7, fontFace: HFONT, fontSize: 26, color: "FFFFFF", margin: 0 });
  s.addText("방법 A를 채택. TF-IDF를 버리고 사전학습 한국어 BERT의 문맥 임베딩으로 전환했다.", { x: 0.7, y: 1.62, w: 11.5, h: 0.4, fontFace: BFONT, fontSize: 14, color: "C9C6E8", margin: 0 });
  // pipeline flow
  const bflow = [
    ["원문 텍스트", "BERT 토크나이저\nmax_length=64", C.dark2, ic.term],
    ["KyKim/bert-kor-base", "CLS 임베딩\n768차원 (고정/frozen)", C.primary, ic.robot],
    ["Enhanced MLP", "1024 → 256 → 64 → 6\nLayerNorm + GELU", C.pink, ic.net],
    ["6클래스 확률", "기쁨·당황·분노\n불안·상처·슬픔", C.cyan, ic.chart],
  ];
  bflow.forEach((b, i) => {
    const x = 0.7 + i*3.05;
    s.addShape(p.shapes.RECTANGLE, { x, y: 2.3, w: 2.7, h: 2.5, fill: { color: b[2] }, line: { type: "none" }, shadow: shadow() });
    iconBadge(s, x+0.25, 2.55, 0.66, "0E0B22", b[3], 0.16);
    s.addText(b[0], { x: x+0.2, y: 3.4, w: 2.3, h: 0.6, fontFace: HFONT, fontSize: 13, color: "FFFFFF", lineSpacingMultiple: 0.95, margin: 0 });
    s.addText(b[1], { x: x+0.2, y: 4.0, w: 2.35, h: 0.7, fontFace: BFONT, fontSize: 11, color: "EDECFA", lineSpacingMultiple: 1.05, margin: 0 });
    if (i < 3) s.addShape(p.shapes.CHEVRON, { x: x+2.73, y: 3.35, w: 0.24, h: 0.36, fill: { color: C.cyan }, line: { type: "none" } });
  });
  function y2(v){return v;}
  // bottom key points
  const kp = [["전이학습", "형태소·TF-IDF 완전 제거, 768차원 문맥 표현"], ["6감정 원본", "통합 없이 AI Hub 원본 라벨 그대로 사용"], ["MLP 헤드만 학습", "BERT 본체는 고정, 헤드만 학습 (경량)"]];
  kp.forEach((k, i) => {
    const x = 0.7 + i*4.0;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y: 5.1, w: 3.8, h: 1.55, fill: { color: C.dark2 }, rectRadius: 0.1, line: { type: "none" } });
    s.addText(k[0], { x: x+0.25, y: 5.28, w: 3.4, h: 0.4, fontFace: HFONT, fontSize: 14, color: C.cyan, margin: 0 });
    s.addText(k[1], { x: x+0.25, y: 5.72, w: 3.4, h: 0.85, fontFace: BFONT, fontSize: 12, color: "E5E3F5", lineSpacingMultiple: 1.12, margin: 0 });
  });
  pageNum(s, 10);

  // ============================================================
  // SLIDE 11 — OLD vs FINAL COMPARISON
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Architecture Comparison", "기존 vs 최종 비교");
  const rows = [
    ["입력 표현", "kiwipiepy 형태소 → TF-IDF 10,000", "BERT CLS 임베딩 768차원"],
    ["감정 클래스", "5개 (라벨 통합)", "6개 (원본 라벨)"],
    ["모델", "MLP 256→128→64→5, ReLU", "MLP 1024→256→64→6, LayerNorm+GELU"],
    ["손실 함수", "CrossEntropyLoss", "CrossEntropyLoss (label_smoothing 0.05)"],
    ["옵티마이저", "Adam (lr 0.001)", "AdamW (lr 5e-4, wd 5e-4)"],
    ["스케줄러", "ReduceLROnPlateau", "CosineAnnealingLR"],
    ["추론", "없음 (일괄 평가만)", "predict.py 터미널 실시간 데모"],
  ];
  const tx = 0.7, tw = 11.9, rh = 0.6, ty = 2.1;
  const c0 = 2.6, c1 = 4.55, c2 = tw - c0 - c1;
  // header
  s.addShape(p.shapes.RECTANGLE, { x: tx, y: ty, w: tw, h: 0.62, fill: { color: C.dark } });
  s.addText("항목", { x: tx+0.2, y: ty, w: c0, h: 0.62, valign: "middle", fontFace: BFONT, fontSize: 12.5, bold: true, color: C.muted, margin: 0 });
  s.addText("기존  (TF-IDF + MLP)", { x: tx+c0+0.15, y: ty, w: c1, h: 0.62, valign: "middle", fontFace: BFONT, fontSize: 12.5, bold: true, color: "FFFFFF", margin: 0 });
  s.addText("최종  (BERT + Enhanced MLP)", { x: tx+c0+c1+0.15, y: ty, w: c2, h: 0.62, valign: "middle", fontFace: BFONT, fontSize: 12.5, bold: true, color: C.cyan, margin: 0 });
  rows.forEach((r, i) => {
    const y = ty + 0.62 + i*rh;
    s.addShape(p.shapes.RECTANGLE, { x: tx, y, w: tw, h: rh, fill: { color: i%2 ? "FFFFFF" : "EEECF8" }, line: { type: "none" } });
    s.addText(r[0], { x: tx+0.2, y, w: c0, h: rh, valign: "middle", fontFace: BFONT, fontSize: 12, bold: true, color: C.ink, margin: 0 });
    s.addText(r[1], { x: tx+c0+0.15, y, w: c1, h: rh, valign: "middle", fontFace: BFONT, fontSize: 11.5, color: C.body, margin: 0 });
    s.addText(r[2], { x: tx+c0+c1+0.15, y, w: c2, h: rh, valign: "middle", fontFace: BFONT, fontSize: 11.5, bold: true, color: C.primaryD, margin: 0 });
  });
  // accent right border for final col
  s.addShape(p.shapes.RECTANGLE, { x: tx+c0+c1, y: ty, w: 0.06, h: 0.62 + rows.length*rh, fill: { color: C.cyan } });
  pageNum(s, 11);

  // ============================================================
  // SLIDE 12 — FINAL MODEL STRUCTURE
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Final Model", "최종 모델 구조 & 학습 설정");
  // left: enhanced layers
  s.addText("Enhanced Emotion MLP", { x: 0.7, y: 1.7, w: 5, h: 0.4, fontFace: HFONT, fontSize: 15, color: C.ink, margin: 0 });
  const flayers = [
    ["Input", "BERT 768", C.muted, 3.2],
    ["Linear 1024", "LayerNorm · GELU · Dropout 0.5", C.primary, 3.2],
    ["Linear 256", "LayerNorm · GELU · Dropout 0.4", C.primary, 2.7],
    ["Linear 64", "GELU · Dropout 0.2", C.primaryD, 2.2],
    ["Output 6", "Softmax", C.pink, 1.7],
  ];
  flayers.forEach((l, i) => {
    const y = 2.2 + i*0.84;
    const lw = l[3], x = 0.7 + (5.0 - lw)/2;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y, w: lw, h: 0.64, fill: { color: l[2] }, rectRadius: 0.08, line: { type: "none" }, shadow: shadow() });
    s.addText([{ text: l[0] + "   ", options: { bold: true, color: "FFFFFF", fontSize: 12.5 } }, { text: l[1], options: { color: "FFFFFF", fontSize: 9.5 } }], { x: x+0.1, y, w: lw-0.2, h: 0.64, align: "center", valign: "middle", fontFace: BFONT, margin: 0 });
    if (i < flayers.length-1) s.addShape(p.shapes.CHEVRON, { x: 0.7+2.4, y: y+0.64, w: 0.3, h: 0.2, rotate: 90, fill: { color: C.line }, line: { type: "none" } });
  });
  // right: settings + data
  s.addShape(p.shapes.RECTANGLE, { x: 6.3, y: 1.7, w: 6.3, h: 2.95, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
  s.addText("학습 설정", { x: 6.6, y: 1.9, w: 4, h: 0.4, fontFace: HFONT, fontSize: 14, color: C.ink, margin: 0 });
  const fcfg = [
    ["입력 / 출력", "768차원 / 6클래스"], ["배치 / 에포크", "512 / 500"],
    ["label_smoothing", "0.05"], ["weight_decay", "5e-4"],
    ["Early Stopping", "patience = 15"], ["분할", "8 : 2 (stratified)"],
  ];
  fcfg.forEach((q, i) => {
    const col = i%2, row = Math.floor(i/2);
    const x = 6.6 + col*3.05, y = 2.42 + row*0.72;
    s.addText(q[0], { x, y, w: 2.9, h: 0.28, fontFace: BFONT, fontSize: 10.5, bold: true, color: C.pink, margin: 0 });
    s.addText(q[1], { x, y: y+0.27, w: 2.9, h: 0.35, fontFace: BFONT, fontSize: 13, color: C.ink, margin: 0 });
  });
  // data card
  s.addShape(p.shapes.RECTANGLE, { x: 6.3, y: 4.85, w: 6.3, h: 1.85, fill: { color: C.dark }, line: { type: "none" }, shadow: shadow() });
  iconBadge(s, 6.6, 5.1, 0.55, C.cyan, ic.cube, 0.14);
  s.addText("학습 데이터", { x: 7.3, y: 5.13, w: 4, h: 0.45, fontFace: HFONT, fontSize: 14, color: "FFFFFF", valign: "middle", margin: 0 });
  s.addText([
    { text: "클린 코퍼스 ", options: { color: "E5E3F5" } },
    { text: "약 46,000건+", options: { color: C.cyan, bold: true } },
    { text: "  ·  사전 추출 임베딩 ", options: { color: "E5E3F5" } },
    { text: "train_embeddings.npy", options: { color: "FFFFFF", bold: true } },
  ], { x: 6.6, y: 5.75, w: 5.8, h: 0.4, fontFace: BFONT, fontSize: 12.5, margin: 0 });
  s.addText("데이터 유실 유발 파일·인코딩 크래시 정제 완료 · train/valid 완전 격리", { x: 6.6, y: 6.18, w: 5.8, h: 0.4, fontFace: BFONT, fontSize: 11, italic: true, color: "B9B6D8", margin: 0 });
  pageNum(s, 12);

  // ============================================================
  // SLIDE 13 — INFERENCE DEMO
  // ============================================================
  s = p.addSlide();
  lightBase(s, "Live Inference", "실시간 추론 데모 (predict.py)");
  s.addText("학습된 모델을 BERT와 연결해 터미널에서 문장 → 6감정 확률을 출력합니다.", { x: 0.7, y: 1.55, w: 11, h: 0.4, fontFace: BFONT, fontSize: 14, color: C.muted, margin: 0 });
  // terminal mock
  s.addShape(p.shapes.RECTANGLE, { x: 0.7, y: 2.05, w: 7.0, h: 4.6, fill: { color: "0E0B22" }, line: { type: "none" }, shadow: shadow() });
  s.addShape(p.shapes.RECTANGLE, { x: 0.7, y: 2.05, w: 7.0, h: 0.45, fill: { color: "26224A" } });
  ["EF4444", "F59E0B", "10B981"].forEach((c, i) => s.addShape(p.shapes.OVAL, { x: 0.95+i*0.32, y: 2.18, w: 0.18, h: 0.18, fill: { color: c }, line: { type: "none" } }));
  s.addText("predict.py — emotion inference", { x: 2.1, y: 2.05, w: 5, h: 0.45, valign: "middle", fontFace: "Consolas", fontSize: 11, color: "B9B6D8", margin: 0 });
  s.addText([
    { text: "$ python3 predict.py", options: { color: "10B981", breakLine: true } },
    { text: "문장 입력 (종료=q): 오늘 길에서 옛 친구를 만나서 깜짝 놀랐어", options: { color: "FFFFFF", breakLine: true } },
    { text: "토큰화: 오늘 길 에서 옛 친구 를 만나 서 깜짝 놀랐 어", options: { color: "8B88A8", breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "예측 감정 : 놀람(당황)", options: { color: "06B6D4", bold: true, breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "확률", options: { color: "B9B6D8", breakLine: true } },
  ], { x: 1.0, y: 2.7, w: 6.5, h: 2.2, fontFace: "Consolas", fontSize: 12.5, lineSpacingMultiple: 1.18, margin: 0 });
  const probs = [["당황", 71, E.embarrass], ["기쁨", 12, E.joy], ["불안", 8, E.anxiety], ["슬픔", 5, E.sad], ["분노", 2, E.anger], ["상처", 2, E.hurt]];
  probs.forEach((pr, i) => {
    const y = 4.9 + i*0.27;
    s.addText(pr[0], { x: 1.0, y, w: 0.8, h: 0.25, fontFace: "Consolas", fontSize: 11, color: "E5E3F5", margin: 0 });
    s.addShape(p.shapes.RECTANGLE, { x: 1.9, y: y+0.04, w: 3.8, h: 0.16, fill: { color: "26224A" }, line: { type: "none" } });
    s.addShape(p.shapes.RECTANGLE, { x: 1.9, y: y+0.04, w: 3.8*pr[1]/100, h: 0.16, fill: { color: pr[2] }, line: { type: "none" } });
    s.addText(pr[1] + "%", { x: 5.8, y, w: 1.0, h: 0.25, fontFace: "Consolas", fontSize: 11, bold: true, color: "FFFFFF", margin: 0 });
  });
  // right: flow explanation
  const inf = [
    ["1", "문장 입력", "사용자가 한국어 문장 입력", C.primary],
    ["2", "BERT 임베딩", "토큰화 → CLS 768차원 추출", C.cyan],
    ["3", "MLP 분류", "6클래스 logits 계산", C.pink],
    ["4", "Softmax 출력", "0~100% 확률로 직관적 표시", "8B5CF6"],
  ];
  inf.forEach((q, i) => {
    const y = 2.1 + i*1.18;
    s.addShape(p.shapes.RECTANGLE, { x: 8.0, y, w: 4.6, h: 1.0, fill: { color: C.card }, line: { type: "none" }, shadow: shadow() });
    s.addShape(p.shapes.OVAL, { x: 8.22, y: y+0.28, w: 0.45, h: 0.45, fill: { color: q[3] }, line: { type: "none" } });
    s.addText(q[0], { x: 8.22, y: y+0.28, w: 0.45, h: 0.45, align: "center", valign: "middle", fontFace: HFONT, fontSize: 16, color: "FFFFFF", margin: 0 });
    s.addText(q[1], { x: 8.85, y: y+0.16, w: 3.6, h: 0.4, fontFace: HFONT, fontSize: 14, color: C.ink, margin: 0 });
    s.addText(q[2], { x: 8.85, y: y+0.55, w: 3.6, h: 0.4, fontFace: BFONT, fontSize: 12, color: C.body, margin: 0 });
  });
  pageNum(s, 13);

  // ============================================================
  // SLIDE 14 — CONCLUSION (dark)
  // ============================================================
  s = p.addSlide();
  s.background = { color: C.dark };
  s.addShape(p.shapes.OVAL, { x: -2.0, y: 4.5, w: 6, h: 6, fill: { color: C.primary, transparency: 75 }, line: { type: "none" } });
  s.addShape(p.shapes.OVAL, { x: 10.5, y: -2.5, w: 6, h: 6, fill: { color: C.pink, transparency: 80 }, line: { type: "none" } });
  s.addText("CONCLUSION", { x: 0.7, y: 0.7, w: 9, h: 0.3, fontFace: BFONT, fontSize: 13, bold: true, color: C.cyan, charSpacing: 4, margin: 0 });
  s.addText("결론 & 향후 과제", { x: 0.7, y: 1.05, w: 11, h: 0.8, fontFace: HFONT, fontSize: 32, color: "FFFFFF", margin: 0 });
  // takeaways
  const take = [
    [ic.check, "데이터 파이프라인 완성", "AI Hub 218만 건 → 정제·균형 조정 → 46,000건+ 클린 코퍼스 구축"],
    [ic.check, "한계 진단과 의사결정", "TF-IDF+MLP 48% 천장을 근거와 함께 진단, BERT 전이학습으로 전환"],
    [ic.check, "추론 엔진 완비", "BERT 768차원 + 다중 소프트맥스 확률 출력, 터미널 실시간 데모"],
  ];
  take.forEach((t, i) => {
    const y = 2.25 + i*1.0;
    s.addShape(p.shapes.RECTANGLE, { x: 0.7, y, w: 7.4, h: 0.85, fill: { color: C.dark2 }, line: { type: "none" } });
    s.addImage({ data: t[0], x: 0.95, y: y+0.26, w: 0.34, h: 0.34 });
    s.addText(t[1], { x: 1.45, y: y+0.1, w: 6.5, h: 0.38, fontFace: HFONT, fontSize: 14, color: "FFFFFF", margin: 0 });
    s.addText(t[2], { x: 1.45, y: y+0.46, w: 6.5, h: 0.35, fontFace: BFONT, fontSize: 11.5, color: "C9C6E8", margin: 0 });
  });
  // future work
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 8.35, y: 2.25, w: 4.25, h: 3.6, fill: { color: C.primary }, rectRadius: 0.12, line: { type: "none" } });
  s.addImage({ data: ic.music, x: 8.6, y: 2.5, w: 0.5, h: 0.5 });
  s.addText("향후 과제", { x: 9.2, y: 2.52, w: 3, h: 0.45, fontFace: HFONT, fontSize: 17, color: "FFFFFF", valign: "middle", margin: 0 });
  ["BERT 파인튜닝으로 80% 목표 달성", "동일 test셋 기준 정확도 측정·공정 비교", "임베딩 추출 스크립트 통합", "감정 → 맞춤형 음악 추천 + YouTube API", "React 프론트엔드 연동"].forEach((t, i) => {
    const y = 3.2 + i*0.5;
    s.addShape(p.shapes.OVAL, { x: 8.65, y: y+0.07, w: 0.13, h: 0.13, fill: { color: C.cyan }, line: { type: "none" } });
    s.addText(t, { x: 8.9, y, w: 3.55, h: 0.45, fontFace: BFONT, fontSize: 12, color: "FFFFFF", valign: "top", margin: 0 });
  });
  s.addText("감사합니다  ·  3조  정진명 · 양은총 · 윤동호", { x: 0.7, y: 6.6, w: 11.9, h: 0.5, align: "center", fontFace: HFONT, fontSize: 16, color: "FFFFFF", margin: 0 });

  await p.writeFile({ fileName: "한국어_감정분석_3조.pptx" });
  console.log("done");
})();
