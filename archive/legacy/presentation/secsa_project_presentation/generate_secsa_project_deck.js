"use strict";

const fs = require("fs");
const path = require("path");
const PptxGenJS = require("pptxgenjs");
const { autoFontSize, calcTextBox } = require("./text_fallback");
const {
  warnIfSlideHasOverlaps,
  warnIfSlideElementsOutOfBounds,
} = require("./layout");
const { safeOuterShadow } = require("./util");

const pptx = new PptxGenJS();
pptx.layout = "LAYOUT_WIDE";
pptx.author = "Codex";
pptx.company = "SECSA";
pptx.subject = "SECSA project presentation";
pptx.title = "SECSA 项目讲解";
pptx.lang = "zh-CN";
pptx.theme = {
  headFontFace: "Avenir Next",
  bodyFontFace: "PingFang SC",
  lang: "zh-CN",
};
pptx.defineSlideMaster({
  title: "SECSA_MASTER",
  background: { color: "F6F0E8" },
  objects: [],
});

const REPO_ROOT = path.resolve(__dirname, "..", "..");
const OUTPUT_PPTX = path.join(__dirname, "SECSA_Project_Presentation.pptx");

const COLORS = {
  bg: "F6F0E8",
  paper: "FFFDFC",
  ink: "17324D",
  inkSoft: "5E7083",
  line: "D6CFC4",
  teal: "2A9D8F",
  tealSoft: "D7F0EC",
  coral: "E76F51",
  coralSoft: "F8DDD5",
  gold: "E9C46A",
  goldSoft: "F7ECD1",
  navy: "17324D",
  navySoft: "E2E9EF",
  mint: "A7D7CC",
  plum: "7C5C4C",
  white: "FFFFFF",
};

const FONTS = {
  title: "Avenir Next",
  body: "PingFang SC",
  mono: "Menlo",
};

const SLIDE = {
  w: 13.333,
  h: 7.5,
};

function readJson(relativePath) {
  return JSON.parse(
    fs.readFileSync(path.join(REPO_ROOT, relativePath), "utf8")
  );
}

function readJsonIfExists(relativePath) {
  const fullPath = path.join(REPO_ROOT, relativePath);
  if (!fs.existsSync(fullPath)) return null;
  return JSON.parse(fs.readFileSync(fullPath, "utf8"));
}

function collectGraphStats(relativePath) {
  const graph = readJson(relativePath);
  const layers = { L0: 0, L1: 0, L2: 0, L3: 0 };
  for (const node of graph.nodes || []) {
    const layer = node.layer || (node.attributes && node.attributes.layer);
    if (layers[layer] !== undefined) layers[layer] += 1;
  }
  return {
    nodes: (graph.nodes || []).length,
    links: (graph.links || []).length,
    layers,
  };
}

function collectTraceStats() {
  const trace = readJsonIfExists("debug_output_q1_fix/problem_1_trace.json");
  const evaluation = readJsonIfExists("debug_output_q1/problem_1_evaluation.json");
  if (!trace || !evaluation) {
    return {
      problemId: "N/A",
      selectedConcepts: 0,
      subGoals: 0,
      steps: 0,
      slips: 0,
      shifts: 0,
      finalAnswer: "历史调试样例已移除",
      errorType: "N/A",
      errorStepIndex: null,
    };
  }
  return {
    problemId: trace.problem_id,
    selectedConcepts: (trace.selected_concepts || []).length,
    subGoals: (trace.sub_goal_routing || []).length,
    steps: (trace.execution_steps || []).length,
    slips: (trace.slips_occurred || []).length,
    shifts: (trace.strategic_shifts || []).length,
    finalAnswer: trace.final_answer,
    errorType: evaluation.error_type,
    errorStepIndex: evaluation.error_step_index,
  };
}

const graphStats = collectGraphStats("secsa_student_evidence_graph.json");
const trainGraphStats = collectGraphStats("secsa_train_graph.json");
const traceStats = collectTraceStats();

function addBackground(slide, dark = false) {
  const bg = dark ? COLORS.navy : COLORS.bg;
  slide.background = { color: bg };
  slide.addShape(pptx.ShapeType.rect, {
    x: 0,
    y: 0,
    w: SLIDE.w,
    h: SLIDE.h,
    line: { color: bg, transparency: 100 },
    fill: { color: bg },
  });
  if (dark) {
    slide.addShape(pptx.ShapeType.ellipse, {
      x: 10.75,
      y: 0.08,
      w: 2.15,
      h: 1.62,
      line: { color: COLORS.teal, transparency: 100 },
      fill: { color: COLORS.teal, transparency: 80 },
    });
    slide.addShape(pptx.ShapeType.ellipse, {
      x: 0.12,
      y: 5.85,
      w: 1.95,
      h: 1.35,
      line: { color: COLORS.coral, transparency: 100 },
      fill: { color: COLORS.coral, transparency: 84 },
    });
  } else {
    slide.addShape(pptx.ShapeType.ellipse, {
      x: 11.05,
      y: 0.1,
      w: 1.7,
      h: 1.45,
      line: { color: COLORS.gold, transparency: 100 },
      fill: { color: COLORS.gold, transparency: 82 },
    });
    slide.addShape(pptx.ShapeType.ellipse, {
      x: 0.12,
      y: 5.95,
      w: 1.6,
      h: 1.1,
      line: { color: COLORS.teal, transparency: 100 },
      fill: { color: COLORS.teal, transparency: 86 },
    });
  }
}

function addFooter(slide, pageNo, dark = false) {
  slide.addText(`SECSA 项目讲解  |  ${String(pageNo).padStart(2, "0")}`, {
    x: 0.6,
    y: 6.98,
    w: 3.5,
    h: 0.18,
    fontFace: FONTS.title,
    fontSize: 8,
    color: dark ? "D9E6EF" : COLORS.inkSoft,
    margin: 0,
    align: "left",
  });
}

function addSectionLabel(slide, text, x, y, dark = false) {
  slide.addText(text, {
    x,
    y,
    w: 2.2,
    h: 0.22,
    fontFace: FONTS.title,
    fontSize: 9,
    bold: true,
    color: dark ? COLORS.gold : COLORS.coral,
    margin: 0,
    charSpace: 0.7,
  });
}

function addTitle(slide, title, subtitle, opts = {}) {
  const dark = opts.dark === true;
  const titleBox = autoFontSize(title, FONTS.title, {
    x: opts.x ?? 0.7,
    y: opts.y ?? 0.78,
    w: opts.w ?? 6.5,
    h: opts.h ?? 0.95,
    fontSize: 27,
    minFontSize: 22,
    maxFontSize: 30,
    bold: true,
    margin: 0,
  });
  slide.addText(title, {
    ...titleBox,
    fontFace: FONTS.title,
    color: dark ? COLORS.white : COLORS.ink,
    margin: 0,
    valign: "mid",
  });
  if (subtitle) {
    const subtitleBox = calcTextBox(12.5, {
      text: subtitle,
      w: opts.subtitleW ?? 7.1,
      fontFace: FONTS.body,
      margin: 0,
      padding: 0,
      leading: 1.22,
    });
    slide.addText(subtitle, {
      x: opts.x ?? 0.7,
      y: (opts.y ?? 0.78) + titleBox.h + 0.02,
      w: opts.subtitleW ?? 7.1,
      h: Math.min(subtitleBox.h + 0.02, 0.36),
      fontFace: FONTS.body,
      fontSize: 12.5,
      color: dark ? "DCE7EF" : COLORS.inkSoft,
      margin: 0,
      valign: "top",
      breakLine: false,
    });
  }
}

function addPanel(slide, x, y, w, h, opts = {}) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x,
    y,
    w,
    h,
    rectRadius: 0.08,
    line: { color: opts.line || COLORS.line, width: 1.2 },
    fill: { color: opts.fill || COLORS.paper },
    shadow: safeOuterShadow("6E6150", 0.12, 45, 1.5, 1),
  });
}

function addMetricCard(slide, x, y, w, h, value, label, tone) {
  const toneMap = {
    teal: { fill: COLORS.tealSoft, accent: COLORS.teal },
    coral: { fill: COLORS.coralSoft, accent: COLORS.coral },
    gold: { fill: COLORS.goldSoft, accent: COLORS.gold },
    navy: { fill: COLORS.navySoft, accent: COLORS.navy },
  };
  const colors = toneMap[tone] || toneMap.navy;
  const compact = h < 0.95;
  const valueFontSize = compact ? 16 : h < 1.08 ? 18 : 24;
  const labelFontSize = compact ? 8.2 : 10;
  addPanel(slide, x, y, w, h, { fill: colors.fill, line: colors.accent });
  slide.addText(String(value), {
    x: x + 0.18,
    y: y + (compact ? 0.13 : 0.16),
    w: w - 0.36,
    h: compact ? 0.25 : 0.34,
    fontFace: FONTS.title,
    fontSize: valueFontSize,
    bold: true,
    color: COLORS.ink,
    margin: 0,
    align: "center",
  });
  slide.addText(label, {
    x: x + 0.18,
    y: y + h - (compact ? 0.18 : 0.22),
    w: w - 0.36,
    h: 0.14,
    fontFace: FONTS.body,
    fontSize: labelFontSize,
    color: COLORS.inkSoft,
    margin: 0,
    align: "center",
  });
}

function addBulletList(slide, items, opts = {}) {
  const x = opts.x ?? 0.9;
  let y = opts.y ?? 1.8;
  const w = opts.w ?? 5.2;
  const fontSize = opts.fontSize ?? 15;
  const color = opts.color || COLORS.ink;
  const gap = opts.gap ?? 0.12;
  for (const item of items) {
    const box = calcTextBox(fontSize, {
      text: item,
      w: w - 0.2,
      fontFace: FONTS.body,
      margin: 0,
      padding: 0.02,
      leading: 1.24,
    });
    slide.addText(item, {
      x,
      y,
      w,
      h: box.h + 0.04,
      fontFace: FONTS.body,
      fontSize,
      color,
      margin: 0,
      paraSpaceAfterPt: 0,
      bullet: { indent: 14 },
      valign: "top",
    });
    y += box.h + gap;
  }
}

function addPill(slide, x, y, text, fill, color) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x,
    y,
    w: 1.45,
    h: 0.34,
    rectRadius: 0.07,
    line: { color: fill, transparency: 100 },
    fill: { color: fill },
  });
  slide.addText(text, {
    x: x + 0.08,
    y: y + 0.08,
    w: 1.29,
    h: 0.16,
    fontFace: FONTS.title,
    fontSize: 8.5,
    bold: true,
    color,
    margin: 0,
    align: "center",
  });
}

function addMiniBarChart(slide, x, y, w, h, title, rows) {
  addPanel(slide, x, y, w, h, { fill: COLORS.paper, line: COLORS.line });
  slide.addText(title, {
    x: x + 0.2,
    y: y + 0.16,
    w: w - 0.4,
    h: 0.18,
    fontFace: FONTS.title,
    fontSize: 11.2,
    bold: true,
    color: COLORS.ink,
    margin: 0,
  });
  const maxValue = Math.max(...rows.map((row) => row.value));
  let rowY = y + 0.58;
  for (const row of rows) {
    const barX = x + 1.08;
    const barW = ((w - 1.8) * row.value) / maxValue;
    slide.addText(row.label, {
      x: x + 0.2,
      y: rowY + 0.08,
      w: 0.7,
      h: 0.16,
      fontFace: FONTS.title,
      fontSize: 9.5,
      bold: true,
      color: COLORS.ink,
      margin: 0,
    });
    slide.addShape(pptx.ShapeType.roundRect, {
      x: barX,
      y: rowY,
      w: w - 1.7,
      h: 0.28,
      rectRadius: 0.03,
      line: { color: COLORS.navySoft, transparency: 100 },
      fill: { color: COLORS.navySoft },
    });
    slide.addShape(pptx.ShapeType.roundRect, {
      x: barX,
      y: rowY,
      w: barW,
      h: 0.28,
      rectRadius: 0.03,
      line: { color: row.color, transparency: 100 },
      fill: { color: row.color },
    });
    slide.addText(String(row.value), {
      x: x + w - 0.55,
      y: rowY + 0.07,
      w: 0.35,
      h: 0.15,
      fontFace: FONTS.title,
      fontSize: 9.5,
      bold: true,
      color: COLORS.ink,
      margin: 0,
      align: "right",
    });
    rowY += 0.54;
  }
}

function addArrow(slide, x, y, w, h, color, rotation = 0) {
  slide.addShape(pptx.ShapeType.chevron, {
    x,
    y,
    w,
    h,
    rotate: rotation,
    line: { color, transparency: 100 },
    fill: { color },
  });
}

function finalizeSlide(slide) {
  if (process.env.SECSA_DEBUG_OVERLAPS === "1") {
    warnIfSlideHasOverlaps(slide, pptx, {
      muteContainment: true,
      ignoreLines: true,
    });
  }
  warnIfSlideElementsOutOfBounds(slide, pptx);
}

function makeCoverSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, true);
  addSectionLabel(slide, "PROJECT OVERVIEW", 0.7, 0.52, true);
  addTitle(
    slide,
    "SECSA: 自我演进认知学生代理",
    "一个具有人类认知局限、可通过反馈持续演化的物理问题求解 AI 系统",
    { dark: true, w: 6.1, subtitleW: 5.7 }
  );

  slide.addText("Self-Evolving Cognitive Student Agent", {
    x: 0.72,
    y: 2.35,
    w: 4.8,
    h: 0.3,
    fontFace: FONTS.title,
    fontSize: 14,
    italic: true,
    color: "DDE6EC",
    margin: 0,
  });

  slide.addText("汇报人：Zhaoziming", {
    x: 0.72,
    y: 6.18,
    w: 2.5,
    h: 0.22,
    fontFace: FONTS.body,
    fontSize: 10.5,
    color: "D4DEE7",
    margin: 0,
  });
  slide.addText("时间：2026.03", {
    x: 0.72,
    y: 6.46,
    w: 2.2,
    h: 0.22,
    fontFace: FONTS.body,
    fontSize: 10.5,
    color: "D4DEE7",
    margin: 0,
  });

  const cx = 9.45;
  const cy = 3.65;
  const cardW = 1.95;
  const cardH = 0.78;
  const nodes = [
    {
      x: cx - 0.45,
      y: cy - 1.8,
      label: "题目输入",
      fill: "254A67",
    },
    {
      x: cx + 1.82,
      y: cy - 0.28,
      label: "推理轨迹",
      fill: "2A9D8F",
    },
    {
      x: cx - 0.45,
      y: cy + 1.58,
      label: "外部评估",
      fill: "E76F51",
    },
    {
      x: cx - 3.35,
      y: cy - 0.28,
      label: "结构演化",
      fill: "E9C46A",
    },
  ];
  for (const node of nodes) {
    slide.addShape(pptx.ShapeType.roundRect, {
      x: node.x,
      y: node.y,
      w: cardW,
      h: cardH,
      rectRadius: 0.08,
      line: { color: node.fill, transparency: 100 },
      fill: { color: node.fill },
      shadow: safeOuterShadow("081321", 0.18, 45, 2, 1),
    });
    slide.addText(node.label, {
      x: node.x + 0.15,
      y: node.y + 0.29,
      w: cardW - 0.3,
      h: 0.22,
      fontFace: FONTS.body,
      fontSize: 13,
      bold: true,
      color: COLORS.white,
      margin: 0,
      align: "center",
    });
  }
  addArrow(slide, 9.25, 2.32, 0.34, 0.2, "D9E6EF");
  addArrow(slide, 11.15, 3.84, 0.34, 0.2, "D9E6EF", 90);
  addArrow(slide, 9.25, 5.18, 0.34, 0.2, "D9E6EF", 180);
  addArrow(slide, 7.38, 3.84, 0.34, 0.2, "D9E6EF", 270);
  slide.addText("像学生一样解题、犯错、反思并成长", {
    x: 7.55,
    y: 2.92,
    w: 4.0,
    h: 0.34,
    fontFace: FONTS.body,
    fontSize: 13.2,
    bold: true,
    color: COLORS.white,
    margin: 0,
    align: "center",
    valign: "mid",
  });
  addFooter(slide, 1, true);
  finalizeSlide(slide);
}

function makeMotivationSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "WHY NOW", 0.7, 0.5, false);
  addTitle(
    slide,
    "为什么要做“像学生一样”的 AI？",
    "教育场景里，我们关心的不只是对错，还关心系统为什么会做错、怎样逐渐学会。",
    { w: 7.2, subtitleW: 7.0 }
  );

  addPanel(slide, 0.72, 1.95, 5.8, 4.35, {
    fill: "FFF8F3",
    line: COLORS.coral,
  });
  addPanel(slide, 6.8, 1.95, 5.8, 4.35, {
    fill: "F7FBFA",
    line: COLORS.teal,
  });
  addPill(slide, 1.0, 2.18, "传统解题模型", COLORS.coral, COLORS.white);
  addPill(slide, 7.08, 2.18, "SECSA 学生代理", COLORS.teal, COLORS.white);

  addBulletList(
    slide,
    [
      "更像专家系统或直接答案生成器",
      "重视最终正确率，不强调中间认知过程",
      "难以解释误解、遗忘与策略切换",
      "无法自然回写为“学生画像”",
    ],
    { x: 1.02, y: 2.82, w: 4.95, fontSize: 14.2, bulletColor: COLORS.coral }
  );
  addBulletList(
    slide,
    [
      "显式输出概念识别、战略选择和执行轨迹",
      "允许误解、滑坡、回溯与工作记忆过载",
      "把错误定位与反馈纳入闭环学习",
      "更适合教育分析、诊断与研究型实验",
    ],
    { x: 7.1, y: 2.82, w: 4.95, fontSize: 14.2, bulletColor: COLORS.teal }
  );

  addArrow(slide, 5.95, 3.72, 1.0, 0.42, COLORS.gold);
  slide.addText("从“求解器”走向“认知学生代理”", {
    x: 4.4,
    y: 5.65,
    w: 4.6,
    h: 0.36,
    fontFace: FONTS.title,
    fontSize: 13,
    bold: true,
    color: COLORS.ink,
    margin: 0,
    align: "center",
  });

  addFooter(slide, 2);
  finalizeSlide(slide);
}

function makeFormalSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "FORMALISM", 0.7, 0.5, false);
  addTitle(
    slide,
    "SECSA 的核心思想",
    "把一次解题视为随时间更新的认知系统，而不是静态的一次性答案生成。",
    { w: 6.7, subtitleW: 6.8 }
  );

  addPanel(slide, 0.72, 2.0, 4.05, 3.95, { fill: COLORS.paper, line: COLORS.navy });
  slide.addText("系统状态由四个部分共同定义", {
    x: 1.03,
    y: 2.28,
    w: 3.1,
    h: 0.24,
    fontFace: FONTS.body,
    fontSize: 11.5,
    color: COLORS.inkSoft,
    margin: 0,
  });
  slide.addText("Π_t = (G_t, M_t, P, Ψ)", {
    x: 1.02,
    y: 2.73,
    w: 3.35,
    h: 0.34,
    fontFace: FONTS.title,
    fontSize: 21,
    bold: true,
    color: COLORS.coral,
    margin: 0,
    align: "center",
  });

  const cards = [
    ["G_t", "Knowledge Graph", "陈述性与程序性知识的四层图谱", COLORS.coralSoft, COLORS.coral],
    ["M_t", "Cognitive State", "节点掌握度与边摩擦组成的认知状态", COLORS.tealSoft, COLORS.teal],
    ["P", "Perception & Actuation", "基于 LLM 的感知、理解与自然语言生成", COLORS.goldSoft, COLORS.plum],
    ["Ψ", "Evolution Function", "把一次交互后的反馈回写为下一时刻系统", COLORS.navySoft, COLORS.navy],
  ];
  let cy = 2.0;
  for (const [symbol, en, zh, fill, accent] of cards) {
    addPanel(slide, 5.2, cy, 7.38, 0.88, { fill, line: accent });
    slide.addText(symbol, {
      x: 5.45,
      y: cy + 0.19,
      w: 0.55,
      h: 0.28,
      fontFace: FONTS.title,
      fontSize: 22,
      bold: true,
      color: COLORS.ink,
      margin: 0,
      align: "center",
    });
    slide.addText(en, {
      x: 6.2,
      y: cy + 0.16,
      w: 2.5,
      h: 0.2,
      fontFace: FONTS.title,
      fontSize: 11.5,
      bold: true,
      color: COLORS.ink,
      margin: 0,
    });
    slide.addText(zh, {
      x: 6.2,
      y: cy + 0.42,
      w: 5.8,
      h: 0.18,
      fontFace: FONTS.body,
      fontSize: 10.3,
      color: COLORS.inkSoft,
      margin: 0,
    });
    cy += 0.98;
  }

  addFooter(slide, 3);
  finalizeSlide(slide);
}

function makeGraphSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "KNOWLEDGE GRAPH", 0.7, 0.5, false);
  addTitle(
    slide,
    "四层双极性异构知识图谱",
    "SECSA 不只编码“正确知识”，也显式编码误解战略、陷阱规则和上下文摩擦。",
    { w: 6.6, subtitleW: 7.2 }
  );

  const layers = [
    ["L0", "题目层", `${graphStats.layers.L0} 个节点`, COLORS.navy, 1.95],
    ["L1", "概念层", `${graphStats.layers.L1} 个节点`, COLORS.teal, 2.98],
    ["L2", "战略层 (S+/S-)", `${graphStats.layers.L2} 个节点`, COLORS.coral, 4.01],
    ["L3", "规则层 (R+/Trap)", `${graphStats.layers.L3} 个节点`, COLORS.gold, 5.04],
  ];
  for (const [tag, label, stat, fill, y] of layers) {
    slide.addShape(pptx.ShapeType.roundRect, {
      x: 1.05,
      y,
      w: 4.5,
      h: 0.72,
      rectRadius: 0.06,
      line: { color: fill, transparency: 100 },
      fill: { color: fill },
    });
    slide.addText(tag, {
      x: 1.22,
      y: y + 0.16,
      w: 0.6,
      h: 0.22,
      fontFace: FONTS.title,
      fontSize: 18,
      bold: true,
      color: COLORS.white,
      margin: 0,
      align: "center",
    });
    slide.addText(label, {
      x: 1.98,
      y: y + 0.14,
      w: 2.15,
      h: 0.18,
      fontFace: FONTS.body,
      fontSize: 13,
      bold: true,
      color: COLORS.white,
      margin: 0,
    });
    slide.addText(stat, {
      x: 3.95,
      y: y + 0.18,
      w: 1.3,
      h: 0.16,
      fontFace: FONTS.title,
      fontSize: 10,
      color: COLORS.white,
      margin: 0,
      align: "right",
    });
  }
  slide.addText("INVOLVES", {
    x: 5.83,
    y: 2.18,
    w: 0.8,
    h: 0.16,
    fontFace: FONTS.title,
    fontSize: 8.5,
    bold: true,
    color: COLORS.inkSoft,
    rotate: 90,
    margin: 0,
  });
  slide.addText("ENABLES / HAS_MISCONCEPTION", {
    x: 5.68,
    y: 3.12,
    w: 1.25,
    h: 0.16,
    fontFace: FONTS.title,
    fontSize: 7.6,
    bold: true,
    color: COLORS.inkSoft,
    rotate: 90,
    margin: 0,
  });
  slide.addText("USES_SKILL (μ_friction)", {
    x: 5.83,
    y: 4.2,
    w: 0.9,
    h: 0.16,
    fontFace: FONTS.title,
    fontSize: 7.8,
    bold: true,
    color: COLORS.inkSoft,
    rotate: 90,
    margin: 0,
  });
  slide.addShape(pptx.ShapeType.chevron, {
    x: 5.1,
    y: 2.58,
    w: 0.32,
    h: 3.0,
    rotate: 90,
    line: { color: COLORS.line, transparency: 100 },
    fill: { color: COLORS.line },
  });

  addPanel(slide, 7.0, 1.95, 5.6, 4.25, { fill: COLORS.paper, line: COLORS.line });
  addMetricCard(slide, 7.3, 2.2, 1.55, 1.0, graphStats.nodes, "当前图谱节点", "navy");
  addMetricCard(slide, 8.98, 2.2, 1.55, 1.0, graphStats.links, "当前图谱连边", "teal");
  addMetricCard(slide, 10.66, 2.2, 1.55, 1.0, trainGraphStats.nodes, "训练图谱节点", "gold");

  addBulletList(
    slide,
    [
      "L3 采用全局单例模式，同一技能只在全图保留一次",
      "L2 → L3 边携带 μ_friction，刻画上下文摩擦和易错性",
      "图里同时存在正向战略与误解战略，支持竞争式选择",
      "不仅能做题，更能解释“为什么错在这里”",
    ],
    {
      x: 7.3,
      y: 3.5,
      w: 4.8,
      fontSize: 12.5,
      bulletColor: COLORS.teal,
    }
  );

  addFooter(slide, 4);
  finalizeSlide(slide);
}

function makeBuilderSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "BUILD PIPELINE", 0.7, 0.5, false);
  addTitle(
    slide,
    "从数据到图谱：四阶段自动构建",
    "把离散的做题记录转成可计算、可复用、可更新的认知结构。",
    { w: 7.0, subtitleW: 6.8 }
  );

  const steps = [
    ["I", "概念涌现", "Agglomerative Clustering + LLM 命名", COLORS.navySoft, COLORS.navy],
    ["II", "战略挖掘", "S+ 解析抽象化，S- 误解诊断或留空", COLORS.tealSoft, COLORS.teal],
    ["III", "规则爆炸", "CoT 分解 + 语义去重 + 实体链接", COLORS.coralSoft, COLORS.coral],
    ["IV", "概率初始化", "P_init = P_base × (1 - μ_friction)", COLORS.goldSoft, COLORS.plum],
  ];
  let x = 0.95;
  for (let i = 0; i < steps.length; i += 1) {
    const [id, title, body, fill, accent] = steps[i];
    addPanel(slide, x, 2.35, 2.7, 2.55, { fill, line: accent });
    slide.addText(id, {
      x: x + 0.18,
      y: 2.58,
      w: 0.45,
      h: 0.28,
      fontFace: FONTS.title,
      fontSize: 24,
      bold: true,
      color: accent,
      margin: 0,
    });
    slide.addText(title, {
      x: x + 0.7,
      y: 2.64,
      w: 1.65,
      h: 0.2,
      fontFace: FONTS.body,
      fontSize: 13,
      bold: true,
      color: COLORS.ink,
      margin: 0,
    });
    slide.addText(body, {
      x: x + 0.18,
      y: 3.15,
      w: 2.28,
      h: 1.15,
      fontFace: FONTS.body,
      fontSize: 11.2,
      color: COLORS.inkSoft,
      margin: 0,
      valign: "top",
    });
    if (i < steps.length - 1) {
      addArrow(slide, x + 2.82, 3.33, 0.52, 0.3, COLORS.line);
    }
    x += 3.03;
  }

  slide.addText("输入：physics_data.json", {
    x: 1.04,
    y: 5.45,
    w: 2.35,
    h: 0.18,
    fontFace: FONTS.title,
    fontSize: 10,
    bold: true,
    color: COLORS.ink,
    margin: 0,
  });
  slide.addText("输出：secsa_student_evidence_graph.json", {
    x: 8.92,
    y: 5.45,
    w: 3.15,
    h: 0.18,
    fontFace: FONTS.title,
    fontSize: 10,
    bold: true,
    color: COLORS.ink,
    margin: 0,
    align: "right",
  });
  slide.addShape(pptx.ShapeType.line, {
    x: 2.92,
    y: 5.55,
    w: 5.95,
    h: 0,
    line: { color: COLORS.inkSoft, width: 1.2, beginArrowType: "none", endArrowType: "triangle" },
  });

  addFooter(slide, 5);
  finalizeSlide(slide);
}

function makeReasoningSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "REASONING ENGINE", 0.7, 0.5, false);
  addTitle(
    slide,
    "Controller + Executor 的双层推理",
    "宏观规划和微观执行分层协作，使“选路”和“做题”成为两个不同层级的认知过程。",
    { w: 7.1, subtitleW: 7.1 }
  );

  addPanel(slide, 0.82, 1.98, 5.7, 4.75, { fill: "FFF8F3", line: COLORS.coral });
  addPanel(slide, 6.82, 1.98, 5.7, 4.75, { fill: "F7FBFA", line: COLORS.teal });
  addPill(slide, 1.05, 2.2, "Controller", COLORS.coral, COLORS.white);
  addPill(slide, 7.05, 2.2, "Executor", COLORS.teal, COLORS.white);

  addBulletList(
    slide,
    [
      "识别题目涉及的核心概念，并计算相似度",
      "检索相似成功案例，附加熟悉度加成 β = 0.35",
      "评估战略吸引力，支持最多 3 条战略串联",
      "把复杂跨域题拆成可执行的子目标路由",
    ],
    { x: 1.15, y: 2.85, w: 4.9, fontSize: 12.8, bulletColor: COLORS.coral }
  );

  addBulletList(
    slide,
    [
      "按 L3 规则序列逐步执行并维护 Working Memory",
      "在执行过程中做元认知监控、滑坡和回溯决策",
      "优先使用 local_formula 做本地计算，减少 API 成本",
      "最终答案只依赖 Working Memory，而不靠 LLM 直觉补全",
    ],
    { x: 7.15, y: 2.85, w: 4.9, fontSize: 12.8, bulletColor: COLORS.teal }
  );

  slide.addShape(pptx.ShapeType.chevron, {
    x: 5.96,
    y: 4.0,
    w: 0.72,
    h: 0.45,
    line: { color: COLORS.gold, transparency: 100 },
    fill: { color: COLORS.gold },
  });
  slide.addText("规划结果\n进入执行", {
    x: 5.65,
    y: 4.55,
    w: 1.26,
    h: 0.52,
    fontFace: FONTS.body,
    fontSize: 9.6,
    bold: true,
    color: COLORS.inkSoft,
    margin: 0,
    align: "center",
  });

  addMetricCard(slide, 2.0, 5.75, 1.45, 0.78, "β=0.35", "熟悉度加成", "gold");
  addMetricCard(slide, 4.0, 5.75, 1.45, 0.78, "≤3", "战略串联数", "coral");
  addMetricCard(slide, 8.0, 5.75, 1.45, 0.78, "5", "工作记忆组块", "navy");
  addMetricCard(slide, 10.0, 5.75, 1.45, 0.78, "2", "最大回溯次数", "teal");

  addFooter(slide, 6);
  finalizeSlide(slide);
}

function makeCognitionSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "COGNITIVE REALISM", 0.7, 0.5, false);
  addTitle(
    slide,
    "SECSA 如何模拟“像学生一样犯错”",
    "错误不是随机噪声，而是由掌握度、摩擦、工作记忆负载和元认知偏移共同诱发。",
    { w: 7.2, subtitleW: 7.25 }
  );

  addMetricCard(slide, 0.82, 2.0, 2.2, 1.18, "5 组块", "工作记忆容量", "navy");
  addMetricCard(slide, 3.18, 2.0, 2.2, 1.18, "0.15", "每步衰减率", "teal");
  addMetricCard(slide, 5.54, 2.0, 2.2, 1.18, "0.08", "基础偏离概率", "coral");
  addMetricCard(slide, 7.9, 2.0, 2.2, 1.18, "0.30", "模糊回忆概率", "gold");
  addMetricCard(slide, 10.26, 2.0, 2.2, 1.18, "0.15", "认知负载权重", "navy");

  addPanel(slide, 0.82, 3.55, 5.6, 2.45, { fill: COLORS.paper, line: COLORS.line });
  slide.addText("滑坡概率使用 IRT Logistic 模型", {
    x: 1.08,
    y: 3.82,
    w: 3.15,
    h: 0.2,
    fontFace: FONTS.title,
    fontSize: 12,
    bold: true,
    color: COLORS.ink,
    margin: 0,
  });
  slide.addText("P_slip = 1 / (1 + exp(k × (mastery - θ - μ_friction)))", {
    x: 1.08,
    y: 4.28,
    w: 4.95,
    h: 0.24,
    fontFace: FONTS.title,
    fontSize: 10.8,
    bold: true,
    color: COLORS.coral,
    margin: 0,
  });
  slide.addText("掌握度越低、摩擦越高、负载越重，越容易出现真实学生式失误。", {
    x: 1.08,
    y: 5.2,
    w: 4.75,
    h: 0.32,
    fontFace: FONTS.body,
    fontSize: 11,
    color: COLORS.inkSoft,
    margin: 0,
  });

  addPanel(slide, 6.72, 3.55, 5.8, 2.45, { fill: "F7FBFA", line: COLORS.teal });
  slide.addText("错误产生链条", {
    x: 7.0,
    y: 3.82,
    w: 2.0,
    h: 0.2,
    fontFace: FONTS.title,
    fontSize: 12,
    bold: true,
    color: COLORS.ink,
    margin: 0,
  });
  const chain = [
    ["掌握度 / friction", 7.02, COLORS.navySoft],
    ["工作记忆负载", 8.62, COLORS.goldSoft],
    ["滑坡 / 战略转移", 10.12, COLORS.coralSoft],
  ];
  for (const [label, x, fill] of chain) {
    slide.addShape(pptx.ShapeType.roundRect, {
      x,
      y: 4.45,
      w: 1.25,
      h: 0.68,
      rectRadius: 0.05,
      line: { color: COLORS.inkSoft, transparency: 100 },
      fill: { color: fill },
    });
    slide.addText(label, {
      x: x + 0.07,
      y: 4.63,
      w: 1.11,
      h: 0.24,
      fontFace: FONTS.body,
      fontSize: 9.8,
      bold: true,
      color: COLORS.ink,
      margin: 0,
      align: "center",
    });
  }
  addArrow(slide, 8.28, 4.63, 0.28, 0.18, COLORS.teal);
  addArrow(slide, 9.78, 4.63, 0.28, 0.18, COLORS.coral);
  slide.addText("再叠加内部一致性检验与回溯机制，形成更自然的“做错 - 觉察 - 修正”路径。", {
    x: 7.02,
    y: 5.42,
    w: 4.95,
    h: 0.28,
    fontFace: FONTS.body,
    fontSize: 10.8,
    color: COLORS.inkSoft,
    margin: 0,
    align: "center",
  });

  addFooter(slide, 7);
  finalizeSlide(slide);
}

function makeEvolutionSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "LEARNING LOOP", 0.7, 0.5, false);
  addTitle(
    slide,
    "解完题之后，系统如何继续学习？",
    "Oracle 评估不是终点，而是触发五维演化、更新 Π_t → Π_{t+1} 的起点。",
    { w: 7.0, subtitleW: 7.0 }
  );

  const cycle = [
    ["Interaction", 1.1, 2.45, COLORS.navy],
    ["Evaluation", 4.25, 2.45, COLORS.coral],
    ["Reflection", 7.4, 2.45, COLORS.teal],
    ["Update", 10.55, 2.45, COLORS.gold],
  ];
  for (const [label, x, y, fill] of cycle) {
    slide.addShape(pptx.ShapeType.roundRect, {
      x,
      y,
      w: 2.0,
      h: 0.85,
      rectRadius: 0.07,
      line: { color: fill, transparency: 100 },
      fill: { color: fill },
    });
    slide.addText(label, {
      x: x + 0.15,
      y: y + 0.29,
      w: 1.7,
      h: 0.18,
      fontFace: FONTS.title,
      fontSize: 13,
      bold: true,
      color: COLORS.white,
      margin: 0,
      align: "center",
    });
  }
  addArrow(slide, 3.25, 2.78, 0.52, 0.25, COLORS.line);
  addArrow(slide, 6.4, 2.78, 0.52, 0.25, COLORS.line);
  addArrow(slide, 9.55, 2.78, 0.52, 0.25, COLORS.line);

  const dims = [
    ["Model Evolution", "BKT 更新 L3 mastery", COLORS.navySoft, COLORS.navy, 0.95, 4.15],
    ["Context Evolution", "情景记忆存储与案例检索", COLORS.tealSoft, COLORS.teal, 3.55, 4.15],
    ["Prompt Evolution", "调整误解 trigger 权重", COLORS.coralSoft, COLORS.coral, 6.15, 4.15],
    ["Tool Evolution", "错误模式固化为长期结构", COLORS.goldSoft, COLORS.plum, 8.75, 4.15],
    ["Architecture Evolution", "高频成功路径 chunking", COLORS.navySoft, COLORS.navy, 5.05, 5.45],
  ];
  for (const [title, body, fill, accent, x, y] of dims) {
    addPanel(slide, x, y, 2.35, 0.92, { fill, line: accent });
    slide.addText(title, {
      x: x + 0.14,
      y: y + 0.14,
      w: 2.05,
      h: 0.18,
      fontFace: FONTS.title,
      fontSize: 10.5,
      bold: true,
      color: COLORS.ink,
      margin: 0,
      align: "center",
    });
    slide.addText(body, {
      x: x + 0.15,
      y: y + 0.42,
      w: 2.04,
      h: 0.18,
      fontFace: FONTS.body,
      fontSize: 9.3,
      color: COLORS.inkSoft,
      margin: 0,
      align: "center",
    });
  }

  slide.addText("SymPy 做符号等价检查，确保“形式不同但本质等价”的答案不被误判。", {
    x: 0.98,
    y: 6.56,
    w: 5.9,
    h: 0.2,
    fontFace: FONTS.body,
    fontSize: 10.5,
    color: COLORS.inkSoft,
    margin: 0,
  });

  addFooter(slide, 8);
  finalizeSlide(slide);
}

function makeResultsSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, false);
  addSectionLabel(slide, "IMPLEMENTATION", 0.7, 0.5, false);
  addTitle(
    slide,
    "当前实现进展与阶段性结果",
    "仓库已经具备建图、推理、评估、演化的完整原型链路，并保留了可调试的轨迹产物。",
    { w: 7.25, subtitleW: 7.1 }
  );

  addMiniBarChart(slide, 0.92, 2.02, 5.1, 3.05, "当前图谱层级分布", [
    { label: "L0", value: graphStats.layers.L0, color: COLORS.navy },
    { label: "L1", value: graphStats.layers.L1, color: COLORS.teal },
    { label: "L2", value: graphStats.layers.L2, color: COLORS.coral },
    { label: "L3", value: graphStats.layers.L3, color: COLORS.gold },
  ]);
  addMetricCard(slide, 0.98, 5.35, 1.55, 0.84, graphStats.nodes, "节点数", "navy");
  addMetricCard(slide, 2.62, 5.35, 1.55, 0.84, graphStats.links, "连边数", "teal");
  addMetricCard(slide, 4.26, 5.35, 1.55, 0.84, trainGraphStats.links, "训练图谱连边", "gold");

  addPanel(slide, 6.38, 2.02, 6.0, 4.95, { fill: COLORS.paper, line: COLORS.line });
  slide.addText(`调试样例：${traceStats.problemId}`, {
    x: 6.7,
    y: 2.3,
    w: 1.7,
    h: 0.2,
    fontFace: FONTS.title,
    fontSize: 12,
    bold: true,
    color: COLORS.ink,
    margin: 0,
  });
  slide.addText("在感应电流方向问题上，系统经历了复合战略规划、滑坡和战略转移，最终输出方向性答案。", {
    x: 6.7,
    y: 2.58,
    w: 5.35,
    h: 0.44,
    fontFace: FONTS.body,
    fontSize: 11.2,
    color: COLORS.inkSoft,
    margin: 0,
  });
  addMetricCard(slide, 6.7, 3.28, 1.25, 0.86, traceStats.selectedConcepts, "识别概念", "coral");
  addMetricCard(slide, 8.08, 3.28, 1.25, 0.86, traceStats.subGoals, "子目标", "gold");
  addMetricCard(slide, 9.46, 3.28, 1.25, 0.86, traceStats.steps, "执行步数", "teal");
  addMetricCard(slide, 10.84, 3.28, 1.25, 0.86, traceStats.slips, "slip 次数", "navy");
  addMetricCard(slide, 8.08, 4.33, 1.25, 0.86, traceStats.shifts, "战略转移", "coral");
  addMetricCard(slide, 9.46, 4.33, 2.63, 0.86, traceStats.finalAnswer, "最终答案", "teal");
  slide.addText(`Oracle 在原始轨迹中定位到 ${traceStats.errorType} 错误，错误步序号为 ${traceStats.errorStepIndex}。`, {
    x: 6.72,
    y: 5.52,
    w: 5.2,
    h: 0.24,
    fontFace: FONTS.body,
    fontSize: 10.5,
    color: COLORS.inkSoft,
    margin: 0,
  });
  slide.addText("工程上已经具备模块化入口、JSON 轨迹输出与基础 tests，可继续扩展做准确率、错误真实性和演化收益实验。", {
    x: 6.72,
    y: 5.9,
    w: 5.2,
    h: 0.42,
    fontFace: FONTS.body,
    fontSize: 10.4,
    color: COLORS.inkSoft,
    margin: 0,
  });

  addFooter(slide, 9);
  finalizeSlide(slide);
}

function makeClosingSlide() {
  const slide = pptx.addSlide("SECSA_MASTER");
  addBackground(slide, true);
  addSectionLabel(slide, "WRAP-UP", 0.7, 0.5, true);
  addTitle(
    slide,
    "总结、局限与下一步",
    "SECSA 试图回答：我们能否构建一个不仅会解题，而且会像学生一样学习、犯错和成长的 AI？",
    { dark: true, w: 7.25, subtitleW: 7.3 }
  );

  const columns = [
    ["创新点", ["显式把认知局限纳入解题代理设计", "正确战略与误解战略共同进入图谱", "评估反馈直接驱动长期结构演化"], COLORS.coral, 0.82],
    ["当前局限", ["目前主要聚焦物理题场景", "LLM 生成误解仍存在不稳定性", "chunking 阈值和跨学科统一策略待完善"], COLORS.gold, 4.52],
    ["未来工作", ["扩展到多学科知识图谱", "开展系统对照与消融实验", "研究从新手到专家的长期演化轨迹"], COLORS.teal, 8.22],
  ];
  for (const [title, bullets, accent, x] of columns) {
    slide.addShape(pptx.ShapeType.roundRect, {
      x,
      y: 2.18,
      w: 3.25,
      h: 3.85,
      rectRadius: 0.08,
      line: { color: accent, width: 1.3 },
      fill: { color: "163049", transparency: 12 },
    });
    slide.addText(title, {
      x: x + 0.22,
      y: 2.45,
      w: 2.75,
      h: 0.22,
      fontFace: FONTS.title,
      fontSize: 15,
      bold: true,
      color: COLORS.white,
      margin: 0,
      align: "center",
    });
    addBulletList(slide, bullets, {
      x: x + 0.25,
      y: 2.95,
      w: 2.72,
      fontSize: 11.8,
      color: "E4EDF4",
      bulletColor: accent,
      gap: 0.14,
    });
  }
  slide.addText("Thanks", {
    x: 11.15,
    y: 6.62,
    w: 1.1,
    h: 0.22,
    fontFace: FONTS.title,
    fontSize: 16,
    bold: true,
    color: COLORS.gold,
    margin: 0,
    align: "right",
  });

  addFooter(slide, 10, true);
  finalizeSlide(slide);
}

async function buildDeck() {
  const slideBuilders = [
    makeCoverSlide,
    makeMotivationSlide,
    makeFormalSlide,
    makeGraphSlide,
    makeBuilderSlide,
    makeReasoningSlide,
    makeCognitionSlide,
    makeEvolutionSlide,
    makeResultsSlide,
    makeClosingSlide,
  ];
  const requestedSlide = Number(process.env.SECSA_ONLY_SLIDE || 0);
  const builders =
    requestedSlide >= 1 && requestedSlide <= slideBuilders.length
      ? [slideBuilders[requestedSlide - 1]]
      : slideBuilders;

  builders.forEach((builder) => builder());

  const outputPath = process.env.SECSA_OUTPUT
    ? path.resolve(__dirname, process.env.SECSA_OUTPUT)
    : OUTPUT_PPTX;
  await pptx.writeFile({ fileName: outputPath });
  console.log(`Deck written to ${outputPath}`);
}

buildDeck().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
