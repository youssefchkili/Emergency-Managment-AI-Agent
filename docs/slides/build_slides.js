// Builds docs/slides/presentation.pptx
// Run from this folder:  npm install  then  npm run build
//
// Style: minimal "keynote" look - white content slides, black opening and closing
// slides, one accent blue, large headlines, big numbers and generous white space.
const fs = require("fs");
const JSZip = require("jszip");
const pptxgen = require("pptxgenjs");

const OUT = "presentation.pptx";
const W = 13.333; // LAYOUT_WIDE width (inches)
const M = 0.8; // side margin
const CW = W - 2 * M; // content width

const COLOR = {
  text: "1D1D1F", gray: "6E6E73", light: "86868B", panel: "F5F5F7", line: "D2D2D7",
  white: "FFFFFF", black: "000000", blue: "0071E3",
  red: "FF3B30", orange: "FF9F0A", green: "34C759",
};
const HEAD = "Segoe UI Semibold";
const BODY = "Segoe UI";
const MONO = "Consolas";
const TEAM = ["Youssef Chékili", "Yasser Chouket", "Firas Guizani", "Youssef Gargouri",
              "Mohamed Dhia Selmi", "Aziz Kchaou"];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Integrated Intelligent Agent for Emergency Management";
pres.subject = "GL4 Artificial Intelligence project";
pres.author = "Group GL 4/1";
pres.company = "INSAT";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: COLOR.black },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.2, w: CW, h: 1.6,
      fontFace: HEAD, fontSize: 54, color: COLOR.white, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.95, w: CW, h: 1.2,
      fontFace: BODY, fontSize: 22, color: COLOR.light, valign: "top", margin: 0 }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: COLOR.white },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: M, y: 0.45, w: CW, h: 0.35,
      fontFace: HEAD, fontSize: 13, color: COLOR.blue, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.8, w: CW, h: 0.8,
      fontFace: HEAD, fontSize: 36, color: COLOR.text, valign: "top", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Emergency Agent  ·  Group GL 4/1  ·  GL4 Artificial Intelligence  ·  INSAT 2026",
      options: { x: M, y: 7.0, w: 8, h: 0.3, fontFace: BODY, fontSize: 10, color: COLOR.light, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 10,
                 color: COLOR.light, align: "right" },
});

// ------------------------------------------------------------------ helpers
function text(slide, value, opts) {
  slide.addText(value, { isTextBox: true, margin: 0, fontFace: BODY, color: COLOR.text, ...opts });
}

function panel(slide, x, y, w, h, fill = COLOR.panel, name = "panel") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.18,
    fill: { color: fill }, line: { color: fill }, objectName: name });
}

function arrow(slide, x1, y, x2, color = COLOR.line) {
  slide.addShape(pres.shapes.LINE, { x: x1, y, w: x2 - x1, h: 0,
    line: { color, width: 2, endArrowType: "triangle" } });
}

function content(eyebrow, title, section) {
  const slide = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  slide.addText(eyebrow.toUpperCase(), { placeholder: "eyebrow" });
  slide.addText(title, { placeholder: "title" });
  return slide;
}

function bigStat(slide, x, y, w, value, label, caption, color = COLOR.text) {
  text(slide, value, { x, y, w, h: 1.1, fontFace: HEAD, fontSize: 60, color });
  text(slide, label, { x, y: y + 1.15, w, h: 0.4, fontFace: HEAD, fontSize: 18 });
  if (caption) text(slide, caption, { x, y: y + 1.6, w, h: 0.9, fontSize: 14, color: COLOR.gray });
}

// ------------------------------------------------------------------ 1. title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("Emergency Agent", { placeholder: "title" });
s.addText("One intelligent agent that reasons, learns, decides, plans and adapts.", { placeholder: "body" });
text(s, TEAM.join("   ·   "), { x: M, y: 5.55, w: CW, h: 0.4, fontSize: 16, color: COLOR.white });
text(s, "Group GL 4/1  ·  GL4 Artificial Intelligence  ·  INSAT  ·  2026", { x: M, y: 6.4, w: 9, h: 0.4, fontSize: 14, color: COLOR.light });
s.addNotes("Introduce group GL 4/1 and the goal: one integrated agent for a simulated emergency department.");

// ------------------------------------------------------------------ 2. question
s = content("The question", "Can AI techniques cooperate inside one agent?", "Introduction");
const techniques = ["Knowledge representation", "Logic", "Machine learning", "Deep learning", "Search", "Planning"];
const pillW = (CW - 5 * 0.2) / 6;
techniques.forEach((t, i) => {
  const x = M + i * (pillW + 0.2);
  panel(s, x, 2.6, pillW, 1.1, COLOR.panel, `technique-${i + 1}`);
  text(s, t, { x: x + 0.15, y: 2.6, w: pillW - 0.3, h: 1.1, fontFace: HEAD, fontSize: 16, align: "center", valign: "middle" });
});
text(s, "In a simulated emergency department: patients, doctors, emergency beds and one ICU bed.",
     { x: M, y: 4.3, w: CW, h: 0.5, fontSize: 20, color: COLOR.text });
text(s, "Educational simulation with synthetic data. No real medical diagnosis or treatment advice.",
     { x: M, y: 5.0, w: CW, h: 0.4, fontSize: 14, color: COLOR.gray });
s.addNotes("The statement asks for cooperation, not six separate exercises. Mention the disclaimer.");

// ------------------------------------------------------------------ 3. pipeline
pres.addSection({ title: "The agent" });
s = content("Architecture", "How the agent thinks", "The agent");
const stages = [
  ["Perceive", "Hospital state becomes symbolic facts", "Block 1"],
  ["Learn", "ML and DL add risk evidence", "Block 3"],
  ["Reason", "Rules derive risks and needs", "Block 2"],
  ["Search", "A* chooses doctors and beds", "Block 4"],
  ["Plan", "Ordered actions with preconditions", "Block 5"],
  ["Act", "Execute, watch, adapt", "Block 6"],
];
const cardW = (CW - 5 * 0.25) / 6;
stages.forEach(([name, desc, block], i) => {
  const x = M + i * (cardW + 0.25);
  panel(s, x, 2.0, cardW, 2.6, COLOR.panel, `stage-${i + 1}`);
  text(s, String(i + 1), { x: x + 0.2, y: 2.2, w: 0.6, h: 0.5, fontFace: HEAD, fontSize: 22, color: COLOR.blue });
  text(s, name, { x: x + 0.2, y: 2.8, w: cardW - 0.4, h: 0.5, fontFace: HEAD, fontSize: 20 });
  text(s, desc, { x: x + 0.2, y: 3.35, w: cardW - 0.4, h: 0.9, fontSize: 14, color: COLOR.gray, valign: "top" });
  text(s, block, { x: x + 0.2, y: 4.15, w: cardW - 0.4, h: 0.3, fontSize: 11, color: COLOR.light });
});
panel(s, M, 5.0, CW, 1.1, COLOR.white, "adapt-loop");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 5.0, w: CW, h: 1.1, rectRadius: 0.18,
  fill: { color: COLOR.white }, line: { color: COLOR.line, width: 1 }, objectName: "adapt-border" });
text(s, [
  { text: "When something changes  ", options: { fontFace: HEAD, color: COLOR.blue } },
  { text: "the agent re-runs learning and reasoning, checks its remaining plan and replans if needed.",
    options: { color: COLOR.text } },
], { x: M + 0.35, y: 5.0, w: CW - 0.7, h: 1.1, fontSize: 18, valign: "middle" });
s.addNotes("Walk through the six stages. No component decides alone: each one feeds the next.");

// ------------------------------------------------------------------ 4. block 1
pres.addSection({ title: "The six blocks" });
s = content("Block 1  ·  Knowledge representation", "From a patient to facts", "The six blocks");
panel(s, M, 1.9, 5.1, 4.7, COLOR.panel, "patient-card");
text(s, "Patient P1", { x: M + 0.4, y: 2.15, w: 4.3, h: 0.5, fontFace: HEAD, fontSize: 24 });
const p1 = [["Age", "72"], ["Heart rate", "132 bpm"], ["Blood pressure", "84 mmHg"],
            ["SpO2", "87 %"], ["Temperature", "39 °C"], ["Symptoms", "Chest pain, breathlessness"]];
p1.forEach(([label, value], i) => {
  const y = 2.85 + i * 0.58;
  text(s, label, { x: M + 0.4, y, w: 1.9, h: 0.45, fontSize: 15, color: COLOR.gray });
  text(s, value, { x: M + 2.3, y, w: 2.5, h: 0.45, fontSize: 15 });
});
s.addShape(pres.shapes.RIGHT_ARROW, { x: 6.15, y: 3.95, w: 0.55, h: 0.55, fill: { color: COLOR.blue },
  line: { color: COLOR.blue }, objectName: "to-facts" });
const facts = ["Patient(P1)", "Age(P1,72)", "HeartRate(P1,132)", "HasSymptom(P1,ChestPain)",
               "LowBloodPressure(P1)", "LowOxygen(P1)", "Doctor(D1)", "Specialty(D1,Cardiology)",
               "Type(ICU1,ICU)   Available(ICU1)"];
panel(s, 6.95, 1.9, W - M - 6.95, 4.7, COLOR.panel, "facts-panel");
text(s, facts.join("\n"), { x: 7.35, y: 2.15, w: W - M - 7.75, h: 4.2, fontFace: MONO, fontSize: 15,
  valign: "top", lineSpacingMultiple: 1.15 });
s.addNotes("JSON input is validated, stored in an immutable HospitalState and translated into predicates. " +
           "Thresholds turn numbers into symbols, for example SpO2 below 92 gives LowOxygen(P1).");

// ------------------------------------------------------------------ 5. block 2
s = content("Block 2  ·  Logic", "Conclusions are derived, not stored", "The six blocks");
const chain = [["DL_Risk(P1, Critical, 0.97)", COLOR.panel, COLOR.text],
               ["CriticalRisk(P1)", COLOR.panel, COLOR.text],
               ["RequiresICU(P1)", COLOR.blue, COLOR.white]];
const linkW = 3.35;
chain.forEach(([label, fill, color], i) => {
  const x = M + i * (linkW + 0.85);
  panel(s, x, 2.1, linkW, 1.0, fill, `chain-${i + 1}`);
  text(s, label, { x, y: 2.1, w: linkW, h: 1.0, fontFace: MONO, fontSize: 16, color, align: "center", valign: "middle" });
  if (i < 2) {
    arrow(s, x + linkW + 0.12, 2.6, x + linkW + 0.73, COLOR.gray);
    text(s, i === 0 ? "R3" : "R14", { x: x + linkW, y: 2.15, w: 0.85, h: 0.35, fontSize: 12, color: COLOR.gray, align: "center" });
  }
});
const logicStats = [["19", "Horn rules", "learned evidence, risks and requirements"],
                    ["{x/P1}", "Unification", "RequiresSpecialist(x,Cardiology) matched with P1"],
                    ["3 steps", "Resolution", "from ~RequiresICU(P1) to the empty clause"]];
logicStats.forEach(([value, label, caption], i) => {
  bigStat(s, M + i * (CW / 3), 3.7, CW / 3 - 0.4, value, label, caption);
});
s.addNotes("Forward chaining derives every conclusion with a trace. Resolution proves RequiresICU(P1) " +
           "by refutation and fails, with a trace, on RequiresICU(P3).");

// ------------------------------------------------------------------ 6. block 3
s = content("Block 3  ·  Machine learning and deep learning", "Two models, two kinds of evidence", "The six blocks");
bigStat(s, M, 2.0, 5.0, "0.937", "F1  ·  Machine learning",
        "Logistic regression on the current vitals, best of four models (tree, forest, k-NN).");
text(s, "ML_Risk(P1, Critical, 0.90)", { x: M, y: 4.75, w: 5.0, h: 0.4, fontFace: MONO, fontSize: 15, color: COLOR.blue });
text(s, "DL_Risk(P1, Critical, 0.97)", { x: M, y: 5.2, w: 5.0, h: 0.4, fontFace: MONO, fontSize: 15, color: COLOR.blue });
s.addChart(pres.charts.BAR, [
  { name: "LSTM on 5 measurements", labels: ["F1 score"], values: [0.935] },
  { name: "Last measurement only", labels: ["F1 score"], values: [0.484] },
], {
  x: 6.6, y: 1.8, w: W - M - 6.6, h: 4.9, barDir: "col", barGapWidthPct: 60,
  chartColors: [COLOR.blue, COLOR.line],
  showTitle: true, title: "Deep learning sees the trend", titleFontFace: "+mj-lt", titleFontSize: 16, titleColor: COLOR.text,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontFace: "+mn-lt",
  dataLabelFontSize: 14, dataLabelColor: COLOR.text,
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, valGridLine: { style: "none" },
  catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, catAxisLabelColor: COLOR.gray, catAxisLineShow: false,
  showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: COLOR.gray,
});
s.addNotes("ML reads one snapshot. The LSTM reads the evolution of the last five measurements. " +
           "On data where final values overlap, it reaches F1 0.935 against 0.484 for the last-step baseline.");

// ------------------------------------------------------------------ 7. block 4
s = content("Block 4  ·  Search", "A* finds the best allocation", "The six blocks");
bigStat(s, M, 2.0, 5.0, "3.7×", "fewer states explored than UCS",
        "13,844 vs 51,636 states, same optimal cost 114. The heuristic never overestimates.", COLOR.blue);
const allocation = [["P1", COLOR.red, "Critical", "Cardiologist D1  +  ICU1"],
                    ["P2", COLOR.orange, "Medium", "Doctor D2  +  ER1"],
                    ["P3", COLOR.green, "Low", "Waits: no free doctor"]];
allocation.forEach(([pid, color, risk, result], i) => {
  const y = 2.0 + i * 1.5;
  panel(s, 6.6, y, W - M - 6.6, 1.2, COLOR.panel, `allocation-${pid}`);
  s.addShape(pres.shapes.OVAL, { x: 6.9, y: y + 0.3, w: 0.6, h: 0.6, fill: { color }, line: { color }, objectName: `badge-${pid}` });
  text(s, pid, { x: 6.9, y: y + 0.3, w: 0.6, h: 0.6, fontFace: HEAD, fontSize: 14, color: COLOR.white, align: "center", valign: "middle" });
  text(s, risk, { x: 7.75, y: y + 0.15, w: 4.5, h: 0.4, fontSize: 13, color: COLOR.gray });
  text(s, result, { x: 7.75, y: y + 0.5, w: 4.5, h: 0.5, fontFace: HEAD, fontSize: 18 });
});
s.addNotes("Needs come from the reasoning. The cost penalises unmet needs and fallbacks, weighted by priority. " +
           "Both algorithms find cost 14 on the base scenario; on a larger problem A* explores 3.7 times fewer states.");

// ------------------------------------------------------------------ 8. block 5
s = content("Block 5  ·  Planning", "From a choice to ordered actions", "The six blocks");
const steps = ["Assign doctor D1", "Urgent evaluation", "Reserve ICU1", "Transfer to ICU", "Start monitoring", "Re-evaluate"];
const stepW = CW / steps.length;
s.addShape(pres.shapes.LINE, { x: M + stepW / 2, y: 2.75, w: CW - stepW, h: 0, line: { color: COLOR.line, width: 2 } });
steps.forEach((label, i) => {
  const cx = M + i * stepW + stepW / 2;
  s.addShape(pres.shapes.OVAL, { x: cx - 0.35, y: 2.4, w: 0.7, h: 0.7, fill: { color: COLOR.blue },
    line: { color: COLOR.white, width: 3 }, objectName: `step-${i + 1}` });
  text(s, String(i + 1), { x: cx - 0.35, y: 2.4, w: 0.7, h: 0.7, fontFace: HEAD, fontSize: 18, color: COLOR.white, align: "center", valign: "middle" });
  text(s, label, { x: cx - stepW / 2 + 0.1, y: 3.3, w: stepW - 0.2, h: 0.8, fontSize: 15, align: "center", valign: "top" });
});
const halfW = (CW - 0.3) / 2;
panel(s, M, 4.6, halfW, 1.7, COLOR.panel, "search-what");
panel(s, M + halfW + 0.3, 4.6, halfW, 1.7, COLOR.panel, "planning-how");
text(s, [{ text: "Search decides what\n", options: { fontFace: HEAD, fontSize: 18 } },
         { text: "who receives which doctor and bed", options: { fontSize: 15, color: COLOR.gray } }],
     { x: M + 0.35, y: 4.6, w: halfW - 0.7, h: 1.7, valign: "middle" });
text(s, [{ text: "Planning decides how\n", options: { fontFace: HEAD, fontSize: 18 } },
         { text: "ordered actions, every precondition checked", options: { fontSize: 15, color: COLOR.gray } }],
     { x: M + halfW + 0.65, y: 4.6, w: halfW - 0.7, h: 1.7, valign: "middle" });
s.addNotes("STRIPS actions with preconditions and effects. The transfer is only possible after the bed is " +
           "reserved and the patient evaluated. The validator rejects any plan with an unmet precondition.");

// ------------------------------------------------------------------ 9. block 6
s = content("Block 6  ·  Dynamic environment", "When the world changes, the agent replans", "The six blocks");
const colW = (CW - 2 * 0.6) / 3;
const columns = [
  ["Executing", COLOR.panel, COLOR.text, "✓  AssignDoctor(P1,D1)\n✓  UrgentEvaluation(P1,D1)\n→  ReserveICUBed(P1,ICU1)"],
  ["Event", "FFECEB", COLOR.red, "ICU1 becomes unavailable\n\nCheck: ReserveICUBed(P1,ICU1)\nmisses Available(ICU1)"],
  ["New plan", "E8F2FD", COLOR.blue, "ReserveERBed(P1,ER1)\nTransferToERBed(P1,ER1)\nStartMonitoring(P1,ER1)\nReevaluate(P1,D1)"],
];
columns.forEach(([head, fill, color, body], i) => {
  const x = M + i * (colW + 0.6);
  panel(s, x, 2.0, colW, 4.1, fill, `replan-${i + 1}`);
  text(s, head, { x: x + 0.35, y: 2.25, w: colW - 0.7, h: 0.5, fontFace: HEAD, fontSize: 20, color });
  text(s, body, { x: x + 0.35, y: 2.95, w: colW - 0.7, h: 2.9, fontSize: 15, valign: "top", lineSpacingMultiple: 1.3 });
  if (i < 2) arrow(s, x + colW + 0.1, 4.05, x + colW + 0.5, COLOR.gray);
});
s.addNotes("After two actions the ICU bed disappears. The agent re-runs learning and reasoning, the validator " +
           "finds the obsolete step, and a new decision cycle gives P1 an emergency bed.");

// ------------------------------------------------------------------ 10. web interface
s = content("Web interface", "Follow every step in the browser", "The six blocks");
const shotW = 7.6;
const shotH = shotW * 915 / 1803; // screenshot aspect ratio
const shotX = W - M - shotW;
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: shotX - 0.12, y: 1.83, w: shotW + 0.24, h: shotH + 0.24,
  rectRadius: 0.15, fill: { color: COLOR.panel }, line: { color: COLOR.line, width: 1 }, objectName: "screenshot-frame" });
s.addImage({ path: "../images/interface-execution.png", x: shotX, y: 1.95, w: shotW, h: shotH,
  altText: "Web interface: execution timeline with the event, the check and the replan" });
text(s, "streamlit run app.py", { x: M, y: 2.0, w: 4.2, h: 0.45, fontFace: MONO, fontSize: 16, color: COLOR.blue });
const uiPoints = [["Choose an event", "and when it happens, then run the agent."],
                  ["One tab per stage", "situation, learning, reasoning, search, plan, execution."],
                  ["Every replan visible", "each decision cycle can be opened on its own."]];
uiPoints.forEach(([head, body], i) => {
  const y = 2.8 + i * 1.15;
  text(s, head, { x: M, y, w: 4.2, h: 0.4, fontFace: HEAD, fontSize: 18 });
  text(s, body, { x: M, y: y + 0.42, w: 4.2, h: 0.6, fontSize: 15, color: COLOR.gray, valign: "top" });
});
s.addNotes("The web interface only displays what the agent computes. Show the Execution tab: the event, " +
           "the check that finds the obsolete step, the replan, then the new actions.");

// ------------------------------------------------------------------ 11. scenarios
pres.addSection({ title: "Results" });
s = content("Results", "Five dynamic scenarios", "Results");
const header = ["Event", "What the agent detects", "New decision"].map((t) => ({
  text: t, options: { fontFace: HEAD, fontSize: 14, color: COLOR.gray, border: [{ type: "none" }, { type: "none" }, { pt: 1, color: COLOR.line }, { type: "none" }] },
}));
const rows = [
  ["ICU1 becomes unavailable", "Remaining plan is obsolete", "P1 gets an emergency bed"],
  ["Critical patient P4 arrives", "New requirement RequiresICU(P4)", "Allocation recomputed for both"],
  ["P2 deteriorates", "ML and DL re-run: CriticalRisk(P2)", "P2 receives the ICU bed"],
  ["Doctor D1 leaves", "P1 has lost its doctor", "D2 takes over P1"],
  ["P1 deteriorates", "Nothing relevant changes", "The plan is kept"],
].map((row) => row.map((t) => ({ text: t, options: { fontSize: 15, color: COLOR.text,
  border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: "E8E8ED" }, { type: "none" }] } })));
s.addTable([header, ...rows], { x: M, y: 1.95, w: CW, colW: [3.8, 4.6, CW - 8.4], rowH: 0.62,
  fontFace: BODY, valign: "middle", margin: [0, 0.1, 0, 0] });
s.addNotes("In every scenario the agent detects the change, explains why, and decides again. " +
           "When nothing relevant changes it keeps its plan.");

// ------------------------------------------------------------------ 12. quality
s = content("Engineering", "Built block by block, tested at every step", "Results");
const quality = [["6", "blocks", "one git branch each, merged only when all tests pass"],
                 ["121", "automated tests", "the statement's examples used as test cases"],
                 ["5", "dynamic scenarios", "replayable with python demo.py"],
                 ["3,700", "lines of Python", "small modules, one package per block"]];
quality.forEach(([value, label, caption], i) => {
  bigStat(s, M + i * (CW / 4), 2.2, CW / 4 - 0.35, value, label, caption, i === 1 ? COLOR.blue : COLOR.text);
});
s.addNotes("Each block followed the same cycle: plan, implement in small steps, test, merge.");

// ------------------------------------------------------------------ 13. limitations
s = content("Honest limits", "What a real system would need", "Results");
const limits = [["Real data", "Synthetic data: the scores describe the method, not clinical performance."],
                ["Uncertainty", "A fixed 0.6 confidence threshold; ML and DL can disagree on short histories."],
                ["Scale", "The search space grows exponentially with the number of needs."],
                ["Time", "Actions have no duration and events arrive at chosen steps."]];
const gridW = (CW - 0.4) / 2;
limits.forEach(([head, body], i) => {
  const x = M + (i % 2) * (gridW + 0.4);
  const y = 1.95 + Math.floor(i / 2) * 2.35;
  panel(s, x, y, gridW, 2.05, COLOR.panel, `limit-${i + 1}`);
  text(s, head, { x: x + 0.4, y: y + 0.3, w: gridW - 0.8, h: 0.5, fontFace: HEAD, fontSize: 20 });
  text(s, body, { x: x + 0.4, y: y + 0.9, w: gridW - 0.8, h: 0.9, fontSize: 16, color: COLOR.gray, valign: "top" });
});
s.addNotes("Be clear about what the prototype does not prove, and what the next steps would be.");

// ------------------------------------------------------------------ 14. closing
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
s.addText("No component decides alone.", { placeholder: "title" });
s.addText("Learning gives evidence. Logic interprets it. Search chooses. Planning orders. The agent adapts.",
          { placeholder: "body" });
text(s, [{ text: "Live demo   ", options: { color: COLOR.light } },
         { text: "streamlit run app.py", options: { fontFace: MONO, color: COLOR.white } },
         { text: "   or   ", options: { color: COLOR.light } },
         { text: "python demo.py --pause", options: { fontFace: MONO, color: COLOR.white } }],
     { x: M, y: 6.3, w: CW, h: 0.5, fontSize: 16 });
s.addNotes("Conclude, then open the web interface (or the terminal demo) for the live demonstration.");

// Folder entries inside the ZIP can stop cloud services from opening the deck: remove them
// from the generated file (in memory) before saving it.
async function save() {
  const source = await JSZip.loadAsync(await pres.write({ outputType: "nodebuffer" }));
  const clean = new JSZip();
  for (const entry of Object.values(source.files).filter((e) => !e.dir)) {
    clean.file(entry.name, await entry.async("nodebuffer"), { createFolders: false });
  }
  fs.writeFileSync(OUT, await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log(`Slides written to ${OUT}`);
}

save();
