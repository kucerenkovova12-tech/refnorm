// Генератор пояснительной записки (.docx) для курсового проекта, вариант 17.
// Запуск: NODE_PATH=$(npm root -g) node docs/build_zapiska.js

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, WidthType,
  ShadingType, ImageRun, Footer, PageNumber, TableOfContents, VerticalAlign,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const SHOTS = path.join(ROOT, "docs", "screenshots");

const PAGE_W = 11906, PAGE_H = 16838;
const M_LEFT = 1701, M_RIGHT = 850, M_TOP = 1134, M_BOTTOM = 1134;
const CONTENT_W = PAGE_W - M_LEFT - M_RIGHT;
const CONTENT_W_PX = Math.round(CONTENT_W / 1440 * 96);

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function image(name, { maxW = CONTENT_W_PX, caption = null } = {}) {
  const file = path.join(SHOTS, name);
  const { w, h } = pngSize(file);
  const width = Math.min(maxW, w);
  const height = Math.round(h * (width / w));
  const out = [new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: caption ? 40 : 160 },
    children: [new ImageRun({
      type: "png", data: fs.readFileSync(file),
      transformation: { width, height },
      altText: { title: name, description: name, name },
    })],
  })];
  if (caption) {
    out.push(new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: caption, italics: true, size: 22 })],
    }));
  }
  return out;
}

function p(text, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { line: 360, after: opts.after ?? 120 },
    indent: opts.firstLine === false ? undefined : { firstLine: 567 },
    children: [new TextRun({ text, bold: opts.bold, italics: opts.italics })],
  });
}

function h1(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true,
    children: [new TextRun(text)] });
}
function h2(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
}
function h3(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(text)] });
}
function bullet(text) {
  return new Paragraph({ numbering: { reference: "bullets", level: 0 },
    spacing: { line: 320, after: 40 }, alignment: AlignmentType.JUSTIFIED,
    children: [new TextRun(text)] });
}
function numItem(text) {
  return new Paragraph({ numbering: { reference: "nums", level: 0 },
    spacing: { line: 320, after: 40 }, alignment: AlignmentType.JUSTIFIED,
    children: [new TextRun(text)] });
}

function codeLines(text, { caption = null } = {}) {
  const lines = text.replace(/\t/g, "    ").split("\n");
  while (lines.length && lines[lines.length - 1].trim() === "") lines.pop();
  const out = [];
  if (caption) {
    out.push(new Paragraph({ spacing: { before: 80, after: 30 },
      children: [new TextRun({ text: caption, italics: true, size: 22 })] }));
  }
  lines.forEach((ln) => out.push(new Paragraph({
    shading: { type: ShadingType.CLEAR, fill: "F2F3F5" },
    border: { left: { style: BorderStyle.SINGLE, size: 18, color: "5B3A8A", space: 4 } },
    spacing: { line: 240, after: 0, before: 0 }, indent: { left: 120 },
    children: [new TextRun({ text: ln === "" ? " " : ln, font: "Consolas", size: 16 })],
  })));
  out.push(new Paragraph({ spacing: { after: 140 }, children: [] }));
  return out;
}

function codeFile(rel, { from = 1, to = null, caption } = {}) {
  const full = fs.readFileSync(path.join(ROOT, rel), "utf-8");
  let lines = full.split("\n");
  if (to !== null) lines = lines.slice(from - 1, to);
  else if (from > 1) lines = lines.slice(from - 1);
  return codeLines(lines.join("\n"), { caption: caption ?? `Листинг — ${rel}` });
}

function table(header, rows) {
  const widths = header.map((c) => c.w);
  const border = { style: BorderStyle.SINGLE, size: 2, color: "AAB2BD" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const mkCell = (content, w, opts = {}) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: opts.head ? { type: ShadingType.CLEAR, fill: "2E5266" }
      : { type: ShadingType.CLEAR, fill: opts.zebra ? "F2F5F7" : "FFFFFF" },
    margins: { top: 60, bottom: 60, left: 110, right: 110 },
    verticalAlign: VerticalAlign.CENTER,
    children: (Array.isArray(content) ? content : [content]).map((line) =>
      new Paragraph({ alignment: opts.center ? AlignmentType.CENTER : AlignmentType.LEFT,
        spacing: { line: 260, after: 0 },
        children: [new TextRun({ text: line, bold: opts.head,
          color: opts.head ? "FFFFFF" : "1F2933", size: opts.head ? 22 : 21 })] })),
  });
  const headerRow = new TableRow({ tableHeader: true,
    children: header.map((c) => mkCell(c.t, c.w, { head: true, center: true })) });
  const bodyRows = rows.map((r, ri) => new TableRow({
    children: r.map((cell, ci) =>
      mkCell(cell, widths[ci], { zebra: ri % 2 === 1, center: header[ci].center })) }));
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths, rows: [headerRow, ...bodyRows] });
}

function caption(text) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 40, after: 200 },
    children: [new TextRun({ text, italics: true, size: 22 })] });
}

const children = [];
const center = (text, opts = {}) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: opts.after ?? 40, line: 300 },
  children: [new TextRun({ text, bold: opts.bold, size: opts.size ?? 24 })] });

// Титульный лист
children.push(
  center("Министерство образования Республики Беларусь", { after: 40 }),
  center("Учреждение высшего образования", { after: 40 }),
  center("Факультет информационных технологий", { after: 600 }),
  center("Кафедра программного обеспечения", { after: 1400 }),
  center("КУРСОВОЙ ПРОЕКТ", { bold: true, size: 36, after: 120 }),
  center("по дисциплине «Методы и технологии программирования»", { size: 26, after: 700 }),
  center("Тема: «Модуль автоматической нормализации справочников»",
    { bold: true, size: 30, after: 100 }),
  center("Вариант 17", { size: 26, after: 1500 }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 60, line: 320 },
    children: [new TextRun({ text: "Выполнил: студент гр. 221331", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 60, line: 320 },
    children: [new TextRun({ text: "Ву Тьен Минь  ______________", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 60, line: 320 },
    children: [new TextRun({ text: "Руководитель:", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 1200, line: 320 },
    children: [new TextRun({ text: "___________________________", size: 24 })] }),
  center("Минск, 2026", { size: 24 }),
);

// Содержание
children.push(new Paragraph({ pageBreakBefore: true, heading: HeadingLevel.HEADING_1,
  children: [new TextRun("СОДЕРЖАНИЕ")] }));
children.push(new TableOfContents("Содержание", { hyperlink: true, headingStyleRange: "1-3" }));

// Введение
children.push(h1("ВВЕДЕНИЕ"));
children.push(
  p("Качество данных — критическое условие работы корпоративных и государственных информационных систем. Особое место занимает нормативно-справочная информация (НСИ): справочники организаций, контрагентов, видов экономической деятельности (ОКВЭД), номенклатуры. На практике одни и те же сущности попадают в справочники многократно и в разном виде: с различным регистром, сокращениями организационно-правовых форм, опечатками, перестановкой слов, а иногда и со спутанными латинскими и кириллическими символами."),
  p("Дубликаты и разнородные записи приводят к ошибкам аналитики, задвоению контрагентов, некорректной отчётности. Ручная чистка справочников трудоёмка и не масштабируется. Поэтому актуальна автоматизация нормализации: приведение записей к единому виду и выявление дубликатов."),
  p("Целью курсового проекта является разработка программного модуля автоматической нормализации справочников, который очищает и унифицирует значения, выявляет дубликаты с помощью модели машинного обучения и формирует канонический справочник и отчёт."),
  p("Для достижения цели поставлены следующие задачи:", { after: 40 }),
  numItem("проанализировать предметную область и существующие подходы, сформулировать требования;"),
  numItem("спроектировать модульную архитектуру конвейера нормализации и дедупликации;"),
  numItem("обосновать выбор языка программирования и технологий машинного обучения;"),
  numItem("реализовать нормализацию текста, блокировку, признаки сходства, модель классификации дубликатов, кластеризацию и выбор канонической записи;"),
  numItem("обеспечить качество: тестирование, статический анализ, контейнеризацию, непрерывную интеграцию;"),
  numItem("оценить качество дедупликации на размеченных данных и проанализировать результаты."),
  p("Объект разработки — процесс нормализации нормативно-справочной информации; предмет — методы очистки, сравнения и дедупликации записей и их программная реализация на языке Python с применением машинного обучения.", { after: 60 }),
);

require("./_zapiska_sections")(children, {
  p, h1, h2, h3, bullet, numItem, codeLines, codeFile, table, image, caption,
});

const doc = new Document({
  creator: "Курсовой проект, вариант 17",
  title: "Модуль автоматической нормализации справочников",
  styles: {
    default: { document: { run: { font: "Times New Roman", size: 28 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "Times New Roman" },
        paragraph: { spacing: { before: 240, after: 200 }, outlineLevel: 0,
          alignment: AlignmentType.LEFT } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Times New Roman" },
        paragraph: { spacing: { before: 200, after: 140 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, italics: true, font: "Times New Roman" },
        paragraph: { spacing: { before: 160, after: 120 }, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "–",
      alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 1000, hanging: 360 } } } }] },
    { reference: "nums", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1)",
      alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 1000, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H },
      margin: { top: M_TOP, right: M_RIGHT, bottom: M_BOTTOM, left: M_LEFT } } },
    footers: { default: new Footer({ children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 22 })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(ROOT, "docs", "Пояснительная_записка_вариант_17.docx");
  fs.writeFileSync(out, buf);
  console.log("OK:", out, "(" + buf.length + " bytes)");
});
