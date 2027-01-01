// Convierte reports/actividad2/informe.md en reports/actividad2.pdf.
//
// Solo hace falta para regenerar el PDF; los experimentos no lo usan.
// Requisitos: Node.js y un navegador Chromium (Edge o Chrome).
//
//   npm install --prefix build/pdf markdown-it katex
//   node reports/build_actividad2_pdf.cjs
//
// Si el navegador no está en la ruta por defecto, indícala en la variable BROWSER_PATH.

const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const { createRequire } = require("node:module");
const { pathToFileURL } = require("node:url");

const ROOT = path.resolve(__dirname, "..");
const TOOLS = path.join(ROOT, "build", "pdf");
const SOURCE = path.join(__dirname, "actividad2", "informe.md");
const OUTPUT = path.join(__dirname, "actividad2.pdf");
const BROWSERS = [
  process.env.BROWSER_PATH,
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
];

const load = createRequire(path.join(TOOLS, "package.json"));
const katex = load("katex");
const markdown = load("markdown-it")({ html: true, linkify: false });

// Las fórmulas se apartan antes de interpretar el Markdown para que no se alteren.
const formulas = [];
const keep = (tex, displayMode) => {
  formulas.push(katex.renderToString(tex.trim(), { displayMode, throwOnError: true }));
  return `@@F${formulas.length - 1}@@`;
};
const text = fs
  .readFileSync(SOURCE, "utf8")
  .replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => keep(tex, true))
  .replace(/\$([^$\n]+?)\$/g, (_, tex) => keep(tex, false));
const body = markdown.render(text).replace(/@@F(\d+)@@/g, (_, i) => formulas[Number(i)]);

const css = `
  @page { size: A4; margin: 15mm 16mm 15mm 16mm; }
  body { font: 9.4pt/1.34 "Segoe UI", "Helvetica Neue", Arial, sans-serif; color: #191919; margin: 0; }
  h1 { font-size: 17pt; margin: 0 0 4pt; }
  h2 { font-size: 12.5pt; margin: 10pt 0 4pt; border-bottom: 0.6pt solid #bbb; break-after: avoid; }
  h3 { font-size: 10.3pt; margin: 7pt 0 3pt; break-after: avoid; }
  p { margin: 0 0 4.5pt; }
  ul, ol { margin: 0 0 4.5pt; padding-left: 16pt; }
  li { margin-bottom: 1.5pt; }
  img { display: block; width: 100%; max-width: 168mm; margin: 3pt auto 1pt; }
  p:has(> img) { break-inside: avoid; break-after: avoid; margin: 0; }
  p:has(> em:only-child) { font-size: 8.4pt; color: #444; break-inside: avoid; }
  p:has(+ table) { break-after: avoid; }
  table { border-collapse: collapse; margin: 0 auto 6pt; font-size: 7.9pt; line-height: 1.22; break-inside: avoid; }
  th { border-bottom: 0.8pt solid #333; border-top: 0.8pt solid #333; }
  td, th { padding: 1pt 5pt; white-space: nowrap; }
  tbody tr:last-child td { border-bottom: 0.8pt solid #333; }
  code { font: 8.4pt Consolas, Menlo, monospace; }
  a { color: inherit; }
  .katex { font-size: 1.07em; }
  .katex-display { margin: 4pt 0; }
`;
const katexCss = pathToFileURL(path.join(TOOLS, "node_modules/katex/dist/katex.min.css"));
const base = pathToFileURL(path.dirname(SOURCE) + path.sep);
const html = path.join(TOOLS, "informe.html");
fs.writeFileSync(
  html,
  `<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><base href="${base}">
   <title>Actividad 2 · ¿Por qué explota mi simulación?</title>
   <link rel="stylesheet" href="${katexCss}"><style>${css}</style></head><body>${body}</body></html>`,
);

const browser = BROWSERS.find((p) => p && fs.existsSync(p));
if (!browser) throw new Error("No se encuentra Edge ni Chrome: define BROWSER_PATH");
fs.rmSync(OUTPUT, { force: true });
execFileSync(browser, [
  "--headless",
  "--disable-gpu",
  `--user-data-dir=${path.join(TOOLS, "perfil")}`,
  "--no-pdf-header-footer",
  "--virtual-time-budget=10000",
  `--print-to-pdf=${OUTPUT}`,
  pathToFileURL(html).href,
]);
if (!fs.existsSync(OUTPUT)) throw new Error("El navegador no ha generado el PDF");
console.log(`${path.relative(ROOT, OUTPUT)}: ${formulas.length} fórmulas`);
