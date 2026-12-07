import fs from "node:fs";
import path from "node:path";
import { openSource } from "../lib/imageio";
import { hasLocale } from "../lib/i18n/locales";
import { analyzeRegion } from "../lib/analyze";
import { terminateOcr } from "../lib/ocr";
import { DEFAULT_OPTIONS, type AnalyzeOptions, type Region } from "../lib/types";

const args = process.argv.slice(2);
if (!args[0] || args[0].startsWith("--")) {
  console.log("Використання: npm run analyze -- <план.pdf|png|jpg> [--region x,y,w,h]... [--scale 100] [--dpi 300] [--opening 1.3] [--no-ocr] [--lang uk|en|he] [--out out]\n  region: частки сторінки 0..1 (x,y,w,h); можна повторювати.");
  process.exit(1);
}
const file = args[0];
const opts: AnalyzeOptions = { ...DEFAULT_OPTIONS };
const regions: Region[] = [];
let outDir = "out";
for (let i = 1; i < args.length; i++) {
  const a = args[i];
  if (a === "--region") { const [x, y, w, h] = args[++i].split(",").map(Number); regions.push({ x, y, w, h }); }
  else if (a === "--scale") opts.paperScale = Number(args[++i]);
  else if (a === "--dpi") opts.dpi = Number(args[++i]);
  else if (a === "--opening") opts.maxOpeningM = Number(args[++i]);
  else if (a === "--no-ocr") opts.ocr = false;
  else if (a === "--no-calibrate") opts.calibrate = false;
  else if (a === "--out") outDir = args[++i];
  else if (a === "--lang") { const l = args[++i]; if (hasLocale(l)) opts.locale = l; }
}
fs.mkdirSync(outDir, { recursive: true });
const src = await openSource(fs.readFileSync(file), file);
const base = path.basename(file).replace(/\.[^.]+$/, "");
const list = regions.length ? regions : [null];
const csv = ["plan,id,area_m2,confidence,rooms,notes"];
for (let i = 0; i < list.length; i++) {
  const t0 = Date.now();
  const res = await analyzeRegion(src, list[i], i + 1, opts, list.length > 1 ? `P${i + 1}-` : "");
  const png = path.join(outDir, `${base}_plan${i + 1}_colored.png`);
  fs.writeFileSync(png, Buffer.from(res.coloredPng, "base64"));
  console.log(`\n== ${base} · область ${i + 1} (${((Date.now() - t0) / 1000).toFixed(1)} c) → ${png}`);
  console.log(`масштаб: ${res.scale.description}`);
  if (res.printedAreaCheck) console.log(`крос-перевірка за надрукованими площами: коеф. ${res.printedAreaCheck.medianRatio} (узгоджено ${res.printedAreaCheck.consistentRooms} з ${res.printedAreaCheck.rooms} кімнат)`);
  if (res.areaCalibration) console.log(`калібрування площ: коеф. ${res.areaCalibration.factor} (кластер ${res.areaCalibration.used} з ${res.areaCalibration.total} кімнат)${res.areaCalibration.applied ? " — застосовано" : " — не застосовано"}`);
  for (const a of res.apartments) {
    console.log(`${a.id.padEnd(8)} ${a.areaM2.toFixed(1).padStart(6)} м²  [${a.confidence}]  кімнат: ${a.rooms.length}  ${a.rooms.map((r) => `${r.labels.join("+") || "?"}:${r.areaM2}`).join(", ")}`);
    for (const n of a.notes) console.log(`          · ${n}`);
    csv.push([i + 1, a.id, a.areaM2, a.confidence, a.rooms.length, `"${a.notes.join(" | ").replace(/"/g, "'")}"`].join(","));
  }
  for (const w of res.warnings) console.log(`⚠ ${w}`);
  console.log("виключено:", res.excluded.slice(0, 12).map((e) => `${e.label} ${e.areaM2}м² (${e.reason})`).join("; "));
}
fs.writeFileSync(path.join(outDir, `${base}_areas.csv`), csv.join("\n"));
await terminateOcr();
