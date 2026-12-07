import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import type { RgbImage } from "./imageio";

export interface OcrWord {
  text: string;
  conf: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}
export interface OcrLine {
  text: string;
  words: OcrWord[];
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let workerPromise: Promise<any> | null = null;

function langDir(): string {
  // Не використовуємо require.resolve: бандлер (Turbopack) підміняє такі шляхи на службові рядки.
  const candidates = [
    process.env.TESSDATA_DIR,
    path.join(process.cwd(), "node_modules/@tesseract.js-data/deu/4.0.0_best_int"),
    path.join(process.cwd(), "node_modules/@tesseract.js-data/deu/4.0.0"),
  ].filter(Boolean) as string[];
  const found = candidates.find((d) => fs.existsSync(path.join(d, "deu.traineddata.gz")) || fs.existsSync(path.join(d, "deu.traineddata")));
  if (!found) throw new Error("OCR language data not found (node_modules/@tesseract.js-data/deu); run npm install or set TESSDATA_DIR");
  return found;
}

async function getWorker() {
  if (!workerPromise) {
    workerPromise = (async () => {
      const { createWorker } = await import("tesseract.js");
      const worker = await createWorker("deu", 1, { langPath: langDir(), gzip: true, cacheMethod: "none" });
      await worker.setParameters({ tessedit_pageseg_mode: "11" as never, preserve_interword_spaces: "1", user_defined_dpi: "200" as never });
      return worker;
    })();
  }
  return workerPromise;
}

export async function terminateOcr() {
  if (workerPromise) {
    const w = await workerPromise;
    await w.terminate();
    workerPromise = null;
  }
}

/** Розпізнає текст на зображенні. Координати слів — у пікселях цього зображення. */
export async function ocr(img: RgbImage): Promise<OcrLine[]> {
  const png = await sharp(Buffer.from(img.data.buffer, img.data.byteOffset, img.data.length), {
    raw: { width: img.width, height: img.height, channels: 3 },
  })
    .greyscale()
    .normalise()
    .png()
    .toBuffer();
  const worker = await getWorker();
  const { data } = await worker.recognize(png, {}, { blocks: true });
  const lines: OcrLine[] = [];
  for (const block of data.blocks ?? []) {
    for (const par of block.paragraphs ?? []) {
      for (const line of par.lines ?? []) {
        const words: OcrWord[] = (line.words ?? []).map((w: any) => ({
          text: String(w.text ?? "").trim(),
          conf: Number(w.confidence ?? 0),
          x0: w.bbox.x0,
          y0: w.bbox.y0,
          x1: w.bbox.x1,
          y1: w.bbox.y1,
        }));
        const clean = words.filter((w) => w.text);
        if (clean.length) lines.push({ text: clean.map((w) => w.text).join(" "), words: clean });
      }
    }
  }
  return lines;
}
