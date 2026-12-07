import * as mupdf from "mupdf";
import sharp from "sharp";
import type { Region } from "./types";

export interface RgbImage {
  width: number;
  height: number;
  /** RGB, 3 байти на піксель. */
  data: Uint8Array;
}

export interface PlanSource {
  kind: "pdf" | "image";
  /** Фізичний розмір сторінки в мм (для PDF) або null. */
  pageMm: { w: number; h: number } | null;
  /** Розмір «базового» зображення в px, відносно якого задано Region. */
  baseW: number;
  baseH: number;
  /** Рендер області з заданою кількістю px на метр реального світу (за масштабом креслення). */
  render(region: Region | null, pxPerMeter: number, paperScale: number, imageNativePxPerM?: number): Promise<RgbImage>;
  /** Невелике превʼю всієї сторінки. */
  preview(maxSide: number): Promise<Buffer>;
  /** px/м при виводі в «базовому» масштабі 1:1 (для зображень з відомим DPI). */
  nativePxPerMeter(paperScale: number, dpi?: number): number | null;
}

const PT_TO_MM = 25.4 / 72;

export async function openSource(buf: Buffer, filename: string): Promise<PlanSource> {
  const isPdf = /\.pdf$/i.test(filename) || buf.subarray(0, 5).toString() === "%PDF-";
  return isPdf ? openPdf(buf) : openImage(buf);
}

function openPdf(buf: Buffer): PlanSource {
  const doc = mupdf.Document.openDocument(buf, "application/pdf");
  const page = doc.loadPage(0);
  const [x0, y0, x1, y1] = page.getBounds();
  const wPt = x1 - x0;
  const hPt = y1 - y0;
  const pageMm = { w: wPt * PT_TO_MM, h: hPt * PT_TO_MM };

  async function renderScale(s: number, region: Region | null): Promise<RgbImage> {
    const pix = page.toPixmap(mupdf.Matrix.scale(s, s), mupdf.ColorSpace.DeviceRGB, false, true);
    const W = pix.getWidth();
    const H = pix.getHeight();
    const n = pix.getNumberOfComponents();
    let img = sharp(Buffer.from(pix.getPixels()), { raw: { width: W, height: H, channels: n as 3 } });
    if (region) {
      const left = Math.max(0, Math.floor(region.x * W));
      const top = Math.max(0, Math.floor(region.y * H));
      const width = Math.min(W - left, Math.max(8, Math.round(region.w * W)));
      const height = Math.min(H - top, Math.max(8, Math.round(region.h * H)));
      img = img.extract({ left, top, width, height });
    }
    const { data, info } = await img.raw().toBuffer({ resolveWithObject: true });
    return { width: info.width, height: info.height, data: new Uint8Array(data.buffer, data.byteOffset, data.length) };
  }

  return {
    kind: "pdf",
    pageMm,
    baseW: wPt,
    baseH: hPt,
    async render(region, pxPerMeter, paperScale) {
      // 1 pt = 25.4/72 мм на папері = 25.4/72/1000 * paperScale м у реальності
      const mPerPt = (PT_TO_MM / 1000) * paperScale;
      return renderScale(pxPerMeter * mPerPt, region);
    },
    async preview(maxSide) {
      const s = maxSide / Math.max(wPt, hPt);
      const pix = page.toPixmap(mupdf.Matrix.scale(s, s), mupdf.ColorSpace.DeviceRGB, false, true);
      return Buffer.from(pix.asPNG());
    },
    nativePxPerMeter() {
      return null;
    },
  };
}

async function openImage(buf: Buffer): Promise<PlanSource> {
  const meta = await sharp(buf).metadata();
  const baseW = meta.width!;
  const baseH = meta.height!;
  return {
    kind: "image",
    pageMm: null,
    baseW,
    baseH,
    async render(region, pxPerMeter, paperScale, imageNativePxPerM) {
      // поточний px/м вихідного зображення: заданий явно або з DPI
      const cur = imageNativePxPerM ?? (meta.density ? ((meta.density / 25.4) * 1000) / paperScale : null);
      let img = sharp(buf).rotate().removeAlpha().toColourspace("srgb");
      let width = baseW;
      let height = baseH;
      if (region) {
        const left = Math.max(0, Math.floor(region.x * baseW));
        const top = Math.max(0, Math.floor(region.y * baseH));
        width = Math.min(baseW - left, Math.max(8, Math.round(region.w * baseW)));
        height = Math.min(baseH - top, Math.max(8, Math.round(region.h * baseH)));
        img = img.extract({ left, top, width, height });
      }
      if (cur && Math.abs(cur - pxPerMeter) / pxPerMeter > 0.02) {
        const k = pxPerMeter / cur;
        img = img.resize(Math.max(8, Math.round(width * k)), Math.max(8, Math.round(height * k)), { kernel: "lanczos3" });
      }
      const { data, info } = await img.raw().toBuffer({ resolveWithObject: true });
      return { width: info.width, height: info.height, data: new Uint8Array(data.buffer, data.byteOffset, data.length) };
    },
    async preview(maxSide) {
      return sharp(buf).rotate().resize({ width: maxSide, height: maxSide, fit: "inside" }).png().toBuffer();
    },
    nativePxPerMeter(paperScale, dpi) {
      const d = dpi ?? meta.density;
      if (!d) return null;
      // px/мм на папері = dpi/25.4; у реальності мм*paperScale
      return ((d / 25.4) * 1000) / paperScale;
    },
  };
}
