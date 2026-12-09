import sharp from "sharp";
import { close, dilate, fillHoles, label, open, withCrop } from "./morph";
import { ocr, type OcrLine } from "./ocr";
import { drawText, fillRect, textSize } from "./font";
import { detectStairs, type StairZone } from "./stairs";
import { inkThreshold, paperLevel, toLum } from "./ink";
import { areaCorrection, estimateAreaFactor, MAX_DEVIATION, type AreaSample } from "./calibrate";
import { refineOwners } from "./refine";
import { detectRotatedClusters, refineClusterAngle, fwd, inv, inside, rectFromPoints, sampleFrame, type Rect, type RotatedCluster } from "./rotate";
import { COMMON_WORDS, KITCHEN_WORDS, OUTDOOR_WORDS, fuzzyMatch, matchesAny, normalize } from "./text";
import type { PlanSource, RgbImage } from "./imageio";
import { tr, type MsgKey } from "./i18n/msg";
import type { AnalyzeOptions, ApartmentResult, PlanResult, Region, RoomInfo, ScaleInfo } from "./types";

/** px на метр, у якому працює геометрія (достатньо для стін 10–30 см і дверей ~0.9 м). */
const GEOM_PX_PER_M = 40;
/** Скільки найбільших повернутих кластерів стін аналізуємо окремо. */
const MAX_ROTATED_CLUSTERS = 4;
/** px на метр для OCR і для картинки-результату. */
const OCR_PX_PER_M = 70;
const MAX_OCR_PIXELS = 26e6;
/** Вузол, що торкається краю кадру і більший за це, вважаємо «зовнішнім простором». */
const OUTSIDE_MIN_M2 = 150;

const PALETTE: [number, number, number][] = [
  [230, 25, 75],
  [60, 120, 230],
  [60, 180, 75],
  [245, 130, 48],
  [145, 30, 180],
  [0, 170, 190],
  [240, 220, 20],
  [240, 50, 230],
  [128, 128, 0],
  [0, 128, 128],
  [170, 110, 40],
  [90, 90, 90],
];

/** Словник слів-кімнат, щоб відсіяти OCR-сміття зі штрихувань. */
const ROOM_VOCAB = [
  "ZIMMER", "ESSZIMMER", "WOHNZIMMER", "SCHLAFZIMMER", "KINDERZIMMER", "KUCHE", "BAD", "WC", "DU", "VORPLATZ",
  "STUDIO", "ENTREE", "GARD", "GARDEROBE", "FLUR", "GANG", "DIELE", "WOHNEN", "ESSEN", "REDUIT", "ABSTELLRAUM",
  "KELLER", "ESTRICH", "BALKON", "LOGGIA", "TERRASSE", "TREPPENHAUS", "GESCHOSSPODEST", "PODEST", "SITZPLATZ",
  "ROOM", "KITCHEN", "BATH", "BEDROOM", "LIVING", "HALL", "CORRIDOR",
];

interface Word {
  text: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  conf: number;
}

interface Node {
  id: number;
  areaPx: number;
  touchesBorder: boolean;
  words: string[]; // нормалізовані слова словника
  isKitchen: boolean;
  kitchenCount: number;
  isCommonLabel: boolean;
  isOutdoorLabel: boolean;
  hasLabel: boolean;
  printedSum: number;
  printedCount: number;
  extra?: "separator";
}

export interface AnalyzeContext {
  src: PlanSource;
  opts: AnalyzeOptions;
}

export function resolveScale(src: PlanSource, opts: AnalyzeOptions): { scale: ScaleInfo; paperScale: number; native?: number; warnings: string[] } {
  const warnings: string[] = [];
  const T = (key: MsgKey, params?: Record<string, string | number>) => tr(opts.locale, key, params);
  if (src.kind === "pdf" && src.pageMm) {
    let paperScale = opts.paperScale;
    let description = T("scalePdf", { w: src.pageMm.w.toFixed(0), h: src.pageMm.h.toFixed(0), scale: opts.paperScale, m: (opts.paperScale / 1000).toFixed(2) });
    let source: ScaleInfo["source"] = "pdf-paper";
    if (opts.manualPxPerMeter) {
      // px тут = pt сторінки PDF
      paperScale = 1 / (opts.manualPxPerMeter * (25.4 / 72 / 1000));
      source = "manual";
      description = T("scaleManualPdf", { pt: opts.manualPxPerMeter.toFixed(2) });
    }
    return { scale: { pxPerMeter: GEOM_PX_PER_M, source, description }, paperScale, warnings };
  }
  // растрове зображення
  let native: number | undefined = opts.manualPxPerMeter;
  let source: ScaleInfo["source"] = "manual";
  let description = native ? T("scaleManualImage", { px: native.toFixed(1) }) : "";
  if (!native) {
    native = src.nativePxPerMeter(opts.paperScale, opts.dpi) ?? undefined;
    if (native) {
      source = "image-dpi";
      const dpi = opts.dpi ?? Math.round(native * opts.paperScale * 25.4 / 1000);
      const origin = opts.dpi == null ? T("imageMetadata") : "";
      description = T("scaleDpi", { dpi, origin, scale: opts.paperScale, px: native.toFixed(1) });
    }
  }
  if (!native) {
    native = ((150 / 25.4) * 1000) / opts.paperScale;
    source = "image-dpi";
    description = T("scaleDpiUnknown", { scale: opts.paperScale });
    warnings.push(T("warnNoDpi"));
  }
  return { scale: { pxPerMeter: GEOM_PX_PER_M, source, description }, paperScale: opts.paperScale, native, warnings };
}

interface FrameApt {
  result: ApartmentResult;
  /** центроїд і позиція підпису в геометричних пікселях кадру */
  cx: number;
  cy: number;
  labelGx: number;
  labelGy: number;
}
interface FrameOut {
  w: number;
  h: number;
  /** розмір карти власників (роздільність відображення) */
  dw: number;
  dh: number;
  /** індекс квартири на піксель кадру у роздільності відображення, -1 = ніхто */
  owner: Int16Array;
  /** індекс кімнати (позиція в ApartmentResult.rooms; після останньої — приєднані комірки) на піксель кадру */
  room: Int16Array;
  cutWallOwner: Int16Array;
  bayInterior: Uint8Array;
  /** сегменти кімнат кожної квартири -> індекс «грубої» кімнати (підписи), -1 = немає */
  segCoarse: number[][];
  apts: FrameApt[];
  excluded: PlanResult["excluded"];
  warnings: string[];
  printedAreaCheck?: PlanResult["printedAreaCheck"];
  walls: Uint8Array;
  stairZones: StairZone[];
}

async function analyzeFrame(geo: RgbImage, disp: RgbImage, opts: AnalyzeOptions, pairAngle?: number): Promise<FrameOut> {
  const G = GEOM_PX_PER_M;
  const warnings: string[] = [];
  const T = (key: MsgKey, params?: Record<string, string | number>) => tr(opts.locale, key, params);
  const { width: w, height: h } = geo;

  // ---------- 1. «стіни» = великі зв'язні структури чорнила ----------
  const lum = toLum(geo);
  const paper = paperLevel(lum);
  const thr = inkThreshold(lum);
  const ink = new Uint8Array(w * h);
  for (let i = 0; i < ink.length; i++) ink[i] = lum[i] < thr ? 1 : 0;
  const il = label(ink, w, h, 1);
  const minExt = 1.6 * G;
  const walls = new Uint8Array(w * h);
  for (let i = 0; i < walls.length; i++) {
    const id = il.labels[i];
    if (!id) continue;
    const b = il.boxes[id];
    if (Math.max(b[2] - b[0], b[3] - b[1]) >= minExt) walls[i] = 1;
  }
  // Основний кадр: перегородки квартир, що заходять у діагональне крило, йдуть уздовж його стін.
  const wingAngles =
    pairAngle === undefined && opts.detectRotated
      ? detectRotatedClusters(walls, w, h, G)
          .sort((a, b) => b.pts.length - a.pts.length)
          .slice(0, MAX_ROTATED_CLUSTERS)
          .map((cluster) => refineClusterAngle(cluster, w, h))
      : [];

  // ---------- 2. закриваємо прорізи й виділяємо кімнати ----------
  const rClose = (opts.maxOpeningM / 2) * G;
  const closed = close(walls, w, h, rClose);
  const free = new Uint8Array(w * h);
  for (let i = 0; i < free.length; i++) free[i] = closed[i] ? 0 : 1;
  const seeds = label(free, w, h, 1);
  const minPx = opts.minRoomM2 * G * G;

  // розширюємо вузли у вільний простір оригінальної маски (повертає округлені кути)
  const nid = new Int32Array(w * h);
  {
    const queue = new Int32Array(w * h);
    let qh = 0,
      qt = 0;
    for (let i = 0; i < nid.length; i++) {
      const id = seeds.labels[i];
      if (id && seeds.areas[id] >= minPx) {
        nid[i] = id;
        queue[qt++] = i;
      }
    }
    while (qh < qt) {
      const p = queue[qh++];
      const x = p % w;
      const y = (p - x) / w;
      const id = nid[p];
      if (x > 0 && !nid[p - 1] && !walls[p - 1]) { nid[p - 1] = id; queue[qt++] = p - 1; }
      if (x < w - 1 && !nid[p + 1] && !walls[p + 1]) { nid[p + 1] = id; queue[qt++] = p + 1; }
      if (y > 0 && !nid[p - w] && !walls[p - w]) { nid[p - w] = id; queue[qt++] = p - w; }
      if (y < h - 1 && !nid[p + w] && !walls[p + w]) { nid[p + w] = id; queue[qt++] = p + w; }
    }
  }

  const nodes = new Map<number, Node>();
  const nodeAreaPx = new Map<number, number>();
  for (let i = 0; i < nid.length; i++) if (nid[i]) nodeAreaPx.set(nid[i], (nodeAreaPx.get(nid[i]) ?? 0) + 1);
  for (let id = 1; id <= seeds.count; id++) {
    if (seeds.areas[id] < minPx) continue;
    nodes.set(id, {
      id,
      areaPx: nodeAreaPx.get(id) ?? seeds.areas[id],
      touchesBorder: false,
      words: [],
      isKitchen: false,
      kitchenCount: 0,
      isCommonLabel: false,
      isOutdoorLabel: false,
      hasLabel: false,
      printedSum: 0,
      printedCount: 0,
    });
  }
  for (let x = 0; x < w; x++) {
    for (const y of [0, h - 1]) {
      const id = seeds.labels[y * w + x];
      if (nodes.has(id)) nodes.get(id)!.touchesBorder = true;
    }
  }
  for (let y = 0; y < h; y++) {
    for (const x of [0, w - 1]) {
      const id = seeds.labels[y * w + x];
      if (nodes.has(id)) nodes.get(id)!.touchesBorder = true;
    }
  }

  // ---------- 3. ребра графа: «мости» закриття між різними кімнатами ----------
  const delta = new Uint8Array(w * h);
  for (let i = 0; i < delta.length; i++) delta[i] = closed[i] && !walls[i] ? 1 : 0;
  const dl = label(delta, w, h, 1);
  const blobNodes = new Map<number, Set<number>>();
  for (let p = 0; p < delta.length; p++) {
    const b = dl.labels[p];
    if (!b) continue;
    const x = p % w;
    const y = (p - x) / w;
    const nb = [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, y > 0 ? p - w : -1, y < h - 1 ? p + w : -1];
    for (const q of nb) {
      if (q < 0) continue;
      const id = seeds.labels[q];
      if (id && nodes.has(id)) {
        let s = blobNodes.get(b);
        if (!s) blobNodes.set(b, (s = new Set()));
        s.add(id);
      }
    }
  }
  const buildAdj = (isCand?: (id: number) => boolean) => {
    const a = new Map<number, Set<number>>();
    for (const id of nodes.keys()) a.set(id, new Set());
    for (const s of blobNodes.values()) {
      // вузли, що не є кандидатами (спільні зони, зовнішній простір), у графі квартир не беруть участі
      const arr = isCand ? [...s].filter(isCand) : [...s];
      for (let i = 0; i < arr.length; i++)
        for (let j = i + 1; j < arr.length; j++) {
          a.get(arr[i])!.add(arr[j]);
          a.get(arr[j])!.add(arr[i]);
        }
    }
    return a;
  };
  let adj = buildAdj();
  const adjAll = adj;

  // ---------- 4. OCR: підписи кімнат і надруковані площі ----------
  let lines: OcrLine[] = [];
  let ocrFailed = false;
  const k = disp.width / w;
  if (opts.ocr) {
    try {
      lines = await ocr(disp);
    } catch (e) {
      ocrFailed = true;
      warnings.push(T("ocrUnavailable", { error: (e as Error).message }));
    }
  }
  const commonPts: { x: number; y: number }[] = [];

  // ---------- 4a. «протікання»: у гігантський зовнішній вузол потрапили підписані кімнати (відкритий бік) ----------
  {
    const centers: { x: number; y: number }[] = [];
    for (const line of lines)
      for (const wd of line.words) {
        if (wd.conf < 45) continue;
        const clean = normalize(wd.text).replace(/[^A-ZА-ЯІЇЄ]/g, "");
        if (clean.length < 3) continue;
        if (ROOM_VOCAB.some((v) => fuzzyMatch(clean, v)) || matchesAny(clean, KITCHEN_WORDS))
          centers.push({ x: (wd.x0 + wd.x1) / 2 / k, y: (wd.y0 + wd.y1) / 2 / k });
      }
    const bigIds = new Set<number>();
    for (const c of centers) {
      const id = nid[Math.min(h - 1, Math.max(0, Math.floor(c.y))) * w + Math.min(w - 1, Math.max(0, Math.floor(c.x)))];
      const n = id ? nodes.get(id) : undefined;
      if (n && n.touchesBorder && n.areaPx / (G * G) > OUTSIDE_MIN_M2) bigIds.add(id);
    }
    if (bigIds.size) {
      const R = Math.round(9 * G);
      // для кожного пікселя: чи є стіна в межах R у всіх чотирьох напрямках
      const hit = new Uint8Array(w * h);
      const cnt = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        let last = -1e9;
        for (let x = 0; x < w; x++) { if (walls[y * w + x]) last = x; else if (x - last <= R) cnt[y * w + x]++; }
        last = 1e9;
        for (let x = w - 1; x >= 0; x--) { if (walls[y * w + x]) last = x; else if (last - x <= R) cnt[y * w + x]++; }
      }
      for (let x = 0; x < w; x++) {
        let last = -1e9;
        for (let y = 0; y < h; y++) { if (walls[y * w + x]) last = y; else if (y - last <= R) cnt[y * w + x]++; }
        last = 1e9;
        for (let y = h - 1; y >= 0; y--) { if (walls[y * w + x]) last = y; else if (last - y <= R) cnt[y * w + x]++; }
      }
      void hit;
      if (process.env.DEBUG_CNT) { const dbg = Buffer.alloc(w * h * 3); for (let p = 0; p < w * h; p++) { const v = walls[p] ? 0 : 60 + cnt[p] * 48; dbg[p*3] = v; dbg[p*3+1] = nid[p] ? v : 0; dbg[p*3+2] = v; } await sharp(dbg, { raw: { width: w, height: h, channels: 3 } }).png().toFile(process.env.DEBUG_CNT); }
      for (const bid of bigIds) {
        const inner = new Uint8Array(w * h);
        for (let p = 0; p < inner.length; p++) if (nid[p] === bid && cnt[p] >= 3) inner[p] = 1;
        const op = withCrop(inner, w, h, Math.round(0.5 * G) + 2, (m, cw, ch) => open(m, cw, ch, Math.round(0.4 * G)));
        const cl = withCrop(op, w, h, Math.round(1.5 * G) + 2, (m, cw, ch) => close(m, cw, ch, Math.round(1.5 * G)));
        for (let p = 0; p < cl.length; p++) if (nid[p] !== bid) cl[p] = 0;
        const lb = label(cl, w, h, 1);
        const keep = new Set<number>();
        for (const c of centers) {
          const q = Math.min(h - 1, Math.max(0, Math.floor(c.y))) * w + Math.min(w - 1, Math.max(0, Math.floor(c.x)));
          if (lb.labels[q] && lb.areas[lb.labels[q]] >= 4 * G * G) keep.add(lb.labels[q]);
        }
        const outer = nodes.get(bid)!;
        for (const l of keep) {
          const newId = 1_000_000 + bid * 100 + l;
          let a = 0;
          for (let p = 0; p < lb.labels.length; p++) if (lb.labels[p] === l) { nid[p] = newId; a++; }
          outer.areaPx -= a;
          nodes.set(newId, { id: newId, areaPx: a, touchesBorder: false, words: [], isKitchen: false, kitchenCount: 0, isCommonLabel: false, isOutdoorLabel: false, hasLabel: false, printedSum: 0, printedCount: 0 });
          adj.set(newId, new Set());
          warnings.push(T("openSide", { area: round1(a / (G * G)) }));
        }
      }
      // вирізані вузли отримують ребра графа через ті самі «містки»-прорізи (двері до санвузла, кухні тощо)
      for (let p = 0; p < delta.length; p++) {
        const b = dl.labels[p];
        if (!b) continue;
        const x = p % w;
        for (const q of [p, x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w]) {
          if (q < 0 || q >= nid.length || nid[q] < 1_000_000) continue;
          let set = blobNodes.get(b);
          if (!set) blobNodes.set(b, (set = new Set()));
          set.add(nid[q]);
        }
      }
    }
  }

  const extraCommon = opts.commonKeywords.map((s) => s.toUpperCase());
  const printedRe = /B\.?\s?F\.?\s*[:;|]?\s*([0-9]{1,3}[.,]?[0-9]{0,2})\s*(?:m|rn|n|M)/i;
  for (const line of lines) {
    const gw: Word[] = line.words.map((wd) => ({ ...wd, x0: wd.x0 / k, y0: wd.y0 / k, x1: wd.x1 / k, y1: wd.y1 / k }));
    const nodeOfBox = (x0: number, y0: number, x1: number, y1: number): number => {
      const cnt = new Map<number, number>();
      for (let y = Math.max(0, Math.floor(y0)); y < Math.min(h, Math.ceil(y1)); y++)
        for (let x = Math.max(0, Math.floor(x0)); x < Math.min(w, Math.ceil(x1)); x++) {
          const id = nid[y * w + x];
          if (id) cnt.set(id, (cnt.get(id) ?? 0) + 1);
        }
      let best = 0,
        bc = 0;
      for (const [id, c] of cnt) if (c > bc) { best = id; bc = c; }
      return best;
    };
    for (const wd of gw) {
      if (wd.conf < 15) continue;
      const clean = normalize(wd.text).replace(/[^A-ZА-ЯІЇЄ]/g, "");
      if (clean.length < 2) continue;
      const vocab = ROOM_VOCAB.find((v) => fuzzyMatch(clean, v)) ?? (clean.length <= 3 ? ROOM_VOCAB.find((v) => v === clean) : undefined);
      const isCommon = matchesAny(clean, COMMON_WORDS) || extraCommon.some((e) => fuzzyMatch(clean, e));
      const isOutdoor = matchesAny(clean, OUTDOOR_WORDS);
      const isKitchen = matchesAny(clean, KITCHEN_WORDS);
      if (!vocab && !isCommon && !isOutdoor && !isKitchen) continue;
      // ключові слова (спільні зони/кухня/балкон) приймаємо й за низької впевненості OCR, решту — лише за ≥45
      if (wd.conf < 45 && !(isCommon || isOutdoor || isKitchen)) continue;
      if (isCommon) commonPts.push({ x: (wd.x0 + wd.x1) / 2, y: (wd.y0 + wd.y1) / 2 });
      const id = nodeOfBox(wd.x0, wd.y0, wd.x1, wd.y1);
      const node = nodes.get(id);
      if (process.env.DEBUG_GRAPH && (isCommon || isOutdoor)) console.log(`word ${wd.text} conf=${wd.conf.toFixed(0)} -> node ${id} ${node ? "" : "(missing)"} @(${Math.round(wd.x0)},${Math.round(wd.y0)})`);
      if (!node) continue;
      node.hasLabel = true;
      if (vocab && !node.words.includes(vocab)) node.words.push(vocab);
      if (isKitchen) { node.isKitchen = true; node.kitchenCount++; }
      if (isCommon) node.isCommonLabel = true;
      if (isOutdoor) node.isOutdoorLabel = true;
    }
    const m = line.text.match(printedRe);
    if (m) {
      let v = m[1].replace(",", ".");
      if (!v.includes(".") && v.length >= 2) v = v.slice(0, -1) + "." + v.slice(-1);
      const val = parseFloat(v);
      if (val > 0.5 && val < 200) {
        const b = gw.reduce((a, c) => ({ x0: Math.min(a.x0, c.x0), y0: Math.min(a.y0, c.y0), x1: Math.max(a.x1, c.x1), y1: Math.max(a.y1, c.y1) }), { x0: 1e9, y0: 1e9, x1: -1, y1: -1 });
        const id = nodeOfBox(b.x0, b.y0, b.x1, b.y1);
        const node = nodes.get(id);
        if (node) {
          node.printedSum += val;
          node.printedCount++;
          node.hasLabel = true;
        }
      }
    }
  }

  // ---------- 4b. сходові клітки (марші + площадка) ----------
  let stairMask: Uint8Array = new Uint8Array(w * h);
  let stairZones: StairZone[] = [];
  if (opts.detectStairs) {
    const st = detectStairs(walls, w, h, G, commonPts);
    stairMask = st.mask;
    stairZones = st.zones;
  }

  // усі сходи (також з підписом «Treppenhaus»): марші не є вузлами, тож їх комірки не можна «приєднувати» до квартир
  const allStairs = opts.detectStairs ? new Uint8Array(detectStairs(walls, w, h, G, []).mask) : new Uint8Array(w * h);
  for (let p = 0; p < allStairs.length; p++) if (stairMask[p]) allStairs[p] = 1;

  // ---------- 5. класифікація вузлів і групування у квартири ----------
  const excluded: PlanResult["excluded"] = [];
  const leaks: Node[] = [];
  const m2 = (px: number) => px / (G * G);
  const isCandidate = new Map<number, boolean>();
  for (const n of nodes.values()) {
    let reason: string | null = null;
    if (n.isOutdoorLabel && !n.isKitchen) reason = T("reasonOutdoor");
    else if (n.isCommonLabel) reason = T("reasonCommon");
    else if (n.touchesBorder && (!n.hasLabel || m2(n.areaPx) > OUTSIDE_MIN_M2)) {
      reason = T("reasonOutside");
      if (n.hasLabel && (n.words.length > 0 || n.isKitchen)) leaks.push(n);
    }
    else if (!n.hasLabel && !(adj.get(n.id)!.size > 0)) reason = T("reasonNoLabels");
    if (reason) {
      isCandidate.set(n.id, false);
      if (m2(n.areaPx) >= 3) excluded.push({ label: n.words.join(" / ") || T("nodeLabel", { id: n.id }), areaM2: round1(m2(n.areaPx)), reason });
    } else isCandidate.set(n.id, true);
  }

  adj = buildAdj((id) => isCandidate.get(id) === true);
  if (process.env.DEBUG_GRAPH) {
    const cen = new Map<number, { x: number; y: number; n: number }>();
    for (let p = 0; p < nid.length; p++) {
      const id = nid[p];
      if (!id) continue;
      const c = cen.get(id) ?? { x: 0, y: 0, n: 0 };
      c.x += p % w; c.y += Math.floor(p / w); c.n++;
      cen.set(id, c);
    }
    for (const n of nodes.values()) {
      const c = cen.get(n.id)!;
      console.log(`node ${n.id} @(${Math.round(c.x / c.n)},${Math.round(c.y / c.n)}) ${m2(n.areaPx).toFixed(1)}m2 cand=${isCandidate.get(n.id)} words=${n.words.join("+")} kit=${n.isKitchen} printed=${n.printedSum.toFixed(1)} adj=[${[...adj.get(n.id)!].join(",")}]`);
    }
  }
  const comps = components([...nodes.keys()].filter((id) => isCandidate.get(id)), adj);
  // розділяємо компоненти з кількома кухнями по «вузлу-розділювачу» (спільний коридор без дверей-підписів)
  const final: number[][] = [];
  const notesByComp = new Map<number[], string[]>();
  const queue: number[][] = [...comps];
  while (queue.length) {
    const comp = queue.pop()!;
    const kitchens = comp.filter((id) => nodes.get(id)!.isKitchen);
    if (kitchens.length < 2) {
      final.push(comp);
      continue;
    }
    let bestSep: number | null = null;
    let bestScore = Infinity;
    for (const v of comp) {
      if (nodes.get(v)!.isKitchen) continue;
      const rest = comp.filter((x) => x !== v);
      const sub = components(rest, adj);
      const withK = sub.filter((c) => c.some((id) => nodes.get(id)!.isKitchen)).length;
      if (withK >= 2) {
        // менший вузол і без «кімнатних» слів — ймовірніше спільний
        const nn = nodes.get(v)!;
        const roomy = nn.words.some((x) => ["ZIMMER", "WOHNZIMMER", "ESSZIMMER", "SCHLAFZIMMER", "BAD", "WC"].includes(x));
        const score = m2(nn.areaPx) + (roomy ? 1000 : 0);
        if (score < bestScore) { bestScore = score; bestSep = v; }
      }
    }
    if (bestSep == null) {
      final.push(comp);
      notesByComp.set(comp, [T("noteManyKitchensUnsplit", { n: kitchens.length })]);
      continue;
    }
    const sepNode = nodes.get(bestSep)!;
    sepNode.extra = "separator";
    isCandidate.set(bestSep, false);
    excluded.push({ label: sepNode.words.join(" / ") || T("nodeLabel", { id: bestSep }), areaM2: round1(m2(sepNode.areaPx)), reason: T("reasonSeparator") });
    for (const c of components(comp.filter((x) => x !== bestSep), adj)) queue.push(c);
  }

  // ---------- 6. площі, кольори, підписи ----------
  type Apt = { ids: number[]; areaPx: number; cx: number; cy: number; notes: string[] };
  const apts: Apt[] = [];
  for (const comp of final) {
    const labeled = comp.some((id) => nodes.get(id)!.hasLabel);
    const area = comp.reduce((s, id) => s + nodes.get(id)!.areaPx, 0);
    if (!labeled || m2(area) < 4) {
      for (const id of comp) excluded.push({ label: nodes.get(id)!.words.join(" / ") || T("nodeLabel", { id }), areaM2: round1(m2(nodes.get(id)!.areaPx)), reason: T("reasonSmallGroup") });
      continue;
    }
    apts.push({ ids: comp, areaPx: area, cx: 0, cy: 0, notes: notesByComp.get(comp) ? [...notesByComp.get(comp)!] : [] });
  }
  // центроїди (за найбільшим вузлом) і сортування зліва направо / згори вниз
  const idToApt = new Map<number, number>();
  const sums = new Map<number, { x: number; y: number; n: number }>();
  for (let p = 0; p < nid.length; p++) {
    const id = nid[p];
    if (!id) continue;
    const s = sums.get(id) ?? { x: 0, y: 0, n: 0 };
    s.x += p % w;
    s.y += Math.floor(p / w);
    s.n++;
    sums.set(id, s);
  }
  for (const a of apts) {
    let tx = 0, ty = 0, tn = 0;
    for (const id of a.ids) {
      const s = sums.get(id);
      if (!s) continue;
      tx += s.x; ty += s.y; tn += s.n;
    }
    a.cx = tx / tn;
    a.cy = ty / tn;
  }
  apts.sort((a, b) => a.cx - b.cx || a.cy - b.cy);
  apts.forEach((a, i) => a.ids.forEach((id) => idToApt.set(id, i)));

  // ---- маски квартир ----
  // 1) приміщення без вузьких «смуг» (порожнини стін, щілини вздовж ліній);
  // 2) меблі, сантехніка, тонкі перегородки (тонке чорнило поблизу приміщення) заливаються разом із кімнатою;
  // 3) закриття дрібних щілин і заповнення дірок. Товсті несучі стіни не зафарбовуються.
  const thickWalls = open(walls, w, h, 2);
  // «м'яке» чорнило: блідо-кольорові лінії (помаранчева сантехніка, сірі штрихи, шум скану)
  const softLevel = paper - 14;
  const soft = new Uint8Array(w * h);
  for (let i = 0; i < soft.length; i++) soft[i] = lum[i] < softLevel ? 1 : 0;
  const SLIVER_R = Math.round(0.14 * G); // ≈ 0.28 м
  const HULL_R = Math.round(0.35 * G);
  const ABSORB_DEPTH = Math.round(0.45 * G);
  const areasPx: number[] = [];
  const aptOwner = new Int16Array(w * h).fill(-1);
  // «ядра» квартир (вузли + приєднані комірки) для уточнення заливки на високій роздільності
  const baseOwner = new Int16Array(w * h).fill(-1);
  const queue2 = new Int32Array(w * h);
  const dist2 = new Uint16Array(w * h);
  // дрібні вузли, що не потрапили в жодну квартиру (кандидати на «санвузол/комору» при квартирі)
  const nodeBox = new Map<number, number[]>();
  for (let p = 0; p < nid.length; p++) {
    const id = nid[p];
    if (!id) continue;
    const x = p % w, y = (p - x) / w;
    const b = nodeBox.get(id);
    if (!b) nodeBox.set(id, [x, y, x, y]);
    else { if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; }
  }
  const inAnyApt = new Set<number>();
  for (const a of apts) for (const id of a.ids) inAnyApt.add(id);
  const smallFree: number[] = [];
  for (const n of nodes.values()) {
    if (inAnyApt.has(n.id) || n.isCommonLabel || n.isOutdoorLabel || n.touchesBorder) continue;
    if (n.areaPx / (G * G) > 8 || !nodeBox.has(n.id)) continue;
    smallFree.push(n.id);
  }
  const claimedSmall = new Set<number>();
  /** Чи потрапляє понад третина фігури (у рамці bb) у сходи. */
  const overlapsStairs = (bb: number[], inShape: (x: number, y: number) => boolean): boolean => {
    let tot = 0, st = 0;
    for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) if (inShape(x, y)) { tot++; if (allStairs[y * w + x]) st++; }
    return tot > 0 && st / tot > 0.33;
  };
  // замкнені «комірки» всередині зовнішнього вузла (санвузли, що через щілини сполучені із зовнішнім простором)
  const outsideIds = new Set<number>();
  for (const n of nodes.values()) if (n.touchesBorder && (!n.hasLabel || n.areaPx / (G * G) > OUTSIDE_MIN_M2)) outsideIds.add(n.id);
  const cellMask = new Uint8Array(w * h);
  {
    const enc = enclosure(walls, w, h, Math.round(3 * G));
    for (let p = 0; p < cellMask.length; p++) if (outsideIds.has(nid[p]) && enc[p] >= 4 && !stairMask[p]) cellMask[p] = 1;
  }
  const cellOpen = withCrop(cellMask, w, h, 8, (m, cw, ch) => open(m, cw, ch, 4));
  const cellLab = label(cellOpen, w, h, 1);
  const cellOk = new Set<number>();
  for (let id = 1; id <= cellLab.count; id++) if (cellLab.areas[id] >= 0.5 * G * G && cellLab.areas[id] <= 8 * G * G) cellOk.add(id);
  const claimedCell = new Set<number>();
  const NEAR_F = Math.round(0.45 * G);
  const islandMask = new Uint8Array(w * h);
  for (let p = 0; p < islandMask.length; p++) islandMask[p] = !walls[p] && !nid[p] && !stairMask[p] ? 1 : 0;
  const islandRaw = label(islandMask, w, h, 1);
  const islandKeep = new Uint8Array(w * h);
  {
    const thick = withCrop(islandMask, w, h, 8, (m, cw, ch) => open(m, cw, ch, 6));
    const okId = new Set<number>();
    for (let p = 0; p < thick.length; p++) if (thick[p]) okId.add(islandRaw.labels[p]);
    for (let p = 0; p < islandKeep.length; p++) {
      const il = islandRaw.labels[p];
      if (il && okId.has(il) && islandRaw.areas[il] >= 0.15 * G * G && islandRaw.areas[il] <= 2.0 * G * G) islandKeep[p] = 1;
    }
  }
  const islandLab = label(islandKeep, w, h, 1);
  apts.forEach((a, i) => {
    const base = new Uint8Array(w * h);
    const ids = new Set(a.ids);
    for (let p = 0; p < nid.length; p++) if (ids.has(nid[p]) && !stairMask[p]) { base[p] = 1; if (baseOwner[p] < 0) baseOwner[p] = i; }
    const opened = withCrop(base, w, h, SLIVER_R + 2, (m, cw, ch) => open(m, cw, ch, SLIVER_R));
    // «оболонка» приміщень: заповнюємо щілини до ~0.7 м і дірки; усе поза нею (зовнішній бік стін, шум скану) не фарбуємо
    const hull0 = withCrop(opened, w, h, HULL_R + 2, (m, cw, ch) => close(m, cw, ch, HULL_R));
    const hull = fillHoles(hull0, w, h);
    for (let p = 0; p < hull.length; p++) if ((thickWalls[p] && !opened[p]) || stairMask[p]) hull[p] = 0;
    // чорнило всередині оболонки (меблі, сантехніка, тонкі перегородки) «підтягуємо» до кімнати
    dist2.fill(0);
    let qh = 0, qt = 0;
    const painted = new Uint8Array(opened);
    for (let p = 0; p < painted.length; p++) if (painted[p]) queue2[qt++] = p;
    while (qh < qt) {
      const p = queue2[qh++];
      const d = dist2[p];
      if (d >= ABSORB_DEPTH) continue;
      const x = p % w, y = (p - x) / w;
      const tryPush = (q: number) => {
        if (!painted[q] && hull[q] && (walls[q] || soft[q])) {
          painted[q] = 1;
          dist2[q] = d + 1;
          queue2[qt++] = q;
        }
      };
      if (x > 0) tryPush(p - 1);
      if (x < w - 1) tryPush(p + 1);
      if (y > 0) tryPush(p - w);
      if (y < h - 1) tryPush(p + w);
    }
    // дрібні щілини між зафарбованими фрагментами (наприклад, порожнина тонкої перегородки)
    const closed2 = withCrop(painted, w, h, 14, (m, cw, ch) => close(m, cw, ch, 10));
    for (let p = 0; p < closed2.length; p++) if (!hull[p]) closed2[p] = 0;
    const f = fillHoles(withCrop(closed2, w, h, 2, (m) => m), w, h);
    // меблі та сантехніка: «острівці» вільного простору всередині контурів (ванна, раковина, унітаз, плита)
    // не потрапляють у вузли (замалі), тому додаємо ті, що впритул прилягають до цієї квартири, разом з контуром
    {
      const grown = withCrop(f, w, h, NEAR_F + 2, (m, cw, ch) => dilate(m, cw, ch, NEAR_F));
      const seen = new Set<number>();
      const add = new Uint8Array(w * h);
      let any = false;
      for (let p = 0; p < grown.length; p++) {
        if (!grown[p]) continue;
        const il = islandLab.labels[p];
        if (il && !seen.has(il)) {
          seen.add(il);
          // острівець належить квартирі з найбільшим дотиком
          const [bx0, by0, bx1, by1] = islandLab.boxes[il];
          let touch = 0, tot = 0;
          for (let y = by0; y <= by1; y++) for (let x = bx0; x <= bx1; x++) if (islandLab.labels[y * w + x] === il) { tot++; if (grown[y * w + x]) touch++; }
          if (touch / tot < 0.05) continue;
          // навколо предмета кімната має бути принаймні з трьох боків (інакше це порожнина стіни, лоджія тощо)
          const side = (xa: number, ya: number, xb: number, yb: number) => {
            let hit = 0, n = 0;
            for (let y = Math.max(0, ya); y <= Math.min(h - 1, yb); y++) for (let x = Math.max(0, xa); x <= Math.min(w - 1, xb); x++) { n++; if (f[y * w + x]) hit++; }
            return n > 0 && hit / n > 0.25;
          };
          const m = NEAR_F;
          const sides = +side(bx0 - m, by0, bx0 - 1, by1) + +side(bx1 + 1, by0, bx1 + m, by1) + +side(bx0, by0 - m, bx1, by0 - 1) + +side(bx0, by1 + 1, bx1, by1 + m);
          if (sides < 2) continue;
          for (let y = by0; y <= by1; y++) for (let x = bx0; x <= bx1; x++) if (islandLab.labels[y * w + x] === il) add[y * w + x] = 1;
          any = true;
        }
      }
      if (any) {
        const ring = withCrop(add, w, h, 6, (m, cw, ch) => dilate(m, cw, ch, 3));
        for (let p = 0; p < f.length; p++) if (add[p]) f[p] = 1;
        for (let p = 0; p < f.length; p++) if (ring[p] && (walls[p] || soft[p]) && !stairMask[p]) f[p] = 1;
      }
    }
    // дрібні кімнати без підпису/зв'язків (санвузол, комора), що впритул прилягають до квартири, — її частина
    {
      const grown = withCrop(f, w, h, NEAR_F + 2, (m, cw, ch) => dilate(m, cw, ch, NEAR_F));
      for (const sid of smallFree) {
        const bb = nodeBox.get(sid)!;
        let ov = 0, tot = 0;
        for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) if (nid[y * w + x] === sid) { tot++; if (grown[y * w + x]) ov++; }
        if (tot === 0 || ov / tot < 0.3 || claimedSmall.has(sid)) continue;
        if (overlapsStairs(bb, (x, y) => nid[y * w + x] === sid)) continue;
        claimedSmall.add(sid);
        const mk = new Uint8Array(w * h);
        for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) if (nid[y * w + x] === sid) mk[y * w + x] = 1;
        const ring = withCrop(mk, w, h, 6, (m, cw, ch) => dilate(m, cw, ch, 3));
        for (let p = 0; p < f.length; p++) if (mk[p] || (ring[p] && (walls[p] || soft[p]) && !thickWalls[p] && !stairMask[p])) f[p] = 1;
        for (let p = 0; p < f.length; p++) if (mk[p] && baseOwner[p] < 0) baseOwner[p] = i;
      }
    }
    // замкнені комірки (санвузли) поряд із квартирою
    {
      const grown = withCrop(f, w, h, NEAR_F + 2, (m, cw, ch) => dilate(m, cw, ch, NEAR_F));
      for (const cid of cellOk) {
        if (claimedCell.has(cid)) continue;
        const bb = cellLab.boxes[cid];
        let ov = 0, tot = 0;
        for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) if (cellLab.labels[y * w + x] === cid) { tot++; if (grown[y * w + x]) ov++; }
        if (tot === 0 || ov / tot < 0.08) continue;
        if (overlapsStairs(bb, (x, y) => cellLab.labels[y * w + x] === cid)) continue;
        claimedCell.add(cid);
        const mk = new Uint8Array(w * h);
        for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) if (cellLab.labels[y * w + x] === cid) mk[y * w + x] = 1;
        const ring = withCrop(mk, w, h, 8, (m, cw, ch) => dilate(m, cw, ch, 5));
        for (let p = 0; p < f.length; p++) if (mk[p] || (ring[p] && (walls[p] || soft[p]) && !thickWalls[p] && !stairMask[p])) f[p] = 1;
        for (let p = 0; p < f.length; p++) if (mk[p] && baseOwner[p] < 0) baseOwner[p] = i;
      }
    }
    // залишки меблів: усе, що не є вузлом, конструктивною стіною чи сходами й опиняється всередині «замкнення» квартири (до ~1.6 м), — її заповнення
    {
      const R = Math.round(0.8 * G);
      const cl = withCrop(f, w, h, R + 2, (m, cw, ch) => close(m, cw, ch, R));
      for (let p = 0; p < f.length; p++) if (cl[p] && !f[p] && !nid[p] && !thickWalls[p] && !stairMask[p]) f[p] = 1;
    }
    let c = 0;
    for (let p = 0; p < f.length; p++)
      if (f[p]) {
        c++;
        if (aptOwner[p] < 0) aptOwner[p] = i;
      }
    areasPx.push(c);
  });

  // уламки без кухні й малої площі, що впритул межують з іншою квартирою, — це її кімната, відокремлена перегородкою
  {
    const NEAR = Math.round(0.5 * G);
    let changed = true;
    while (changed) {
      changed = false;
      for (let i = 0; i < apts.length; i++) {
        const kit = apts[i].ids.reduce((sum, x) => sum + nodes.get(x)!.kitchenCount, 0);
        if (kit > 0 || areasPx[i] / (G * G) >= 25) continue;
        const mine = new Uint8Array(w * h);
        for (let p = 0; p < mine.length; p++) if (aptOwner[p] === i) mine[p] = 1;
        const grown = withCrop(mine, w, h, NEAR + 2, (m, cw, ch) => dilate(m, cw, ch, NEAR));
        const touch = new Map<number, number>();
        for (let p = 0; p < grown.length; p++) {
          const o = aptOwner[p];
          if (grown[p] && o >= 0 && o !== i) touch.set(o, (touch.get(o) ?? 0) + 1);
        }
        let best = -1, bc = 0;
        for (const [o, c] of touch) if (c > bc) { best = o; bc = c; }
        if (best < 0 || bc < 0.6 * G * G) continue;
        for (let p = 0; p < mine.length; p++) if (mine[p]) aptOwner[p] = best;
        for (let p = 0; p < baseOwner.length; p++) if (baseOwner[p] === i) baseOwner[p] = best;
        apts[best].ids.push(...apts[i].ids);
        apts[best].notes.push(T("noteJoinedPartition", { area: round1(areasPx[i] / (G * G)) }));
        areasPx[best] += areasPx[i];
        apts.splice(i, 1);
        areasPx.splice(i, 1);
        for (let p = 0; p < aptOwner.length; p++) {
          if (aptOwner[p] > i) aptOwner[p]--;
          if (baseOwner[p] > i) baseOwner[p]--;
        }
        changed = true;
        break;
      }
    }
  }

  // ---- уточнення: заливка й площа з роздільності відображення ----
  const nodeMask = new Uint8Array(w * h);
  const exteriorMask = new Uint8Array(w * h);
  const exteriorIds = new Set([...outsideIds].filter((id) => {
    const node = nodes.get(id)!;
    return !node.isCommonLabel && !node.isOutdoorLabel;
  }));
  for (let p = 0; p < nodeMask.length; p++) {
    if (nid[p]) nodeMask[p] = 1;
    if (exteriorIds.has(nid[p])) exteriorMask[p] = 1;
  }
  const weakCore = apts.map((a) => a.ids.some((id) => id >= 1_000_000));
  const roomIdx = new Int16Array(w * h).fill(-1);
  for (let p = 0; p < roomIdx.length; p++) if (baseOwner[p] >= 0) roomIdx[p] = apts[baseOwner[p]].ids.indexOf(nid[p]);
  const refinedAll = refineOwners({ disp, gw: w, gh: h, G, baseOwner, nodeMask, exteriorMask, weakCore, roomIdx, pairAngle, wingAngles, roomsOf: apts.map((a) => a.ids.length), stairMask: allStairs, count: apts.length });
  const refined = refinedAll.owner;
  {
    const counts = new Float64Array(apts.length);
    for (let p = 0; p < refined.length; p++) if (refined[p] >= 0) counts[refined[p]]++;
    const kk = (disp.width / w) * (disp.height / h);
    // якщо уточнення не знайшло квартиру (малоймовірно), лишаємо грубу площу
    for (let i = 0; i < apts.length; i++) if (counts[i] > 0) areasPx[i] = counts[i] / kk;
  }

  // крос-перевірка масштабу за надрукованими площами
  const ratios: number[] = [];
  for (const n of nodes.values()) {
    if (isCandidate.get(n.id) && n.printedCount >= 1 && n.printedSum > 3 && !n.isOutdoorLabel) {
      const r = m2(n.areaPx) / n.printedSum;
      if (r > 0.3 && r < 3) ratios.push(r);
    }
  }
  let printedAreaCheck: PlanResult["printedAreaCheck"];
  if (ratios.length >= 3) {
    // Якщо масштаб хибний, ВСІ відношення зсуваються на один множник; частина кімнат може бути
    // розрізана/склеєна, тому шукаємо найщільніший кластер, а не просту медіану.
    let bestF = 1, bestN = 0;
    for (let f = 0.5; f <= 2.0; f *= 1.01) {
      const n = ratios.filter((r) => Math.abs(r / f - 1) < 0.06).length;
      if (n > bestN) { bestN = n; bestF = f; }
    }
    const cl = ratios.filter((r) => Math.abs(r / bestF - 1) < 0.06);
    cl.sort((a, b) => a - b);
    const cf = cl[Math.floor(cl.length / 2)];
    printedAreaCheck = { rooms: ratios.length, medianRatio: round3(cf), consistentRooms: bestN };
    if (bestN >= 3 && Math.abs(1 - cf) > 0.08)
      warnings.push(T("warnScaleMismatch", { ok: bestN, total: ratios.length, ratio: cf.toFixed(2), scale: opts.paperScale }));
    else if (bestN < Math.ceil(ratios.length / 2))
      warnings.push(T("warnFewMatch", { ok: bestN, total: ratios.length }));
  }

  if (leaks.length) {
    const kit = leaks.reduce((s, n) => s + (n.isKitchen ? 1 : 0), 0);
    const nWords = leaks.reduce((s, n) => s + n.words.length, 0);
    warnings.push(
      T("warnOpenContour", {
        labels: nWords,
        kitchens: kit ? T("openContourKitchens", { n: kit }) : "",
        opening: opts.maxOpeningM,
      }),
    );
  }

  // результат по квартирах
  const labelGeo: [number, number][] = [];
  const results: ApartmentResult[] = apts.map((a, i) => {
    const id = `A${i + 1}`;
    const rooms: RoomInfo[] = a.ids.map((nidv) => {
      const n = nodes.get(nidv)!;
      return {
        id: nidv,
        areaM2: round1(m2(n.areaPx)),
        labels: n.words,
        printedAreaM2: n.printedCount ? round1(n.printedSum) : undefined,
        kind: n.hasLabel ? "apartment" : "unlabeled",
      };
    });
    const notes = [...a.notes];
    const kit = a.ids.reduce((sum, x) => sum + nodes.get(x)!.kitchenCount, 0);
    let confidence: ApartmentResult["confidence"] = "high";
    if (!opts.ocr || ocrFailed) { confidence = "medium"; notes.push(T("noteNoOcr")); }
    if (kit === 0 && !ocrFailed) { confidence = confidence === "high" ? "medium" : confidence; notes.push(T("noteNoKitchen")); }
    if (kit > 1) { confidence = "low"; notes.push(T("noteManyKitchens", { n: kit })); }
    if (rooms.some((r) => r.kind === "unlabeled")) notes.push(T("noteUnlabeled"));
    if (m2(areasPx[i]) < 12) { confidence = "low"; notes.push(T("noteTiny")); }
    const mixed = new Set<number>();
    for (const idn of a.ids) for (const nb of adjAll.get(idn) ?? []) {
      const nn = nodes.get(nb)!;
      if (isCandidate.get(nb) === false && nn.isCommonLabel && nn.words.some((x) => x === "VORPLATZ" || x === "ENTREE")) mixed.add(nb);
    }
    if (mixed.size) {
      const est = [...mixed].reduce((sum, x) => sum + (nodes.get(x)!.printedSum || m2(nodes.get(x)!.areaPx)), 0);
      notes.push(T("noteVestibule", { area: round1(est), n: mixed.size }));
      if (confidence === "high") confidence = "medium";
    }
    const printedTotal = rooms.reduce((s, r) => s + (r.printedAreaM2 ?? 0), 0);
    const missingPrinted = rooms.filter((r) => r.printedAreaM2 == null).length;
    if (printedTotal > 0 && missingPrinted === 0) {
      const diff = (m2(areasPx[i]) - printedTotal) / printedTotal;
      notes.push(T("notePrintedSum", { total: round1(printedTotal), diff: (diff * 100).toFixed(1) }));
      if (Math.abs(diff) > 0.12) confidence = "low";
      else if (Math.abs(diff) > 0.08 && confidence === "high") confidence = "medium";
    }
    // позиція підпису — піксель найбільшого вузла, найближчий до центроїда
    const big = a.ids.reduce((b, c) => (nodes.get(c)!.areaPx > nodes.get(b)!.areaPx ? c : b));
    let bx = a.cx, by = a.cy, bd = Infinity;
    for (let p = 0; p < nid.length; p++) {
      if (nid[p] !== big) continue;
      const x = p % w, y = (p - x) / w;
      const d = (x - a.cx) ** 2 + (y - a.cy) ** 2;
      if (d < bd) { bd = d; bx = x; by = y; }
    }
    labelGeo[i] = [bx, by];
    return {
      id,
      color: PALETTE[i % PALETTE.length],
      areaM2: round1(m2(areasPx[i])),
      rooms,
      labelX: bx * k,
      labelY: by * k,
      confidence,
      notes,
    };
  });


  const apartments: FrameApt[] = results.map((r, i) => ({ result: r, cx: apts[i].cx, cy: apts[i].cy, labelGx: labelGeo[i][0], labelGy: labelGeo[i][1] }));
  return { w, h, dw: disp.width, dh: disp.height, owner: refined, room: refinedAll.room, cutWallOwner: refinedAll.cutWallOwner, bayInterior: refinedAll.bayInterior, segCoarse: refinedAll.segCoarse, apts: apartments, excluded, warnings, printedAreaCheck, walls, stairZones };
}

interface FrameRun {
  rect: Rect;
  out: FrameOut;
  angleDeg: number;
}

/** Підбираємо орієнтацію повернутого блоку: яка з 4 орієнтацій (psi + n·90°) дає найбільше розпізнаних слів. */
async function pickRect(dispMain: RgbImage, k: number, w: number, cluster: RotatedCluster, opts: AnalyzeOptions): Promise<{ rect: Rect; hits: number }> {
  const G = GEOM_PX_PER_M;
  const cands = [cluster.psi, cluster.psi + Math.PI / 2, cluster.psi - Math.PI / 2, cluster.psi + Math.PI];
  if (!opts.ocr) return { rect: rectFromPoints(cluster.pts, w, cluster.psi, 4.2 * G), hits: 0 };
  let best: { rect: Rect; hits: number } | null = null;
  for (const a of cands) {
    const rect = rectFromPoints(cluster.pts, w, a, 4.2 * G);
    const img = sampleFrame(dispMain, k, rect, Math.min(k, 55 / G));
    let hits = 0;
    try {
      const lines = await ocr(img);
      for (const l of lines)
        for (const wd of l.words) {
          if (wd.conf < 40) continue;
          const clean = normalize(wd.text).replace(/[^A-ZА-ЯІЇЄ]/g, "");
          if (clean.length >= 3 && (ROOM_VOCAB.some((v) => fuzzyMatch(clean, v)) || matchesAny(clean, KITCHEN_WORDS))) hits++;
        }
    } catch {
      /* OCR недоступний — лишаємо кут за стінами */
    }
    if (!best || hits > best.hits) best = { rect, hits };
    if (hits >= 10) break;
  }
  return best!;
}

/** Знаходить місце для підпису, не перекриваючи незалиті стіни. */
function placePlanLabel(
  cx: number, cy: number, bw: number, bh: number, W: number, H: number, radius: number, step: number,
  allowed: (p: number) => boolean,
): { x: number; y: number } | null {
  const left = Math.round(cx - bw / 2), top = Math.round(cy - bh / 2);
  let best: { x: number; y: number } | null = null;
  let bestDistance = Infinity;
  const search = (dx: number, dy: number) => {
    const x = left + dx, y = top + dy, distance = dx * dx + dy * dy;
    if (distance >= bestDistance || x < 0 || y < 0 || x + bw > W || y + bh > H) return;
    for (let row = y; row < y + bh; row++)
      for (let p = row * W + x; p < row * W + x + bw; p++) if (!allowed(p)) return;
    best = { x, y };
    bestDistance = distance;
  };
  search(0, 0);
  for (let d = step; d <= radius && d * d < bestDistance; d += step) {
    for (let i = -d; i <= d; i += step) {
      search(i, -d);
      search(i, d);
      if (Math.abs(i) !== d) { search(-d, i); search(d, i); }
    }
  }
  return best;
}

export async function analyzeRegion(
  src: PlanSource,
  region: Region | null,
  regionIndex: number,
  opts: AnalyzeOptions,
  idPrefix = "",
): Promise<PlanResult> {
  const { scale, paperScale, native, warnings } = resolveScale(src, opts);
  const T = (key: MsgKey, params?: Record<string, string | number>) => tr(opts.locale, key, params);
  const G = GEOM_PX_PER_M;
  const geoMain = await src.render(region, G, paperScale, native);
  const w = geoMain.width, h = geoMain.height;
  let pxm = OCR_PX_PER_M;
  const estPixels = (w * pxm * (h * pxm)) / (G * G);
  if (estPixels > MAX_OCR_PIXELS) pxm = Math.floor(pxm * Math.sqrt(MAX_OCR_PIXELS / estPixels));
  pxm = Math.max(pxm, G);
  const dispMain = await src.render(region, pxm, paperScale, native);
  const k = dispMain.width / w;

  const main = await analyzeFrame(geoMain, dispMain, opts);
  warnings.push(...main.warnings);

  // ---------- повернуті блоки (діагональні крила) ----------
  const runs: FrameRun[] = [];
  if (opts.detectRotated) {
    const clusters = detectRotatedClusters(main.walls, w, h, G).sort((a, b) => b.pts.length - a.pts.length).slice(0, MAX_ROTATED_CLUSTERS);
    for (const cl of clusters) {
      const { rect, hits } = await pickRect(dispMain, k, w, cl, opts);
      if (rect.w < 6 * G || rect.h < 6 * G) continue;
      const geoF = sampleFrame(dispMain, k, rect, 1);
      const dispF = sampleFrame(dispMain, k, rect, k);
      const pairAngle = refineClusterAngle(cl, w, h) - cl.psi;
      const out = await analyzeFrame(geoF, dispF, opts, pairAngle);
      const deg = Math.round(((rect.angle * 180) / Math.PI + 540) % 360 - 180);
      if (opts.ocr && hits < 3) out.warnings.push(tr(opts.locale, "warnRotatedFewLabels"));
      runs.push({ rect, out, angleDeg: deg });
    }
  }

  // ---------- об'єднання результатів ----------
  // rect — розширена область аналізу (з запасом 3 м); tight — «ядро» блоку: лише квартири з центром усередині нього належать блоку
  const tights = runs.map((r) => ({ ...r.rect, w: Math.max(1, r.rect.w - 6 * G), h: Math.max(1, r.rect.h - 6 * G) }));
  type Entry = { from: number; local: number; apt: FrameApt; mx: number; my: number };
  const entries: Entry[] = [];
  main.apts.forEach((a, i) => {
    if (!tights.some((t) => inside(t, a.cx, a.cy))) entries.push({ from: -1, local: i, apt: a, mx: a.cx, my: a.cy });
  });
  runs.forEach((r, ri) =>
    r.out.apts.forEach((a, i) => {
      const [mx, my] = inv(r.rect, a.cx, a.cy);
      if (!inside(tights[ri], mx, my)) return;
      a.result.notes.push(tr(opts.locale, "noteRotated", { angle: r.angleDeg }));
      entries.push({ from: ri, local: i, apt: a, mx, my });
    }),
  );
  entries.sort((a, b) => a.mx - b.mx || a.my - b.my);
  const mainMap = new Int16Array(main.apts.length).fill(-1);
  const runMap = runs.map((r) => new Int16Array(r.out.apts.length).fill(-1));
  entries.forEach((e, fi) => {
    if (e.from < 0) mainMap[e.local] = fi;
    else runMap[e.from][e.local] = fi;
  });
  // підсумкова мапа власників у пікселях відображення: основний кадр, поверх нього — повернуті блоки
  const W = dispMain.width, H = dispMain.height;
  const finalOwner = new Int16Array(W * H).fill(-1);
  const finalRoom = new Int16Array(W * H).fill(-1);
  const rotatedWalls = new Uint8Array(W * H);
  for (let p = 0; p < finalOwner.length; p++) {
    const o = main.owner[p];
    if (o >= 0) { finalOwner[p] = mainMap[o]; finalRoom[p] = main.room[p]; }
  }
  runs.forEach((r, ri) => {
    const cs = [inv(r.rect, 0, 0), inv(r.rect, r.rect.w, 0), inv(r.rect, 0, r.rect.h), inv(r.rect, r.rect.w, r.rect.h)];
    const xs = cs.map((c) => c[0] * k), ys = cs.map((c) => c[1] * k);
    const x0 = Math.max(0, Math.floor(Math.min(...xs))), x1 = Math.min(W - 1, Math.ceil(Math.max(...xs)));
    const y0 = Math.max(0, Math.floor(Math.min(...ys))), y1 = Math.min(H - 1, Math.ceil(Math.max(...ys)));
    const kF = r.out.dw / r.out.w;
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        const [u, v] = fwd(r.rect, (x + 0.5) / k, (y + 0.5) / k);
        const U = Math.floor(u * kF), V = Math.floor(v * kF);
        if (u < 0 || v < 0 || U >= r.out.dw || V >= r.out.dh) continue;
        const source = V * r.out.dw + U, target = y * W + x;
        const wall = r.out.cutWallOwner[source];
        if (wall >= 0 && runMap[ri][wall] >= 0) rotatedWalls[target] = 1;
        const lo = r.out.owner[source];
        if (lo >= 0 && runMap[ri][lo] >= 0) {
          finalOwner[target] = runMap[ri][lo];
          finalRoom[target] = r.out.room[source];
        }
      }
  });
  // Порожня смуга стіни з повернутого кадру має пріоритет над заливкою основного кадру.
  for (let p = 0; p < rotatedWalls.length; p++) {
    if (rotatedWalls[p] && !(main.bayInterior[p] && main.owner[p] >= 0 &&
        finalOwner[p] === mainMap[main.owner[p]])) {
      finalOwner[p] = -1;
      finalRoom[p] = -1;
    }
  }
  if (process.env.DUMP_OWNER) {
    // налагодження: сирі мапи власників/кімнат (Int16 LE) + розміри
    const fsm = await import("node:fs");
    fsm.writeFileSync(process.env.DUMP_OWNER, Buffer.concat([Buffer.from(Int32Array.of(W, H).buffer), Buffer.from(finalOwner.buffer), Buffer.from(finalRoom.buffer)]));
  }
  const cnt = new Float64Array(entries.length);
  for (let p = 0; p < finalOwner.length; p++) if (finalOwner[p] >= 0) cnt[finalOwner[p]]++;
  const pxPerM0 = G * Math.sqrt((W / w) * (H / h));
  // площі й центри кімнат: сума по пікселях заливки кожної кімнати окремо
  const segsOf = entries.map((e) => (e.from < 0 ? main.segCoarse[e.local] : runs[e.from].out.segCoarse[e.local]) ?? []);
  const nRooms = segsOf.map((sg) => sg.length + 1);
  const roomBase: number[] = [];
  nRooms.reduce((acc, n, i) => ((roomBase[i] = acc), acc + n), 0);
  const roomTotal = nRooms.reduce((a, b) => a + b, 0);
  const rCnt = new Float64Array(roomTotal), rSx = new Float64Array(roomTotal), rSy = new Float64Array(roomTotal);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const fi = finalOwner[y * W + x];
      if (fi < 0) continue;
      const k = roomBase[fi] + Math.min(finalRoom[y * W + x] < 0 ? nRooms[fi] - 1 : finalRoom[y * W + x], nRooms[fi] - 1);
      rCnt[k]++; rSx[k] += x; rSy[k] += y;
    }
  const rBest = new Float64Array(roomTotal).fill(Infinity), rPx = new Int32Array(roomTotal).fill(-1);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const fi = finalOwner[y * W + x];
      if (fi < 0) continue;
      const k = roomBase[fi] + Math.min(finalRoom[y * W + x] < 0 ? nRooms[fi] - 1 : finalRoom[y * W + x], nRooms[fi] - 1);
      const d = (x - rSx[k] / rCnt[k]) ** 2 + (y - rSy[k] / rCnt[k]) ** 2;
      if (d < rBest[k]) { rBest[k] = d; rPx[k] = y * W + x; }
    }
  // калібрування: однозначні кімнати з одним підписом і надрукованою площею
  const samples: AreaSample[] = [];
  entries.forEach((e, fi) => {
    segsOf[fi].forEach((ci, j) => {
      const src = ci >= 0 ? e.apt.result.rooms[ci] : undefined;
      if (!src || src.printedAreaM2 == null || src.labels.length !== 1) return;
      if (segsOf[fi].filter((c) => c === ci).length !== 1) return;
      samples.push({ measured: rCnt[roomBase[fi] + j] / (pxPerM0 * pxPerM0), printed: src.printedAreaM2 });
    });
  });
  const cal = opts.calibrate ? estimateAreaFactor(samples) : null;
  const printedAreaCheck = main.printedAreaCheck ?? runs.find((r) => r.out.printedAreaCheck)?.out.printedAreaCheck;
  const disagree = Boolean(cal && printedAreaCheck &&
    printedAreaCheck.consistentRooms > printedAreaCheck.rooms / 2 &&
    Math.abs(cal.factor / printedAreaCheck.medianRatio - 1) > 0.08);
  const correction = disagree ? 1 : areaCorrection(cal);
  const pxPerM = pxPerM0 / Math.sqrt(correction);
  const areaCalibration: PlanResult["areaCalibration"] = cal ? { factor: Math.round(cal.factor * 1000) / 1000, used: cal.used, total: cal.total, applied: correction !== 1 } : undefined;
  const roomM2 = (k: number) => Math.round((rCnt[k] / (pxPerM * pxPerM)) * 10) / 10;
  const results: ApartmentResult[] = entries.map((e, fi) => {
    const base = e.apt.result;
    const rooms: RoomInfo[] = segsOf[fi].map((ci, j) => {
      const src = ci >= 0 ? base.rooms[ci] : undefined;
      return { id: j, areaM2: roomM2(roomBase[fi] + j), labels: src?.labels ?? [], printedAreaM2: src?.printedAreaM2, kind: src?.kind ?? "unlabeled" };
    });
    const ex = roomBase[fi] + rooms.length;
    if (rCnt[ex] > 0) rooms.push({ id: rooms.length, areaM2: roomM2(ex), labels: [], kind: "unlabeled" });
    const r = { ...base, rooms };
    const areaM2 = Math.round((cnt[fi] / (pxPerM * pxPerM)) * 10) / 10;
    const [lx, ly] = e.from < 0 ? [e.apt.labelGx, e.apt.labelGy] : inv(runs[e.from].rect, e.apt.labelGx, e.apt.labelGy);
    return { ...r, id: `${idPrefix}A${fi + 1}`, color: PALETTE[fi % PALETTE.length], areaM2, labelX: lx * k, labelY: ly * k };
  });

  // ---------- розмальована картинка ----------
  const out = new Uint8Array(dispMain.data);
  for (let p = 0; p < finalOwner.length; p++) {
    const fi = finalOwner[p];
    if (fi < 0) continue;
    const c = PALETTE[fi % PALETTE.length];
    const o = p * 3;
    const lumv = (out[o] + out[o + 1] + out[o + 2]) / 3;
    const a = lumv > 170 ? 0.5 : 0.38;
    out[o] = (out[o] * (1 - a) + c[0] * a) | 0;
    out[o + 1] = (out[o + 1] * (1 - a) + c[1] * a) | 0;
    out[o + 2] = (out[o + 2] * (1 - a) + c[2] * a) | 0;
  }
  const fs = Math.max(2, Math.round(H / 420));
  const rfs = Math.max(2, fs - 2);
  const occupiedLabels = new Uint8Array(W * H);
  for (const [fi, r] of results.entries()) {
    const t1 = r.id;
    const t2 = `${r.areaM2.toFixed(1)} M2`;
    for (let f = fs; f >= 2; f--) {
      const s1 = textSize(t1, f * 2), s2 = textSize(t2, f);
      const bw = Math.max(s1.w, s2.w) + 8 * f, bh = s1.h + s2.h + 8 * f;
      const spot = placePlanLabel(r.labelX, r.labelY, bw, bh, W, H, 4 * pxPerM, f * 2,
        (p) => finalOwner[p] === fi);
      if (!spot) continue;
      const { x, y } = spot;
      r.labelX = x + bw / 2;
      r.labelY = y + bh / 2;
      for (let row = y; row < y + bh; row++) occupiedLabels.fill(1, row * W + x, row * W + x + bw);
      fillRect(out, W, H, x, y, bw, bh, [255, 255, 255], 0.88);
      fillRect(out, W, H, x, y, bw, 2 * f, r.color, 1);
      drawText(out, W, H, t1, x + Math.round((bw - s1.w) / 2), y + 4 * f, f * 2, [0, 0, 0]);
      drawText(out, W, H, t2, x + Math.round((bw - s2.w) / 2), y + 5 * f + s1.h, f, [0, 0, 0]);
      break;
    }
  }
  entries.forEach((_, fi) => {
    for (let j = 0; j < nRooms[fi]; j++) {
      const k = roomBase[fi] + j;
      if (rCnt[k] / (pxPerM * pxPerM) < 1.5) continue;
      const t = `${roomM2(k).toFixed(1)} M2`;
      for (let f = rfs; f >= 2; f--) {
        const sz = textSize(t, f);
        const bw = sz.w + 4 * f, bh = sz.h + 4 * f;
        const spot = placePlanLabel(rPx[k] % W, Math.floor(rPx[k] / W), bw, bh, W, H, 3 * pxPerM, f * 2,
          (p) => finalOwner[p] === fi && !occupiedLabels[p] &&
            (j === nRooms[fi] - 1 ? finalRoom[p] < 0 || finalRoom[p] >= j : finalRoom[p] === j));
        if (!spot) continue;
        const { x, y } = spot;
        fillRect(out, W, H, x, y, bw, bh, [255, 255, 255], 0.8);
        drawText(out, W, H, t, x + 2 * f, y + 2 * f, f, [0, 0, 0]);
        break;
      }
    }
  });
  const png = await sharp(Buffer.from(out.buffer, out.byteOffset, out.length), { raw: { width: W, height: H, channels: 3 } })
    .png({ compressionLevel: 6 })
    .toBuffer();

  // викиди за площею: у типовій секції квартири подібні, дуже велика майже завжди = злиття двох
  if (results.length >= 4) {
    const sorted = results.map((r) => r.areaM2).sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length / 2)];
    for (const r of results)
      if (r.areaM2 > 1.5 * med) {
        r.notes.push(T("noteSizeOutlier", { ratio: (r.areaM2 / med).toFixed(1), median: med }));
        r.confidence = "low";
      }
  }

  const excluded = [...main.excluded];
  runs.forEach((r, i) => {
    for (const e of r.out.excluded) excluded.push({ ...e, reason: `${e.reason} ${T("reasonRotatedSuffix", { n: i + 1 })}` });
    for (const wmsg of r.out.warnings) warnings.push(T("warnRotatedBlock", { n: i + 1, angle: r.angleDeg, message: wmsg }));
  });
  if (runs.length) warnings.push(T("warnRotatedFound", { n: runs.length, angles: runs.map((r) => r.angleDeg + "°").join(", ") }));
  const stairs = main.stairZones.length + runs.reduce((s, r) => s + r.out.stairZones.length, 0);
  if (stairs) warnings.push(T("warnStairs", { n: stairs }));
  if (cal && disagree && printedAreaCheck) {
    warnings.push(T("warnCalibDisagree", { factor: cal.factor.toFixed(3), ratio: printedAreaCheck.medianRatio }));
  } else if (cal && Math.abs(cal.factor - 1) > MAX_DEVIATION) {
    warnings.push(T("warnCalibFar", { factor: cal.factor.toFixed(3) }));
  }
  if (results.length === 0) warnings.push(T("warnNoApartments"));
  return {
    regionIndex,
    width: W,
    height: H,
    scale,
    apartments: results,
    excluded: excluded.sort((a, b) => b.areaM2 - a.areaM2),
    warnings,
    printedAreaCheck,
    areaCalibration,
    coloredPng: png.toString("base64"),
  };
}

const fwdInv = (r: Rect, u: number, v: number) => inv(r, u, v);


/** Для кожного пікселя: у скількох із 4 напрямків (←→↑↓) у межах R пікселів зустрічається стіна. */
function enclosure(walls: Uint8Array, w: number, h: number, R: number): Uint8Array {
  const cnt = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    let last = -1e9;
    for (let x = 0; x < w; x++) { if (walls[y * w + x]) last = x; else if (x - last <= R) cnt[y * w + x]++; }
    last = 1e9;
    for (let x = w - 1; x >= 0; x--) { if (walls[y * w + x]) last = x; else if (last - x <= R) cnt[y * w + x]++; }
  }
  for (let x = 0; x < w; x++) {
    let last = -1e9;
    for (let y = 0; y < h; y++) { if (walls[y * w + x]) last = y; else if (y - last <= R) cnt[y * w + x]++; }
    last = 1e9;
    for (let y = h - 1; y >= 0; y--) { if (walls[y * w + x]) last = y; else if (last - y <= R) cnt[y * w + x]++; }
  }
  return cnt;
}

function components(ids: number[], adj: Map<number, Set<number>>): number[][] {
  const set = new Set(ids);
  const seen = new Set<number>();
  const res: number[][] = [];
  for (const s of ids) {
    if (seen.has(s)) continue;
    const comp: number[] = [];
    const st = [s];
    seen.add(s);
    while (st.length) {
      const v = st.pop()!;
      comp.push(v);
      for (const u of adj.get(v) ?? []) if (set.has(u) && !seen.has(u)) { seen.add(u); st.push(u); }
    }
    res.push(comp);
  }
  return res;
}

const round1 = (x: number) => Math.round(x * 10) / 10;
const round3 = (x: number) => Math.round(x * 1000) / 1000;
