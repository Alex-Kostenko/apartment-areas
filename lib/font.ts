/** Крихітний растровий шрифт 5×7 — щоб малювати підписи без залежності від системних шрифтів. */
const G: Record<string, string[]> = {
  "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
  "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
  "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
  "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
  "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
  "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
  "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
  "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
  "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
  "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
  ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
  "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
  A: ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
  P: ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
  M: ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
  " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
};

export function textSize(text: string, scale: number) {
  return { w: (text.length * 6 - 1) * scale, h: 7 * scale };
}

export function drawText(
  rgb: Uint8Array,
  W: number,
  H: number,
  text: string,
  x: number,
  y: number,
  scale: number,
  color: [number, number, number],
) {
  let cx = x;
  for (const ch of text.toUpperCase()) {
    const g = G[ch] ?? G[" "];
    for (let gy = 0; gy < 7; gy++)
      for (let gx = 0; gx < 5; gx++)
        if (g[gy][gx] === "1")
          for (let sy = 0; sy < scale; sy++)
            for (let sx = 0; sx < scale; sx++) {
              const px = cx + gx * scale + sx;
              const py = y + gy * scale + sy;
              if (px < 0 || py < 0 || px >= W || py >= H) continue;
              const o = (py * W + px) * 3;
              rgb[o] = color[0];
              rgb[o + 1] = color[1];
              rgb[o + 2] = color[2];
            }
    cx += 6 * scale;
  }
}

export function fillRect(
  rgb: Uint8Array,
  W: number,
  H: number,
  x: number,
  y: number,
  w: number,
  h: number,
  color: [number, number, number],
  alpha = 1,
) {
  for (let yy = Math.max(0, y); yy < Math.min(H, y + h); yy++)
    for (let xx = Math.max(0, x); xx < Math.min(W, x + w); xx++) {
      const o = (yy * W + xx) * 3;
      rgb[o] = rgb[o] * (1 - alpha) + color[0] * alpha;
      rgb[o + 1] = rgb[o + 1] * (1 - alpha) + color[1] * alpha;
      rgb[o + 2] = rgb[o + 2] * (1 - alpha) + color[2] * alpha;
    }
}
