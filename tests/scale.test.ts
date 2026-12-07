import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import { resolveScale } from "../lib/analyze";
import { areaCorrection, estimateAreaFactor } from "../lib/calibrate";
import { openSource } from "../lib/imageio";
import { DEFAULT_OPTIONS } from "../lib/types";

test("raster scale uses embedded DPI unless overridden", async () => {
  const image = await sharp({ create: { width: 100, height: 100, channels: 3, background: "white" } })
    .withMetadata({ density: 300 })
    .png()
    .toBuffer();
  const source = await openSource(image, "plan.png");
  const embedded = resolveScale(source, DEFAULT_OPTIONS);
  assert.equal(embedded.native?.toFixed(6), "118.110236");
  assert.deepEqual(embedded.warnings, []);
  assert.equal(resolveScale(source, { ...DEFAULT_OPTIONS, dpi: 200 }).native?.toFixed(6), "78.740157");
  assert.equal(resolveScale(source, { ...DEFAULT_OPTIONS, dpi: 200, manualPxPerMeter: 90 }).native, 90);
});

test("raster scale warns when DPI is unavailable", async () => {
  const image = await sharp({ create: { width: 100, height: 100, channels: 3, background: "white" } })
    .png()
    .toBuffer();
  const source = await openSource(image, "plan.png");
  const scale = resolveScale(source, DEFAULT_OPTIONS);
  assert.equal(scale.native?.toFixed(6), "59.055118");
  assert.equal(scale.warnings.length, 1);
});

test("calibration requires broad agreement and rejects large scale changes", () => {
  const sample = (ratio: number) => ({ measured: 10 * ratio, printed: 10 });
  const minority = [...Array(4).fill(1.04), ...Array(30).fill(1.6)].map(sample);
  assert.equal(estimateAreaFactor(minority), null);

  const consensus = estimateAreaFactor([1.02, 1.02, 1.04, 1.04, 1.5, 1.6].map(sample));
  assert.deepEqual(consensus, { factor: 1.03, used: 4, total: 6 });
  assert.equal(areaCorrection(consensus), 1 / 1.03);
  assert.equal(areaCorrection(estimateAreaFactor([1.1, 1.1, 1.1, 1.1].map(sample))), 1);
});
