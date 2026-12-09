import assert from "node:assert/strict";
import { test } from "node:test";
import { parseEngine } from "../lib/engine";
import { pythonForm, toPlanResult } from "../lib/python/map";

// 1x1 PNG, then a fake 640x480 header: width/height live at bytes 16..24 of the IHDR chunk.
function pngBase64(width: number, height: number): string {
  const buf = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  buf.writeUInt32BE(13, 8);
  buf.write("IHDR", 12, "ascii");
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  return buf.toString("base64");
}

const sample = {
  ok: true,
  seconds: 3.2,
  scale: { px_per_m: 70, source: "pdf" },
  warnings: ["leak"],
  apartments: [
    { id: "A1", area_m2: 61.4, confidence: "medium", rooms: 5, color: [10, 20, 30], notes: ["n1"] },
    { id: "A2", area_m2: 80, confidence: "weird", rooms: 2, color: [1, 2], notes: [7] },
  ],
  colored_png: pngBase64(640, 480),
};

test("engine: only 'python' selects the Python backend", () => {
  assert.equal(parseEngine("python"), "python");
  assert.equal(parseEngine("ts"), "ts");
  assert.equal(parseEngine(null), "ts");
  assert.equal(parseEngine("PYTHON; rm -rf"), "ts");
});

test("toPlanResult maps the LSD response onto PlanResult", () => {
  const plan = toPlanResult(sample, 2, "P2-", "70 px/m");
  assert.equal(plan.regionIndex, 2);
  assert.equal(plan.width, 640);
  assert.equal(plan.height, 480);
  assert.equal(plan.scale.pxPerMeter, 70);
  assert.equal(plan.scale.description, "70 px/m");
  assert.deepEqual(plan.warnings, ["leak"]);
  assert.equal(plan.apartments.length, 2);
  const [a1, a2] = plan.apartments;
  assert.equal(a1.id, "P2-A1");
  assert.equal(a1.areaM2, 61.4);
  assert.equal(a1.confidence, "medium");
  assert.deepEqual(a1.color, [10, 20, 30]);
  assert.equal(a1.roomCount, 5);
  assert.deepEqual(a1.rooms, []);
  assert.equal(a2.confidence, "low", "unknown confidence falls back to low");
  assert.deepEqual(a2.color, [128, 128, 128], "malformed colour falls back to grey");
  assert.deepEqual(a2.notes, [], "non-string notes are dropped");
  assert.equal(plan.coloredPng, sample.colored_png);
});

test("toPlanResult rejects malformed responses", () => {
  assert.throws(() => toPlanResult({ ok: true }, 1, "", ""), /response/);
  assert.throws(() => toPlanResult(null, 1, "", ""), /response/);
  assert.throws(() => toPlanResult({ ...sample, colored_png: "bm90IGEgcG5n" }, 1, "", ""), /PNG/);
});

test("pythonForm carries the analysis options in the LSD service field names", () => {
  const file = new Blob([Buffer.from("%PDF-1.4")]);
  const fd = pythonForm(file, "plan.pdf", { x: 0.45, y: 0.055, w: 0.4, h: 0.415 }, {
    locale: "he",
    paperScale: 100,
    dpi: undefined,
    maxOpeningM: 1.3,
    ocr: false,
  });
  assert.equal(fd.get("region"), "0.45,0.055,0.4,0.415");
  assert.equal(fd.get("locale"), "he");
  assert.equal(fd.get("paper_scale"), "100");
  assert.equal(fd.get("dpi"), "");
  assert.equal(fd.get("max_opening_m"), "1.3");
  assert.equal(fd.get("ocr"), "off");
  assert.ok(fd.get("file") instanceof Blob);
  assert.equal(pythonForm(file, "a.png", null, { locale: "en", paperScale: 50, dpi: 300, maxOpeningM: 1, ocr: true }).get("region"), "");
});

test("Python response exposes separate measured and printed room areas", () => {
  const raw = {
    ...sample,
    apartments: [{
      ...sample.apartments[0],
      rooms: 2,
      unassigned_area_m2: 0.2,
      room_areas: [
        { id: 8, area_m2: 12.125, labels: ["Zimmer"], printed_area_m2: 12 },
        { id: 9, area_m2: 6.2, labels: [], printed_area_m2: null },
      ],
    }],
  };
  const [apt] = toPlanResult(raw, 0, "", "").apartments;
  assert.equal(apt.unassignedAreaM2, 0.2);
  assert.deepEqual(apt.rooms.map((room) => [room.id, room.areaM2, room.printedAreaM2]), [
    [8, 12.125, 12], [9, 6.2, undefined],
  ]);
});
