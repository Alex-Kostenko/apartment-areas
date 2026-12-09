import assert from "node:assert/strict";
import { test } from "node:test";
import { doubleLineWalls, elongatedBayInteriors, pairedBays, refineOwners, windowBands } from "../lib/refine";
import { fwd, inv, refineClusterAngle } from "../lib/rotate";

test("refinement recovers fixtures while preserving partitions and common space", () => {
  const width = 240, height = 300, pixels = width * height;
  const data = new Uint8Array(pixels * 3).fill(255);
  const baseOwner = new Int16Array(pixels).fill(-1);
  const nodeMask = new Uint8Array(pixels);
  const stairMask = new Uint8Array(pixels);

  // Two room cores surround the fixture strip. A partition runs down its middle.
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      if (x < 20 || x >= 220 || y < 20 || y >= 280) nodeMask[p] = 1;
      else if (x < 98 || x >= 142 || y >= 240) baseOwner[p] = 0;
      if (x >= 113 && x < 119 && y >= 20 && y < 240) data.fill(0, 3 * p, 3 * p + 3);
      if (x >= 100 && x < 107 && y >= 175 && y < 195) stairMask[p] = 1;
    }
  }

  const { owner, room } = refineOwners({
    disp: { width, height, data }, gw: width, gh: height, G: 40,
    baseOwner, nodeMask, stairMask, weakCore: [false],
    roomIdx: baseOwner, roomsOf: [1], count: 1,
  });
  const leftFixture = 110 * width + 103;
  const rightFixture = 110 * width + 125;
  assert.equal(owner[leftFixture], 0);
  assert.equal(owner[rightFixture], 0);
  assert.ok(room[leftFixture] >= 0 && room[rightFixture] >= 0);
  assert.equal(owner[110 * width + 115], -1, "partition");
  assert.equal(owner[180 * width + 104], -1, "stairs");
  assert.equal(owner[10 * width + 130], -1, "exterior");
});

test("refinement recovers room area behind a broken exterior boundary", () => {
  const width = 240, height = 260, pixels = width * height;
  const data = new Uint8Array(pixels * 3).fill(255);
  const baseOwner = new Int16Array(pixels).fill(-1);
  const nodeMask = new Uint8Array(pixels);
  const exteriorMask = new Uint8Array(pixels);
  const stairMask = new Uint8Array(pixels);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      const inside = x >= 70 && x < 208 && y >= 52 && y < 220;
      const leak = x >= 89 && x < 135 && y < 100;
      const wall = x >= 54 && x < 224 && y >= 36 && y < 236 && !inside && !(leak && x >= 108 && x < 115 && y < 52);
      if (wall) data.fill(0, 3 * p, 3 * p + 3);
      else if (inside && !leak) baseOwner[p] = 0;
      else {
        nodeMask[p] = 1;
        exteriorMask[p] = 1;
      }
      if (x >= 24 && x < 54 && y >= 40 && y < 140) stairMask[p] = 1;
    }
  }

  const { owner, room } = refineOwners({
    disp: { width, height, data }, gw: width, gh: height, G: 40,
    baseOwner, nodeMask, exteriorMask, stairMask, weakCore: [false],
    roomIdx: baseOwner, roomsOf: [1], count: 1,
  });

  const recovered = 75 * width + 110;
  assert.equal(owner[recovered], 0, "room area connected to the exterior through the wall gap");
  assert.ok(room[recovered] >= 0);
  assert.equal(owner[25 * width + 110], -1, "exterior beyond the wall");
  assert.equal(owner[90 * width + 45], -1, "adjacent stairs");
});

test("refinement squares supported corners and preserves the diagonal edge", () => {
  const width = 240, height = 200, pixels = width * height;
  const data = new Uint8Array(pixels * 3).fill(255);
  const baseOwner = new Int16Array(pixels).fill(-1);
  const nodeMask = new Uint8Array(pixels);
  const stairMask = new Uint8Array(pixels);
  for (let y = 45; y < 155; y++) {
    for (let x = 49; x < 193; x++) {
      if (x + y >= 110 && x - y <= 100) baseOwner[y * width + x] = 0;
    }
  }

  const refine = () => refineOwners({
    disp: { width, height, data }, gw: width, gh: height, G: 40,
    baseOwner, nodeMask, stairMask, weakCore: [false],
    roomIdx: baseOwner, roomsOf: [1], count: 1,
  }).owner;
  const owner = refine();
  const left = owner.subarray(100 * width, 101 * width).indexOf(0);
  const topPixel = owner.findIndex((value, p) => p % width === 100 && value === 0);
  const top = Math.floor(topPixel / width);
  const corner = top * width + left;

  assert.equal(owner[corner], 0, "intersection of the two straight walls");
  assert.equal(owner[(top - 1) * width + left], -1, "beyond the top wall");
  assert.equal(owner[top * width + left - 1], -1, "beyond the left wall");
  assert.equal(owner[top * width + 186], -1, "outside the diagonal edge");
  stairMask[corner] = 1;
  assert.equal(refine()[corner], -1, "protected stair pixel");
});

test("refinement fills rectangular cabinet cells without painting the adjoining wall", () => {
  const width = 230, height = 250, pixels = width * height;
  const data = new Uint8Array(pixels * 3).fill(255);
  const baseOwner = new Int16Array(pixels).fill(-1);
  const nodeMask = new Uint8Array(pixels);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      const fixtureCore = (x - 123) ** 2 + (y - 64) ** 2 < 100 || (x - 123) ** 2 + (y - 94) ** 2 < 100;
      if (x < 24 || x >= 210 || y < 25 || y >= 220) nodeMask[p] = 1;
      else if (x < 98 || x >= 149 || y >= 195 || fixtureCore) baseOwner[p] = 0;
      const partition = y >= 26 && y < 180 && (y < 64 || y >= 70) && ((x >= 103 && x <= 105) || (x >= 110 && x <= 112));
      const cabinet = x >= 113 && x <= 134 && y >= 49 && y <= 109 &&
        (x <= 114 || x >= 133 || Math.abs(y - 49) <= 1 || Math.abs(y - 79) <= 1 || Math.abs(y - 109) <= 1);
      if (partition || cabinet) data.fill(0, 3 * p, 3 * p + 3);
    }
  }

  const { owner } = refineOwners({
    disp: { width, height, data }, gw: width, gh: height, G: 40,
    baseOwner, nodeMask, stairMask: new Uint8Array(pixels), weakCore: [false],
    roomIdx: baseOwner, roomsOf: [1], count: 1,
  });

  assert.equal(owner[54 * width + 116], 0, "upper cabinet corner");
  assert.equal(owner[84 * width + 116], 0, "lower cabinet corner");
  assert.equal(owner[34 * width + 103], -1, "partition line");
  assert.equal(owner[67 * width + 107], -1, "short gap in both partition lines");
  assert.equal(owner[72 * width + 107], -1, "space between the two partition lines");
  assert.equal(owner[195 * width + 104], 0, "open passage beyond the partition");
});

/** Apartment with two rooms; between them a wall of two thin lines (0.1 m cavity), 1.9 m long, followed by a passage. */
function doubleLineWall(transpose: boolean, mirror: boolean, angle = 0) {
  const size = 200, pixels = size * size;
  const data = new Uint8Array(pixels * 3).fill(255);
  const baseOwner = new Int16Array(pixels).fill(-1);
  const nodeMask = new Uint8Array(pixels);
  const rect = { cx: size / 2, cy: size / 2, w: size, h: size, angle };
  const at = (u: number, v: number) => {
    const a = mirror ? size - 1 - u : u;
    const [x, y] = inv(rect, (transpose ? v : a) + 0.5, (transpose ? a : v) + 0.5);
    return Math.floor(y) * size + Math.floor(x);
  };
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = y * size + x;
      const [rx, ry] = fwd(rect, x + 0.5, y + 0.5);
      const across = Math.floor(transpose ? ry : rx);
      const u = mirror ? size - 1 - across : across;
      const v = Math.floor(transpose ? rx : ry);
      const inside = u >= 20 && u < 180 && v >= 40 && v < 160;
      if (!inside) nodeMask[p] = 1;
      else if (u < 68 || u >= 92 || v >= 128) baseOwner[p] = 0;
      const wall = v >= 50 && v < 125 && ((u >= 76 && u <= 77) || (u >= 82 && u <= 83));
      if (wall) data.fill(0, 3 * p, 3 * p + 3);
    }
  }
  const { owner, cutWallOwner } = refineOwners({
    disp: { width: size, height: size, data }, gw: size, gh: size, G: 40,
    baseOwner, nodeMask, stairMask: new Uint8Array(pixels), weakCore: [false],
    roomIdx: baseOwner, roomsOf: [1], count: 1, pairAngle: angle,
  });
  return { ownerAt: (u: number, v: number) => owner[at(u, v)], wallAt: (u: number, v: number) => cutWallOwner[at(u, v)] };
}

for (const [name, transpose, mirror, angle] of [
  ["vertical", false, false, 0], ["mirrored", false, true, 0], ["horizontal", true, false, 0],
  ["diagonal wing residual", false, true, -5 * Math.PI / 180],
] as const) {
  test(`double-line wall between two rooms stays white (${name})`, () => {
    const { ownerAt: o, wallAt } = doubleLineWall(transpose, mirror, angle);
    assert.equal(o(76, 100), -1, "first line");
    assert.equal(o(79, 100), -1, "cavity between the lines");
    assert.equal(o(83, 100), -1, "second line");
    assert.equal(o(50, 100), 0, "room on one side");
    assert.equal(o(110, 100), 0, "room on the other side");
    assert.equal(o(79, 140), 0, "open passage remains part of the apartment");
    for (let u = 76; u <= 83; u++) assert.equal(wallAt(u, 100), 0, "the complete band is available for projection");
  });
}


test("double-line walls bridge scan gaps and respect foreign space", () => {
  const crop = { x0: 0, y0: 0, w: 120, h: 120 };
  const ink = new Uint8Array(crop.w * crop.h);
  const kept = new Uint8Array(ink.length).fill(1);
  const foreign = new Uint8Array(ink.length);
  const at = (x: number, y: number) => y * crop.w + x;
  const px = (m: number) => Math.max(1, Math.round(m * 40));
  for (let y = 20; y < 106; y++) {
    if (y >= 45 && y < 50) continue;
    for (const x of [30, 31, 36, 37]) ink[at(x, y)] = 1;
    for (const x of [65, 66, 71, 72, 77, 78, 83, 84]) ink[at(x, y)] = 1;
  }
  foreign[at(34, 72)] = 1;
  const wall = doubleLineWalls(ink, kept, foreign, crop, px);
  assert.equal(wall[at(34, 47)], 1, "short scan dropout");
  assert.equal(wall[at(34, 72)], 0, "foreign pixel");
  assert.equal(wall[at(74, 85)], 0, "four-line window symbol");

  for (let y = 0; y < crop.h; y++) kept.fill(0, at(37, y), at(50, y));
  assert.equal(doubleLineWalls(ink, kept, foreign, crop, px)[at(34, 80)], 0, "no apartment floor on the far side");
});


test("a short double-line stub counts as wall only when it touches a long one", () => {
  const crop = { x0: 0, y0: 0, w: 140, h: 120 };
  const ink = new Uint8Array(crop.w * crop.h);
  const kept = new Uint8Array(ink.length).fill(1);
  const foreign = new Uint8Array(ink.length);
  const at = (x: number, y: number) => y * crop.w + x;
  const px = (m: number) => Math.max(1, Math.round(m * 40));
  for (let y = 20; y < 106; y++) for (const x of [30, 31, 36, 37]) ink[at(x, y)] = 1;
  for (let x = 38; x < 58; x++) for (const y of [60, 61, 66, 67]) ink[at(x, y)] = 1;
  for (let x = 90; x < 110; x++) for (const y of [60, 61, 66, 67]) ink[at(x, y)] = 1;
  const wall = doubleLineWalls(ink, kept, foreign, crop, px);
  assert.equal(wall[at(33, 40)], 1, "long wall");
  assert.equal(wall[at(48, 63)], 1, "stub touching the long wall");
  assert.equal(wall[at(100, 63)], 0, "isolated short pair");
});

test("wing angle refinement aligns the actual wall direction near a rough diagonal", () => {
  const w = 340, h = 340;
  const pts = new Set<number>();
  const angle = 40 * Math.PI / 180;
  for (const offset of [0, 22, 64]) {
    for (let t = 0; t < 170; t++) {
      const x = Math.round(105 + t * Math.cos(angle) - offset * Math.sin(angle));
      const y = Math.round(80 + t * Math.sin(angle) + offset * Math.cos(angle));
      pts.add(y * w + x);
    }
  }
  const refined = refineClusterAngle({ psi: Math.PI / 4, pts: Int32Array.from(pts) }, w, h);
  assert.ok(Math.abs(refined - angle) < Math.PI / 360, "estimated within half a degree");
});


for (const [name, mirror, transpose] of [
  ["horizontal", false, false], ["mirrored", true, false], ["turned", false, true],
] as const) {
  test(`paired bays fill together, leaving the niche and neighboring floor clear (${name})`, () => {
    const size = 180;
    const crop = { w: size, h: size, x0: 0, y0: 0 };
    const ink = new Uint8Array(size * size);
    const kept = new Uint8Array(ink.length);
    const blocked = new Uint8Array(ink.length);
    const at = (x: number, y: number) => {
      const u = mirror ? size - 1 - x : x;
      return transpose ? u * size + y : y * size + u;
    };
    const outline = (left: number, top: number, right: number, bottom: number) => {
      for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
        if (y === top || y === bottom || x === left || x === right) ink[at(x, y)] = 1;
      }
    };
    outline(12, 44, 64, 88); // Large neighboring cavity.
    outline(75, 68, 105, 98);
    outline(105, 68, 135, 98);
    outline(75, 39, 135, 64); // Uncolored space behind the two bays.
    for (let y = 99; y < 152; y++) for (let x = 32; x < 144; x++) kept[at(x, y)] = 1;
    for (let y = 83; y < 98; y++) for (let x = 111; x < 135; x++) kept[at(x, y)] = 1;

    const px = (m: number) => Math.max(1, Math.round(m * 60));
    const filled = pairedBays(ink, kept, blocked, crop, px);
    assert.equal(filled[at(90, 82)], 1, "previously empty bay");
    assert.equal(filled[at(120, 77)], 1, "partially painted bay completed");
    assert.equal(filled[at(105, 82)], 0, "center outline");
    assert.equal(filled[at(43, 75)], 0, "large niche");
    assert.equal(filled[at(110, 50)], 0, "space behind the bays");
    blocked[at(127, 79)] = 1;
    assert.equal(pairedBays(ink, kept, blocked, crop, px)[at(127, 79)], 0, "neighboring space");

    const data = new Uint8Array(ink.length * 3);
    const baseOwner = new Int16Array(ink.length).fill(-1);
    const stairs = new Uint8Array(ink.length);
    for (let y = 74; y <= 95; y++) for (let x = 79; x <= 131; x++) stairs[at(x, y)] = 1;
    stairs[at(110, 50)] = 1;
    for (let p = 0; p < ink.length; p++) {
      data.fill(ink[p] ? 0 : 255, p * 3, p * 3 + 3);
      if (kept[p] && !stairs[p]) baseOwner[p] = 0;
    }
    const { owner } = refineOwners({
      disp: { width: size, height: size, data }, gw: size, gh: size, G: 60,
      baseOwner, nodeMask: new Uint8Array(ink.length), stairMask: stairs,
      weakCore: [false], roomIdx: baseOwner, roomsOf: [1], count: 1,
    });
    assert.equal(owner[at(90, 82)], 0, "bay behind the coarse stair mask");
    assert.equal(owner[at(120, 77)], 0, "both bays in the owner mask");
    assert.equal(owner[at(110, 50)], -1, "actual stair area stays clear");
  });
}

test("a partially owned corner cabinet is filled without painting the exterior", () => {
  const width = 220, height = 190, pixels = width * height;
  const data = new Uint8Array(pixels * 3).fill(255);
  const baseOwner = new Int16Array(pixels).fill(-1);
  const exteriorMask = new Uint8Array(pixels);
  const nodeMask = new Uint8Array(pixels);
  const at = (x: number, y: number) => y * width + x;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = at(x, y);
    const inside = x >= 20 && x < 142 && y >= 49 && y < 159;
    const fixture = x >= 100 && x <= 139 && y >= 49 && y <= 88;
    const wall = (x >= 16 && x <= 145 && y >= 44 && y <= 48) ||
      (y >= 44 && y <= 160 && x >= 140 && x <= 145) ||
      (fixture && (x <= 102 || x >= 137 || y <= 51 || y >= 86));
    if (wall) data.fill(0, p * 3, p * 3 + 3);
    const spill = fixture && y < 59 + (x - 100) / 2;
    if (inside && !spill) baseOwner[p] = 0;
    else if (!wall) nodeMask[p] = exteriorMask[p] = 1;
  }
  const { owner } = refineOwners({
    disp: { width, height, data }, gw: width, gh: height, G: 50,
    baseOwner, nodeMask, exteriorMask, stairMask: new Uint8Array(pixels),
    weakCore: [true], roomIdx: baseOwner, roomsOf: [1], count: 1,
  });
  assert.equal(owner[at(125, 59)], 0, "missing cabinet corner");
  assert.equal(owner[at(110, 78)], 0, "already painted cabinet area");
  assert.equal(owner[at(125, 40)], -1, "exterior above the corner");
  assert.equal(owner[at(150, 59)], -1, "outside the side wall");
});


for (const transpose of [false, true]) {
  test(`the window wall stays clear while adjoining furniture fills (${transpose ? "vertical" : "horizontal"})`, () => {
    const size = 220, pixels = size * size;
    const ink = new Uint8Array(pixels);
    const kept = new Uint8Array(pixels);
    const at = (x: number, y: number) => transpose ? x * size + y : y * size + x;
    for (let y = 30; y < 185; y++) for (let x = 24; x < 200; x++) kept[at(x, y)] = 1;
    for (const y of [82, 87, 92, 97, 102, 107]) {
      for (let x = 53; x <= 178; x++) ink[at(x, y)] = 1;
    }
    for (let y = 82; y <= 107; y++) ink[at(53, y)] = ink[at(178, y)] = 1;
    for (let x = 64; x <= 118; x++) ink[at(x, 52)] = 1;
    for (let y = 52; y < 82; y++) ink[at(64, y)] = ink[at(118, y)] = 1;
    const blank = new Uint8Array(pixels);
    const px = (m: number) => Math.max(1, Math.round(m * 60));
    const crop = { x0: 0, y0: 0, w: size, h: size };
    const mask = windowBands(ink, kept, blank, crop, px);
    for (const [x, y] of [[54, 84], [100, 94], [176, 105]]) assert.equal(mask[at(x, y)], 1);
    assert.equal(mask[at(90, 68)], 0);
    assert.equal(mask[at(100, 111)], 0);

    const data = new Uint8Array(pixels * 3);
    const baseOwner = new Int16Array(pixels).fill(-1);
    for (let p = 0; p < pixels; p++) {
      data.fill(ink[p] ? 0 : 255, p * 3, p * 3 + 3);
      if (kept[p]) baseOwner[p] = 0;
    }
    const { owner } = refineOwners({
      disp: { width: size, height: size, data }, gw: size, gh: size, G: 60,
      baseOwner, nodeMask: blank, stairMask: blank, weakCore: [false],
      roomIdx: baseOwner, roomsOf: [1], count: 1,
    });
    assert.equal(owner[at(100, 94)], -1);
    assert.equal(owner[at(90, 68)], 0);
    assert.equal(owner[at(100, 118)], 0);

    // The outer cabinet edges can step slightly at a divider in the scan.
    for (let x = 179; x <= 210; x++) ink[at(x, 84)] = ink[at(x, 105)] = 1;
    assert.equal(windowBands(ink, kept, blank, crop, px)[at(100, 94)], 0, "both edges continue past the divider");
    for (let x = 179; x <= 210; x++) ink[at(x, 105)] = 0;
    assert.equal(windowBands(ink, kept, blank, crop, px)[at(100, 94)], 1, "a wall edge can continue past a jamb");
    for (let x = 179; x <= 210; x++) ink[at(x, 84)] = 0;

    // A cabinet edge with scan specks toward one jamb can look like a full rail.
    const cabinet = new Uint8Array(pixels);
    for (const y of [82, 88, 94, 100]) {
      for (let x = 53; x <= 178; x++) cabinet[at(x, y)] = 1;
    }
    for (let y = 82; y <= 107; y++) cabinet[at(53, y)] = cabinet[at(178, y)] = 1;
    for (let x = 53; x <= 178; x++) {
      if (x >= 96 || (x - 53) % 7 === 0) cabinet[at(x, 107)] = 1;
    }
    assert.equal(windowBands(cabinet, kept, blank, crop, px)[at(100, 94)], 0, "an outer rail must extend to both jambs");

    for (let y = 83; y < 107; y++) ink[at(53, y)] = ink[at(178, y)] = 0;
    assert.equal(windowBands(ink, kept, blank, crop, px)[at(100, 94)], 0, "rails alone are insufficient");
  });
}

test("the stepped edge of a long cabinet fills beside a double-line partition", () => {
  const size = 240, pixels = size * size;
  const data = new Uint8Array(pixels * 3).fill(255);
  const baseOwner = new Int16Array(pixels).fill(-1);
  const blank = new Uint8Array(pixels);
  const at = (x: number, y: number) => y * size + x;
  for (let y = 24; y < 214; y++) for (let x = 24; x < 214; x++) {
    const partition = y < 175 && x >= 66 && x <= 73;
    const edge = (x >= 102 && x <= 106 && y >= 62 && y <= 179) ||
      (y >= 61 && y <= 65 && x >= 103 && x <= 172);
    const cabinet = x >= 111 && x <= 165 && y >= 71 && y <= 168 &&
      (x <= 112 || x >= 164 || y <= 72 || y >= 167);
    const p = at(x, y);
    if (!partition && !edge) baseOwner[p] = 0;
    if (edge || cabinet || (partition && (x <= 68 || x >= 72))) data.fill(0, p * 3, p * 3 + 3);
  }

  const { owner } = refineOwners({
    disp: { width: size, height: size, data }, gw: size, gh: size, G: 70,
    baseOwner, nodeMask: blank, stairMask: blank, weakCore: [false],
    roomIdx: baseOwner, roomsOf: [1], count: 1,
  });
  assert.equal(owner[at(104, 115)], 0, "vertical cabinet edge");
  assert.equal(owner[at(133, 64)], 0, "horizontal cabinet edge");
  assert.equal(owner[at(135, 111)], 0, "cabinet body");
  assert.equal(owner[at(70, 115)], -1, "gap in the actual partition");
});

for (const transpose of [false, true]) {
  test(`a long compartment beside a cabinet cell excludes the adjoining wall (${transpose ? "vertical" : "horizontal"})`, () => {
    const size = 260;
    const at = (x: number, y: number) => transpose ? x * size + y : y * size + x;
    const ink = new Uint8Array(size * size);
    const kept = new Uint8Array(ink.length);
    const foreign = new Uint8Array(ink.length);
    for (let x = 34; x <= 238; x++) {
      ink[at(x, 69)] = ink[at(x, 76)] = 1;
      for (let y = 77; y < 150; y++) kept[at(x, y)] = 1;
    }
    for (let x = 34; x <= 185; x++) {
      if (x < 85 || x > 96) ink[at(x, 97)] = 1;
    }
    for (let y = 76; y <= 97; y++) ink[at(34, y)] = 1;
    for (let y = 76; y <= 108; y++) ink[at(185, y)] = ink[at(226, y)] = 1;
    for (let x = 185; x <= 226; x++) ink[at(x, 108)] = 1;

    const detect = () => elongatedBayInteriors(ink, kept, foreign, { x0: 0, y0: 0, w: size, h: size },
      (m) => Math.max(1, Math.round(m * 70)));
    const mask = detect();
    assert.equal(mask[at(105, 86)], 1);
    assert.equal(mask[at(105, 72)], 0, "structural band");
    assert.equal(mask[at(205, 86)], 0, "adjacent cabinet cell");
    for (let y = 77; y < 97; y++) foreign[at(105, y)] = 1;
    assert.equal(detect()[at(110, 86)], 0, "reject a bay crossing foreign space");
  });
}
