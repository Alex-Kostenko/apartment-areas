# Apartments and areas from a floor plan

A **Next.js (App Router) + Server Actions + TypeScript** site. Upload a plan (PDF/PNG/JPG), select the drawings you
need with the mouse, and get a coloured plan (each apartment in its own colour, with a unique ID) and a table of areas
in m². The same code is available from the command line and as `POST /api/analyze`.

## Demo and example results

Screen recordings of the site (MP4, about 2558×1440), in [results/](results/):

| Video | Length | Shows |
|---|---|---|
| [example_1_demo.mp4](results/example_1_demo.mp4) | 1:19 | Analysis of `samples/example1_input.pdf` |
| [example_2_demo.mp4](results/example_2_demo.mp4) | 1:29 | Analysis of `samples/example2_input.pdf` |
| [custom_areas_demo.mp4](results/custom_areas_demo.mp4) | 0:30 | Selecting custom regions on a sheet |

Coloured plans produced by each analyzer (full-resolution PNG, large files):

| Sample | Python (LSD) | TypeScript |
|---|---|---|
| Example 1 | [example_1_result_python.png](results/example_1_result_python.png) | [example_1_result_ts.png](results/example_1_result_ts.png) |
| Example 2 | [example_2_result_python.png](results/example_2_result_python.png) | [example_2_result_ts.png](results/example_2_result_ts.png) |

The reference plans to compare against are `samples/example1_reference.png` and `samples/example2_reference.pdf`.

## Run

Setup on a clean machine (Python LSD analyzer): [docs/SETUP.md](docs/SETUP.md).

```bash
npm install
npm run dev            # http://localhost:3000
# or production
npm run build && npm start
```

Command line (without the site):

```bash
# the whole sheet
npm run analyze -- samples/example2_input.pdf --out results
# a sheet with several drawings: regions are given as page fractions x,y,w,h (0..1)
npm run analyze -- samples/example1_input.pdf \
  --region 0.45,0.055,0.40,0.415 --region 0.452,0.527,0.40,0.41 --out results
```

Options: `--scale 100` (scale denominator), `--dpi 300` (raster only), `--opening 1.3` (max opening width, m),
`--no-ocr`, `--lang uk|en|he` (message language, default `en`). Requirements: Node 20+. OCR (tesseract.js with German
data from `@tesseract.js-data/deu`) works offline, with no system programs. PDFs are rendered by `mupdf` (WASM),
images by `sharp`.

API: `curl -F file=@plan.pdf -F locale=en -F regions='[{"x":0.45,"y":0.05,"w":0.4,"h":0.42}]' localhost:3000/api/analyze`
(without `locale` the language is taken from `Accept-Language`).

## Two analyzers: TypeScript and Python (LSD)

In the "Parameters" step, the **Analyzer** switch chooses what calculates the plan:

* **TypeScript (built in)** — `lib/analyze.ts`, runs inside Next.js with no extra processes;
* **Python (LSD / Hough)** — the backend in the `LSD/` folder (LSD line-segment detection, pairs of parallel lines,
  morphology along wall angles). It has to be started separately: `npm run lsd` (FastAPI on `127.0.0.1:8765`; needs
  the `.venv` with `LSD/requirements.txt`; the German OCR model is installed once with `npm run lsd:setup`).
  The address can be changed with the `LSD_API_URL` environment variable (server side only). The server action sends
  the file to `POST /analyze` separately for each region and reduces the response to the same `PlanResult`
  (`lib/python/`). The Python backend does not take the extra common-area words into account yet; it does not return
  an apartment's room list, so the table shows only the room count.

The same choice is available in the API: the `engine=python` field (default `ts`).

## Languages and RTL

The site is available in English (`/en`), Hebrew (`/he`, right to left) and Ukrainian (`/uk`). `proxy.ts` redirects `/`
to the language from `Accept-Language` (default `en`); `app/[lang]/layout.tsx` sets `<html lang dir>`, and the language
switch is `components/LangSwitcher.tsx`. Texts live in `lib/i18n/ui/` (interface and errors) and `lib/i18n/msg/`
(warnings, notes and exclusion reasons from the analyzer; the language is passed in `AnalyzeOptions.locale`). The
reference key set is `uk.ts`, the other languages are typed against it, and `tests/i18n.test.ts` checks that the keys
and `{placeholders}` match. CSS uses logical properties (`text-align:start/end`, `padding-inline-start`); previews with
regions are always LTR. To add a language: add it to `LOCALES` (`lib/i18n/locales.ts`), add the two text catalogues
and, if needed, add it to the RTL set.

## How it works

1. **Rasterisation.** The PDF becomes a pixel image at 40 px per real metre (geometry) and 70 px/m (OCR and the result
   underlay).
2. **Scale.** For a PDF: the physical page size (pt → mm) × the drawing-scale denominator (1:100 by default, from the
   labels on the plans). Images need a DPI or a calibration. The scale is **checked independently**: OCR reads the room
   areas printed on the plan ("BF: 13.9 m2") and compares them with the geometry (the densest cluster of ratios is
   searched; a large offset produces a wrong-scale warning). On plan 1 the ratios are 0.99–1.01.
3. **Walls.** Ink = pixels much darker than the paper (the minimum of the RGB channels, so red lines count too). Only
   large connected structures (≥ 1.6 m) are kept; text, furniture and dust are dropped.
4. **Rooms.** A morphological closing as wide as the opening (1.3 m by default) "closes" doors and arches; free
   components = rooms. Each room is then expanded back into the free space of the original (so rounded corners are not
   lost).
5. **Connection graph.** The "bridges" added by the closing between two rooms = doors/openings → graph edges.
6. **Classification by labels (OCR, German/English/Ukrainian vocabulary).** Excluded: stairs, landings
   (Treppenhaus, Geschosspodest…), balconies/loggias/terraces (Balkon, Loggia, Terrasse…), outside space (a node
   touching the frame edge). Words can be added in the interface.
7. **Apartment** = a connected component of the graph without common areas. If a component has several kitchens
   (Küche), a separating node (a shared corridor) is searched for and the group is split.
8. **Refining the fill and the area (`lib/refine.ts`).** The coarse pass (40 px/m ≈ 2.5 cm) only decides which rooms
   belong to which apartment. The fill boundary is built a second time at display resolution (≈ 70 px/m, 1.4 cm),
   directly from the scan:
   * **load-bearing walls** — large scan lines, closed over the width of a double-line cavity; thin lines (furniture,
     text, dust) drop out;
   * a wall pixel belongs to the *apartment wall* (and is excluded) if it is close to foreign space (a neighbour,
     stairs, the street) or separates two rooms of the same apartment. The remaining thick lines (hatched counters,
     bathtubs, columns) are furniture and are filled;
   * fill = everything reachable from the apartment core without crossing a wall or foreign nodes; furniture and
     "pockets" (islands of paper inside the outlines of bathtubs and closets) are added as small clusters that fit
     tightly against the apartment. Stairs (also those labelled "Treppenhaus") are not painted.
   * The boundary **sticks to the inner edge of the wall**, not to a blob of the coarse grid; nothing goes beyond the
     outer wall. Window niches (in the thickness of the outer wall) are not painted, even if the coarse room node
     captured them.
   * Interior partitions (between rooms of the same apartment) stay as a narrow white strip, as in the reference: for a
     thin wall (≤ 26 cm) the whole strip, for a thicker one only the black line; cavities of double lines (closets,
     counters, pockets by the wall) are painted. A double wall line between two painted areas (bathroom | kitchen and
     so on; any orientation, mirrored) is found by two long thin parallel lines with a narrow cavity
     (`doubleLineWalls`) and stays entirely white; window symbols (many lines, a wider strip) and short outlines of
     bathtubs/closets are left alone. Core scraps in window niches (a narrow strip next to foreign space) are not
     painted.
   * The boundary with foreign space is shifted 5 cm into the wall (`OUTSET_M`): this is how the reference paints (the
     inner wall line is part of the area); the value was tuned on the 4 reference apartments of example 2 (error
     ≤ 0.7 m²).
   * Apartments cut out of the "street" by rays (an open side, e.g. A3) are checked against the building shell: walls
     with openings closed up to 1.3 m, everything reachable from the edge is street and is not painted. Such nodes get
     graph edges through door openings, so bathrooms and closets attach.
   Area = painted pixels / (px/m)². It includes furniture and thin partitions but not load-bearing walls; it covers
   halls, bathrooms, closets and corridors **inside the apartment**; it **excludes** stairs and landings, balconies,
   loggias, terraces, and shafts/walls.

### Area accuracy

Both examples are **raster scans** inside a PDF (there are no vector outlines), so an "ideal" vector area is
impossible: the boundary is set by the pixel structure of the scan (300 dpi ≈ 0.85 cm per pixel at 1:100). After
refinement the boundary error is ≲ 1 cm along a wall (≈ ±0.3–0.5% of a typical apartment's area), and the systematic
overestimate from the fill "bleeding" past walls has been removed (example 2 areas changed by −1…−4%, A14 — the
diagonal wing — by −9%). If the PDF is **vector** (a CAD export), the area can be computed exactly from the outlines —
a logical next step.

## What is flagged as unreliable

Each apartment has a `confidence` (high/medium/low) and notes: no kitchen in the labels, several kitchens in one group,
area > 1.5× the median (a possible merge), a mismatch with the sum of printed areas > 8%, attached unlabelled rooms, a
vestibule merged with a shared landing. At plan level: the outline "leaking" outward, a scale mismatch, no OCR.

## Results on the examples and differences from the references

| Plan | ID | Our area, m² | Reference (sum of regions), m² | Difference |
|---|---|---|---|---|
| 1, upper floor left | P1-A1 | 102.7 | 103.4 | −0.7% |
| 1, upper floor right | P1-A4 | 81.9 | 83.3 | −1.7% |
| 1, attic left | P2-A1 | 80.2 | 80.2 | 0.0% |
| 1, attic right | P2-A4 | 59.3 | 63.6 | −6.8% |
| 2, building 8, "pink" | A5 | 58.0 | 62.3 | −6.7% |
| 2, building 8, "blue" | A6 | 83.9 | 83.6 | +0.4% |
| 2, building 9, "pink" | A7 | 58.9 | 62.3 | −5.5% |
| 2, building 9, "blue" | A8 | 82.9 | 83.6 | −0.8% |

The reference shows only some of the apartments; we colour every one we find (plan 1: 4 + 4; plan 2: 15, of which 4
are in the diagonal wings 6 and 12). The composed geometries match the references (which rooms belong to which
apartment). Where we are smaller than the reference:
* on plan 2, the "pink" apartments — the reference includes the hall under the stairs (7.7 m²), and we do not mark it
  as part of the apartment;
* on plan 1, we exclude vestibules merged with a stair landing entirely (a note in the table).
The reference on plan 1 paints all apartments one colour, we use different ones.

> The table above predates the fill refinement (`lib/refine.ts`). New values (example 1, attic): P2-A1 83.3, P2-A4
> 60.3; (example 2): see `npm run analyze`.

## Known limitations

* Diagonal wings (buildings 6 and 12) are found by wall orientation (angle ≠ 0/90°), straightened and analysed
  separately; the shape may be imprecise where a wing meets the main block (A12 is a corner apartment with a diagonal
  part, 115 m²; check it by hand).
* If the plan has an apartment with an open side (no wall towards the wing), its rooms are separated from the "outside
  space" by rays to the walls; the boundary on the open side is approximate (the `low` flag; in example 2 — A3,
  section 7).
* Stairs are recognised by the "ladder" of steps; the flight and landing stay empty and are not part of the area.
* A stair landing and a vestibule with no wall between them are not separated geometrically.
* Complex plans with several drawings on a sheet have to be circled (a region); drawings are not told apart
  automatically.
* Labels are read by OCR; a poorly preserved scan can give missed words (then kitchens/stairs are not recognised).
