# LSD plan: apartments and areas from a floor plan via Line Segment Detector / Hough

Branch `lsd`. A separate Python backend (FastAPI + OpenCV) that does not depend on `lib/` (TypeScript) or `python/`.
Idea: move from raster morphology heuristics to **segment geometry**. LSD finds straight segments with
sub-pixel accuracy; we look for pairs of parallel segments at wall-like spacing and treat walls as vector
bands of any orientation.

## What the TypeScript version already taught us (nuances the new one must cover)

1. **Hollow (double) walls.** A partition = two thin parallel lines (1–2 px ≈ 0.03–0.06 m) with white between them.
   The band between the lines stays **white** (not filled). Bathtubs, wardrobes and windows (3–4 lines) are not walls.
2. **Free ends and L-shaped tails.** Short segments (0.4–1.2 m) are walls only if they touch a long band.
3. **Diagonal wings at arbitrary angles** (≈40–45°, not exactly 45°): the angle comes from the data (histogram of segment
   lengths, mod 90°), not from constants. Partitions of an apartment extending into a wing take the wing's angle
   (and "Y" branches take the wing angle ±45°). So pairs are searched at **every** detected angle.
4. **Door openings** up to ~1.3 m are closed along the wall direction (not with a round kernel); wall corners are not rounded.
5. **Furniture and text**: the fill must cover bathtubs, kitchen units, wardrobes, room labels ("26.5 M2") and hatching;
   white label boxes are part of the room. Closed holes in the fill are furniture.
6. **Windows/sills** are not walls; the fill does not spill onto a window or leave white strokes on sills.
7. **Niches/protrusions**: trim small bumps (~3 px) along a wall; paint paired cells next to a niche together.
8. **Scan noise**: dots/blotches (speckle) are not segments; drop them by length and density.
9. **Exterior space** (touching the frame edge, large areas) is excluded; balconies/loggias/stairs/landings are not included.
10. **Stairs**: many short parallel segments (steps); detect them by the regular comb.
11. **Scale**: PDF → physical sheet size × drawing scale (1:100); raster → DPI; calibration from printed room
    areas ("B.F. 16.50 m²", "26.5 M2") as a check, not as the source of truth.
12. **OCR (tesseract CLI, deu)**: "Küche" splits a group into apartments; "Treppenhaus/Podest/Flur/Hausgang" are common areas;
    apartment ID "A13" above the area; rotated text in the wings.
13. **Several drawings on a sheet** (regions x,y,w,h as fractions): each one separately.
14. **Localisation** of messages en/he/uk; language = request parameter; errors without leaking internal paths.
15. **Evaluation**: IoU against the sample (`samples/*reference*`, `results/`), ECC alignment on ink maps;
    the current TS version scores ≈ 0.92. That is the target bar; regressions are caught by tests.

## Architecture (`LSD/lsd_plan/`)

| module | responsibility |
|---|---|
| `types.py` | shared contracts (dataclasses), constants in metres |
| `config.py` | all thresholds in metres (`*_M`), converted to px via `Scale` |
| `plan_io.py` | PDF/image → `PlanImage` (gray, rgb, `Scale`), region, DPI |
| `ink.py` | binarisation (Otsu/adaptive), noise removal, ink map |
| `segments.py` | LSD (`cv2.createLineSegmentDetector`) + `HoughLinesP` fallback; length/noise filters |
| `orientation.py` | length-weighted angle histogram, mod 90° → list of dominant angles (main + wings) |
| `pairs.py` | pairs of parallel segments at wall-thickness spacing; chains of ≤3 lines; short stubs touching a long band |
| `walls.py` | wall mask = structural ink (thick/large components) ∪ pair bands; closing openings along the wall |
| `rooms.py` | free space → rooms (connected components), exterior space, stairs |
| `fill.py` | fill: covering furniture/text, white partitions, corner/niche fixes, not onto windows |
| `ocr.py` | tesseract CLI → words with coordinates; Küche, common areas, printed areas, IDs |
| `apartments.py` | grouping rooms into apartments, areas, confidence, notes |
| `render.py` | coloured PNG with white partitions, ID labels |
| `messages.py` | en/he/uk catalogues |
| `pipeline.py` | wiring: `analyze(path, options) -> AnalysisResult` |
| `service.py` | FastAPI: `GET /health`, `POST /analyze` (multipart), limits, validation |
| `cli.py` | `python -m lsd_plan.cli plan.pdf --out dir` |
| `evaluate.py` | IoU/ECC against the reference, report in `LSD/reports/` |

## Stages and commits (each a separate commit on the `lsd` branch)

0. skeleton: structure, types, config, requirements, PLAN/QUESTIONS
1. `plan_io` + `ink` (+tests)
2. `segments` + `orientation` (+tests on synthetic data and `samples/example2_input.pdf`)
3. `pairs` (double walls, stubs, arbitrary angles) (+tests)
4. `walls` + `rooms` (+tests)
5. `fill` (furniture, text, white partitions) (+tests)
6. `ocr` + `apartments` (+tests)
7. `render` + `messages` + `pipeline` + `cli`
8. `service` (FastAPI) + integration tests
9. `evaluate` + threshold tuning to IoU ≥ 0.90 on example2
10. refactor/split files (≤250 lines), README

## Rules
- Files ≤250 lines, functions <50 lines, no mutation of input arrays, no `print` in library code.
- All thresholds are constants in metres in `config.py`.
- Tests: `pytest`; ≥80% coverage for pure functions.
- Unanswered questions → `QUESTIONS.md` with the default decision taken; work does not stop.
- Do not touch the existing `lib/` and `python/`.

## Status (updated as work progresses)

Done (stages 0–8 + part of 9): skeleton, plan_io/ink, segments/orientation/pairs, walls/rooms (sealing exterior
space along wing angles), fill, ocr/apartments/grouping/adjacency (doors as "openings", small rooms
are attached, large groups are split), stairs, render, messages (en/he/uk), pipeline, service (threadpool, limits,
sniffing), cli, evaluate (ECC, labels ignored).

Metrics from `scripts/eval_example2.py` (reference area): IoU ≈ 0.89, 15 apartments, 14/15 areas within ±15%.

Known weak spots / next:
1. `example1_input.pdf` (modern drawing with thick walls and arc doors): many rooms stay outside apartments;
   a more general way to attach rooms without detected "openings" is needed (arc doors, BF/FF labels).
2. OCR: `deu` from `LSD/tessdata` + full-resolution tiles (done). Slanted labels in the diagonal wings
   (A1, A2, A14, A15 of example 2) are not read; next: OCR on an image rotated to the wing angle.
3. Fill edges (2–4 px) and niches at the bottom of apartments.
4. Next.js integration (Q2): currently only the HTTP API and CLI.
