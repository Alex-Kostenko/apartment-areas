# Why this project uses an LSD-led floor-plan analyzer

**Architecture decision and comparative evaluation**  
Project: Apartment Areas · Measurements at snapshot `06a73b4` · 8 December 2026 · Example outputs updated 9 December 2026

## Executive decision

The preferred engine for the scanned residential plans in this project is the **Python/OpenCV pipeline led by the Line Segment Detector (LSD)**, with probabilistic Hough detection as a compatibility fallback. The product also offers a **separate, built-in TypeScript analyzer**. It remains useful when a standalone image-processing service is unavailable and as an independent implementation for comparison.

The decision is about the **complete pipeline and its intermediate representation**. A finite segment gives the downstream system a position, direction and extent to reason about. Two compatible segments can support a wall band. Wall bands and separately identified openings can support a room graph. Room areas then follow explicit rules about ownership, thresholds, scale and caption evidence.

The available benchmark supports preferring the current LSD-led implementation for these samples. It does not isolate LSD’s contribution from the differences in OCR, grouping, scale handling, room measurement or repeat-layout reconciliation. It also does not establish a ranking across all architectural plans.

## 1. What the analyzer must get right

| Requirement                            | Typical failure on a scanned plan                                                                    | Consequence                                                             |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Preserve wall faces and wall thickness | Two thin edges with a light gap are treated as unrelated strokes                                     | Wall cavity is counted as floor or a fill crosses a partition           |
| Identify real openings                 | Broken ink, a window symbol or an open door leaf is mistaken for a walkable connection               | Room or apartment graph acquires a false edge                           |
| Preserve oblique wings                 | An axis-aligned operation closes a diagonal gap asymmetrically or trims a corner                     | Room shape, adjacency and measured area become orientation-dependent    |
| Separate construction from symbols     | A bathtub, cabinet, stair tread, hatching or dimension line has the shape of an architectural stroke | False rooms, unfilled fixtures, or structural boundaries erased by fill |
| Keep measurement traceable             | OCR confuses a printed floor area with a window area or loses a decimal                              | A plausible-looking number silently overrides geometry                  |
| Treat repeated apartments consistently | Independent scans give almost identical footprints slightly different pixel totals                   | Identical plans display conflicting values                              |

The errors have different costs. If a 5 m wall face is displaced by 30 mm, the first-order area error is about 0.15 m². A single false opening can instead merge a 12 m² room into the wrong apartment. Smaller geometric error matters only after ownership and connectivity are credible. This distinction explains why the pipeline keeps room connectivity, area evidence and rendering as separate stages.

## 2. What LSD contributes

LSD groups locally aligned image gradients into line-support regions, fits elongated rectangles and validates candidates against a statistical background model. The original method reports finite segments with subpixel estimates. The repository calls OpenCV’s standard refinement mode at scale 1.0 and retains endpoints and width. The paper’s false-alarm model is a property of the published detection procedure under its assumptions. It is not a guarantee that a drafting symbol will be rejected as a false wall. Subpixel endpoints also do not imply subpixel accuracy for a wall’s inner face on a degraded scan. [Grompone von Gioi et al., IPOL](https://www.ipol.im/pub/art/2012/gjmr-lsd/)

The production sequence is approximately:

```mermaid
flowchart LR
    A[PDF or raster and scale] --> B[Ink and finite line segments]
    B --> C[Dominant angles and paired wall faces]
    C --> D[Structural walls and candidate openings]
    D --> E[Room components and apartment ownership]
    E --> F[Room measurement and B.F. check]
    F --> G[Verified repeat-layout consensus]
    G --> H[Overlay and structured results]
```

### Segment evidence and wall construction

- **Scale-aware filtering.** The code filters short segments in physical units, rejects dense clusters of short speckle-like detections, tiles large images at overlapping boundaries, and merges compatible collinear detections. A local stroke that is long enough to detect still needs separate structural evidence.
- **Orientation-aware pairing.** For two candidate wall faces, compare undirected angle, perpendicular separation, overlap along the wall and supporting ink. The separation is meaningful in metres. Rasterize accepted pairs into bands, supplemented by structural ink for filled or hatched construction. This explains how a hollow wall can be protected even though its middle is light.
- **Doors and topology.** Directional closing and swing/jamb evidence propose openings. The analyzer retains explicit opening information for connectivity, while physical wall evidence constrains attachment and filling. A doorway can be a graph edge without assigning the door threshold to a room.
- **Local exceptions remain necessary.** Furniture, four-line window symbols, staircase treads, overprinted renovation marks and scan damage can still look structural. Wall pairing and downstream fixture, facade, stair and terrace handling do a substantial part of the work. The repository also contains a source-specific residential-sheet profile. Its corrections contribute to results on that sheet and should be reported separately in generalization studies.

Relevant code at the assessed revision: [segment detection](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/segments.py), [wall pairing](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/pairs.py), [wall and opening masks](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/walls.py), [pipeline](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/pipeline.py).

### Room area, OCR and repeated layouts

The geometric measurement starts with clear-interior pixels. If the scale is \(s\) pixels per metre, a room with \(N\) countable pixels has measured area \(N/s^2\). A small scale error is approximately doubled in the inverse direction in the area result. For example, overestimating pixels per metre by 1% underestimates the measured area by about 1.97%. Improving an edge detector cannot fix that error.

Room measurement uses the ownership mask, room partitioning and exclusions such as verified thresholds. OCR contributes room labels and **B.F.** floor-area captions. **F.F.** window-area captions are excluded from the room-area source. The originally measured value remains available when a sufficiently consistent printed value is selected. The total is a weighted sum of room values. Eligibility for outdoor weighting is a separate measurement policy.

The repeat-layout step compares same-scale geometry with rigid transformations and checks internal wall evidence. It reconciles totals only for accepted groups, keeps verified printed values and records the provenance of adjusted room estimates. This improves repeatability without modifying apartment ownership. An identical group total is evidence of consistency, not independent proof of its absolute accuracy. [Room areas](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/room_areas.py), [repeat matching](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/repeat_layouts.py), [consensus](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/layout_consensus.py).

## 3. Comparison of approaches

| Approach                                           | Advantages for architectural plans                                                                                                                                                        | Disadvantages on this input                                                                                                                                                                                                                                                                                   | Best role here                                                                                                                                                                                                                                                                                                                      |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **LSD + wall pairing**                             | Finite endpoints, measured direction, local support and direct representation of paired faces. Naturally expresses multiple orientations and exposes intermediate evidence for debugging. | Broken or weak edges may fragment. Parallel cabinet and window strokes can imitate wall pairs. Long façade runs may cross tile seams. Pairing and topology remain downstream responsibilities.                                                                                                                | Primary structural proposal stage, backed by raster validation.                                                                                                                                                                                                                                                                     |
| **Probabilistic Hough**                            | Global voting can recover dominant alignments from separated edge pixels. Finite segment output is available through `HoughLinesP`. Mature and readily available in OpenCV.               | Accumulator quantization and vote, gap and length thresholds affect continuity and localization. Dimension lines and repeated hatching also vote strongly. A generous gap can join separate wall pieces across real openings.                                                                                 | Compatibility fallback and a useful detector-only ablation with the rest of the pipeline held fixed. [OpenCV Hough tutorial](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)                                                                                                                                          |
| **Raster morphology and connected components**     | Efficient traversal of contiguous regions. Gap closing and flood filling produce masks directly. Straightforward in typed arrays and effective on clean, mostly orthogonal drawings.      | Pixel-neighbourhood rules are sensitive to scale, stroke thickness, direction and gap size. Breaking one boundary can change the topology of an entire component. A single isotropic closing can simultaneously merge nearby objects and round corners.                                                       | Essential for local repair, mask construction and labeling. The built-in TypeScript engine uses this family as its main structural representation.                                                                                                                                                                                  |
| **Directional morphology / oriented filters**      | Long, narrow kernels preserve aligned evidence and suppress isolated dots. Works efficiently when orientation estimates are good.                                                         | Kernel length trades continuity against false joins. Finite angle sets can miss locally skewed plans. A rotated raster can change the support of thin strokes. A persistent long line could still be a dimension or frame.                                                                                    | Complement to finite line proposals. Apply per local angle where supported, then test topology independently.                                                                                                                                                                                                                       |
| **Distance transform and watershed / Voronoi**     | A distance field captures clearance and suggests necks between larger interiors. It can distinguish thick filled strokes from very thin ink when the input is well separated.             | A double-line wall has light space between its faces. Distance from ink alone can interpret that space as free. Furniture and text create spurious maxima or seeds. Wide archways and narrow corridors can each violate a single split rule.                                                                  | Room refinement and clearance evidence after trustworthy barriers exist. Published room segmentation comparisons on navigation maps are informative but use a different input domain. [Bormann et al., ICRA 2016](https://ftp.osuosl.org/pub/ros/ros_wiki_mirror/attachments/ipa_room_segmentation/article.pdf)                     |
| **Skeletonization and graph reconstruction**       | Converts long ink structures to centerlines, junctions and branches. Useful for tracing connectivity or exporting vector graphs.                                                          | Thinning discards thickness unless retained in a separate field. Double lines can form parallel branches or small cycles. Hatches and text produce spurs. A centerline does not directly identify a room’s clear inner face.                                                                                  | Secondary topology diagnostic or vector export after wall classification. [Zhang and Suen, 1984](https://teaching.vda.univie.ac.at/ipa/18w/Lab3/Zhan-Suen_algorithm.pdf)                                                                                                                                                            |
| **Learned segmentation and learned vectorization** | Can learn symbol semantics and combine context across a room. A junction model plus geometric post-processing can produce vector structures.                                              | Annotated scans representative of the target archive are needed for trustworthy validation. Thin boundaries can disappear during resizing. A model trained on clean marketing plans may behave differently on noisy, rotated or colour-coded archival drawings. Deployment adds model and runtime management. | Promising as a fixture or door classifier, or a source of alternate wall proposals, once an independently labeled scan corpus exists. [CubiCasa5K](https://arxiv.org/abs/1904.01920), [Liu et al., ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Liu_Raster-To-Vector_Revisiting_Floorplan_ICCV_2017_paper.pdf) |
| **Native PDF/CAD vector extraction**               | Preserves authored line coordinates and, where available, text geometry and layers. Avoids reconstructing geometry that already exists digitally.                                         | Raster-only scans contain no original wall vectors. A vector PDF may mix wall ink with dimensions and symbols in the same drawing stream. Extracted segments still need semantic grouping and reliable scale.                                                                                                 | Preferred input route when usable vectors exist, with a raster fallback for historical scans.                                                                                                                                                                                                                                       |

A Gabor filter bank is a related directional alternative. It gives graded support at selected orientations and spatial frequencies, which can help detect faint regular linework. The frequency selectivity can also amplify hatch patterns, and its response does not directly yield wall endpoints or an opening graph. A useful experiment would feed Gabor responses into the wall-evidence stage and measure boundary precision at fixed doorway recall. [OpenCV image filtering reference](https://legacy-docs.opencv.org/3.4/d4/d86/group__imgproc__filter.html)

The hybrid uses each representation where it carries the most information: line segments for structural hypotheses, raster masks for connectivity and ownership, caption tokens for published measurements, and a restricted geometric comparison for repeats. A detector replacement should be judged by the downstream consequences of its evidence rather than by line-detection quality alone.

## 4. The TypeScript implementation and the observed trade-off

The TypeScript implementation is a genuine second analyzer, not a front-end wrapper around LSD. In the Next.js application the server action can run `lib/analyze.ts` directly. The separate Python path sends work to the FastAPI service and maps its result back into the site’s result format. The TypeScript path uses raster connected components, wall extent filtering, closing and adjacency from closure-added pixels. It also has orientation detection and rotated passes; describing it as axis-aligned only would be inaccurate. Geometry and OCR operate at different raster resolutions, and OCR uses the Tesseract.js worker. [Engine selection](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/lib/engine.ts), [TypeScript analyzer](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/lib/analyze.ts), [service adapter](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/lib/python/map.ts).

**Strengths.** It deploys with the Node application, can run without the additional Python service, exposes useful warnings about mismatched printed areas, and provides an independent comparison. In the measured Example 1 crops it returned all eight expected groups. A simple deployment can be more valuable than a small absolute accuracy gain when the drawings are clean and a human will review the output.

**Why its current results are weaker for this task.** Its wall and opening hypotheses depend more directly on connectivity and morphology of the raster. A sparse partition and a nearby cabinet may produce comparable connected structures, and the same gap width has different effects depending on local orientation and stroke quality. Once a false raster connection is present, later area calibration cannot recover its intended ownership. The current LSD-led engine adds stronger explicit structural evidence earlier in that chain and an explicit repeat-layout reconciliation later. These are differences between the shipped engines, independent of the languages used to implement them.

## 5. What was measured

### Example 1: direct comparison of the two available engines

Both engines were run with OCR on the same two normalized page crops, using their existing preprocessing and default settings. Predicted totals were compared by the repository’s `P1-A*` and `P2-A*` identifiers. Mean absolute percentage error (MAPE) is the average of \(100|A*{pred}/A*{ref}-1|\). These are stored project reference totals. Their provenance does not justify treating them as independently surveyed areas.

| Engine              | Crop 1 MAPE | Crop 2 MAPE | Combined MAPE | Groups returned |
| ------------------- | ----------: | ----------: | ------------: | --------------: |
| Built-in TypeScript |       5.03% |       1.65% |     **3.34%** |           8 / 8 |
| Python LSD-led      |       0.34% |       2.81% |     **1.58%** |           8 / 8 |

The combined reduction is about **1.76 percentage points**, or **53% relative**. The TypeScript analyzer was closer on the second crop in this run. The LSD-led implementation performed better across both crops together and gave identical published totals for the verified repeat pairs. Crop-specific results also show why one global average should not replace inspection of outliers. This is a one-off measurement at snapshot `06a73b4`; the Example 1 reference totals and evaluator are no longer part of the repository. [TypeScript CLI](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/scripts/analyze.ts).

### Example 2: whole-sheet area coverage and Python fill overlap

The current TypeScript CLI was run on the full Example 2 source PDF with OCR enabled. To reproduce the repository's existing area-number protocol, both engines' totals are matched one-to-one to the 15 values in the evaluator's `PRINTED` table, greedily by smallest relative error under a 15% cutoff. This permits numeric matches between different spatial locations and can miss a possible matching that a global assignment would find. It is **an area-distribution diagnostic**, not an apartment identification score. Its mean error counts matched cases only, so report match coverage beside it.

| Engine              | Apartments returned | Matched area values | Mean absolute relative error among matches |
| ------------------- | ------------------: | ------------------: | -----------------------------------------: |
| Built-in TypeScript |                  15 |             14 / 15 |                                      3.16% |
| Python LSD-led      |                  15 |             15 / 15 |                                      1.78% |

The Python fill IoU was **0.8475 raw** and **0.9194 after alignment**. The evaluator uses the ownership mask, aligns the reference by ECC on ink maps, and measures inside the reference fill’s bounding box with a margin after excluding label regions. This measures fill overlap where reference fill exists. A comparable TypeScript IoU was not collected. Scoring the TypeScript rendered PNG by colour saturation against the Python ownership mask would mix differences in rendering with differences in segmentation. Use equivalent binary ownership masks for a future IoU comparison. [Example 2 evaluator and reference totals](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/scripts/eval_example2.py), [overlap implementation](https://github.com/Alex-Kostenko/apartment-areas/blob/06a73b4/LSD/lsd_plan/evaluate.py).

### Repeatability and error measure different properties

On the full Example 1 sheet, four repeat groups received common totals of 104.08, 84.06, 81.84 and 63.79 m². On Example 2 the two verified trios received 60.19 and 81.89 m². The same group has the same underlying total; the overlay formats the number for display. Some stored reference totals differ within a verified repeat group, so enforcing equality can increase individual errors even as overall error falls. Across the 23 reference apartments used in the repeat experiment, full-sheet MAPE moved from **2.23% to 1.97%**. Ownership masks were checked pixel for pixel against their pre-consensus outputs. This is an area-consistency result, not a segmentation improvement attributable to repeat consensus.

### Example outputs in `results/`

The `results/` folder holds curated demo material. The raw CLI output used for the measurements above (CSV files, logs, overlays) was removed in `e7c6b67`. The numbers in this document refer to snapshot `06a73b4`, and the links above are pinned to it.

| File | Content |
| --- | --- |
| [`example_1_result_python.png`](../results/example_1_result_python.png) | Example 1 coloured plan from the Python LSD-led engine |
| [`example_1_result_ts.png`](../results/example_1_result_ts.png) | Example 1 coloured plan from the built-in TypeScript engine |
| [`example_2_result_python.png`](../results/example_2_result_python.png) | Example 2 coloured plan from the Python LSD-led engine |
| [`example_2_result_ts.png`](../results/example_2_result_ts.png) | Example 2 coloured plan from the built-in TypeScript engine |
| [`example_1_demo.mp4`](../results/example_1_demo.mp4) | Screen recording of the site analysing `samples/example1_input.pdf` |
| [`example_2_demo.mp4`](../results/example_2_demo.mp4) | Screen recording of the site analysing `samples/example2_input.pdf` |
| [`custom_areas_demo.mp4`](../results/custom_areas_demo.mp4) | Screen recording of selecting custom regions on a sheet |

The paired PNGs give a visual side-by-side of the two engines on the same input. They are rendered overlays, not binary ownership masks, so they are not suitable for computing IoU (see the Example 2 note above). Compare them with `samples/example1_reference.png` and `samples/example2_reference.pdf`.

### Limits and a stronger follow-up benchmark

- **Coverage:** only two project inputs were assessed here. Example 1 uses crop-based area references; Example 2’s colored reference covers a limited region. Neither proves performance on unseen archives.
- **Metrics:** fill IoU measures overlap, not the correctness of separate apartment IDs, doorway connectivity, room classification or printed caption association. Alignment can remove scan displacement that a downstream consumer may still care about. Record aligned and raw IoU alongside unique matches and reference coverage.
- **Comparability:** this is a comparison of the current engines, including different rasterization, OCR and heuristics. A detector study should hold the renderer, calibrated scale and all downstream stages constant and switch only LSD versus Hough. A runtime study should fix hardware and concurrency and measure multiple cold and warm runs.
- **Acceptance:** add a held-out set stratified by scan quality, orientation, paper format and drafting style. Annotate clear interior polygons, real door connections, apartment membership and repeat identities independently. Measure apartment split/merge rate, doorway precision and recall, area error per flat, repeat false matches and abstention rate. Include equal-footprint apartments with different partitions as hard negatives.
- **Operational cost:** Python/OpenCV plus native OCR gives useful geometry and diagnostics at the cost of another runtime, memory budget and service dependency. TypeScript remains a credible fallback. A learned component should enter as an isolated proposal generator first and earn replacement of structural stages on the held-out evaluation.

## Reproducing the area comparison

Only the Example 2 comparison can be reproduced from the current repository. Run from the repository root with the project dependencies installed and both OCR runtimes configured. Write CLI output to a separate directory so the curated files in `results/` stay unchanged.

```bash
npm run analyze -- samples/example2_input.pdf --lang en --out /tmp/apartment-ts-example2
(cd LSD && ../.venv/bin/python scripts/eval_example2.py)
```

`eval_example2.py` prints the Python engine's fill IoU and area matches and rewrites the tracked `LSD/reports/example2.json`, so use a disposable checkout when preserving that report matters. For the TypeScript engine, apply `match_areas` from `LSD/scripts/eval_example2.py` to the `area_m2` values in the generated CSV.
