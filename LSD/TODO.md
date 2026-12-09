# TODO: fill bugs from review (example2, LSD backend)

Every item has a regression test. Synthetic: `tests/test_regressions_fill.py`
(the apartment from `tests/plan_fixture.py` in 4 orientations: 0°, mirrored, 41°, −45° mirrored).
Real: `tests/test_regressions_example2.py` (probes on `samples/example2_input.pdf`).

- [x] **T1. Room corners are not 90°** (rounded/cut at 45°, "steps" in the wings).
  Causes: (a) in the main frame, closing of openings also runs along the wing angles (±45°) and cuts corners;
  (b) in the diagonal wings the fill morphology works in the sheet axes.
  Fix: analyse each rotated block in its own (aligned) frame and compose it back;
  directional closing only locally, where the walls have that angle.
  Tests: `test_room_corners_are_square`, `test_fill_edges_follow_wall_angles`.
- [x] **T2. Partitions between rooms are painted** (A14: diagonal double wall; kitchen|bathroom).
  Tests: `test_partitions_stay_white`, `test_example2_partitions_white`.
- [x] **T3. Kitchen counters along the wall are not painted** (cells, hatched stove).
  Tests: `test_furniture_and_sanitary_are_filled[counter*]`, `test_example2_fixtures_filled`.
  Cause: the apartment touched a cell between two others (and the wall) along less than 40% of its perimeter.
  Fix: pockets are filled in rounds (neighbouring cells already assigned provide contact), contact is counted
  only on the perimeter outside thick walls; elongation is judged by shape (diagonal wall cavities are not taken).
  Probe "counter cell at wall" 0.04 → 0.06 m: at 41° its 3x3 touched the wall ink (grey 0).
- [x] **T4. The bathtub and WC fixtures (washbasin, toilet, W.C. nook) are not painted.**
  Tests: `[bathtub*|wc*]`, `test_example2_fixtures_filled`.
  Cause: the bathtub rim (two parallel lines) is a closed ring of "partition" bands, and its interior is
  a separate room without doors outside the apartment. Fix: a ring of bands around an area ≤ 2.5 m² is not a wall
  (`drop_fixture_rings`); ungrouped small rooms (up to 1.6 m²) also count as pockets; thin furniture outlines
  inside one apartment's fill are painted (`fill_fixture_lines`).
  Test fixture: `to_px` for the mirrored variants shifted the probe by 1 px (`canvas[:, ::-1]` gives W-1-X).
- [x] **T5. The built-in wardrobe niche is not painted.** Tests: `[wardrobe*]`. Same change as T3 (corner cell between thick walls).
- [ ] **T6. The apartment does not fall apart and its area is plausible after the fixes.**
  Test: `test_whole_flat_is_one_apartment_with_plausible_area`; metrics from `scripts/eval_example2.py`
  (IoU ≥ 0.90, ≥14/15 areas) and `scripts/eval_example1.py`.

## example1 (modern drawing, `samples/example1_input.pdf`)
Real probes: `tests/test_regressions_example1.py` (plan 1: `--region 0.45,0.055,0.40,0.415`,
plan 2: `--region 0.452,0.527,0.40,0.41`).

- [x] **T7. Kitchen counters along the stairwell wall are not painted** (plan 1: kitchens of A1 and A2, a column of cells
  with stove/sink). Test: `test_example1_counters_filled`.
  Cause: the stair "comb" also picked up the counter cell lines behind the wall, and the 1.5 m landing allowance
  spilled through the walls into the kitchens and hallway. Fix: a comb with a wall running along through it is not stairs;
  the landing allowance applies only where free space reaches from the flight without crossing walls.
- [x] **T8. The hallway (Vorplatz 1) is only partly painted**: the strip by the door and the door swing area are white
  (plan 1, A1). Test: `test_example1_hall_filled`. Same cause as T7.
  The "strip by stairs" probe sat on the kitchen|hallway partition line (y=875); moved into the hallway strip (y=885).
- [x] **T9. A whole Bad/WC room stayed unpainted** (plan 2, A1: a room with an arc door and fixtures).
  Test: `test_example1_bathroom_filled`.
  Cause: fixture/door-leaf lines parallel to a partition produced false "thick walls"
  (the pair "partition + bathtub outline"), the room shrank, the walls looked like walls between apartments, and the piece
  cut off by the line (<3 m², no doors) dropped out. Fix: in a 3-line chain with unequal gaps we keep
  the narrow pair (`chains.narrow_chain`); a wide band along a longer partition is a furniture outline
  (`drop_fixture_bands`); a room separated from a grouped one by a single line is attached
  (`attach_line_split`); splitting oversized groups takes into account parts attached only along a wall.
- [x] **T10. The wardrobe niche by the kitchen (end of the kitchen row) is not painted** (plan 2). Test: `test_example1_niches_filled[kitchen niche]`.
  The probe sits in the bottom cell of the kitchen row (checked visually); painted after T1/T2 and T3.
- [x] **T11. The WC/GARD. (wardrobe) nook is not painted** (plan 2). Test: `test_example1_niches_filled[wc gard]`.
  The probe (395, 1035) was in the dining room (chairs); moved into the GARD. nook (684, 1012); T3/T4 fill it
  (a ~0.8 m² pocket between lines, rounds, furniture outlines).

## Example 1, plan 2 (screenshot 2026-12-08)

- [x] **T12. Kitchen A2 by the stairs: the worktop with stove along the left wall is not painted** (the bottom cells are painted, the top and the strip by the stove are not, the fill edge is stepped). Test: `test_example1_plan2_kitchen_counter_filled`.
- [x] **T13. The terrace above kitchen A2 (beyond the exterior wall) is painted as part of the apartment** (visible with `ocr=False`). Test: `test_example1_plan2_terrace_unpainted`.

## Example 2, kitchens in other sections (screenshots 2026-12-08)

- [x] **T14. Kitchen-row cells (sink, worktop) are not painted**: A2 (left wing, sink), A8 (two top cells), A11 (bottom part of the worktop). A10 and A13 are already painted and are kept as regressions. Test: `test_kitchen_cells_filled`.
  Thin furniture lines were lost in the wall mask, so several cells merged into one non-compact pocket.
  Re-splitting by ink restores the cells, after which the same shape and apartment-contact constraints apply.
- [x] **T15. Section 7, apartment A4: the top-left corner of Zimmer 1 under the window is not painted** (screenshot 2026-12-08). The white triangle existed before `d9fda9b`; it was fixed together with T14 and full-resolution OCR, and the test guards against regression. Test: `test_a4_room_corner_under_window_filled`.

## Windows (screenshots 2026-12-08)

- [x] **T16. Window niches in the exterior wall are painted** (kitchens, WCs and rooms along the façades of the main block and both diagonal wings). Windows must stay white, as in the reference. Test: `test_window_niches_unpainted`.
  Niches got into room labels through line gaps or were painted as small pockets.
  The fill is cut along narrow outlines next to exterior space. If the inner outline is broken,
  its position is confirmed by the inner face line and the side reveals.
  The A4 probe (2058, 1793) was in the rectangular bay by the stairs. Moved into the Zimmer 1 window
  on the bottom façade (1952, 2257). The A5 probe was shifted 1 px away from the ink.

## Bathrooms and kitchens by room classification (screenshots 2026-12-08)

- [x] **T17. W.C./Bad rooms are not part of the apartment** (A12, A13, A14; only the bathtub is painted as furniture, and in A12/A13 the fill partly leaks in from below as a blotch). Doors are not detected as openings, so the room belongs to nobody. Classify rooms by fixtures (bathtub, toilet, washbasin; stove/sink for kitchens) and OCR labels (Bad, W.C., Küche): such a room is private and joins the adjacent apartment across a thin partition, never across a load-bearing wall, stairs or the street. Walls and partitions stay white. Test: `test_bathroom_rooms_filled` (+ partition cross-sections).

  False chords of door arcs cut through the floor of A12/A13/A14, and in A1 and A5 left separate white areas.
  Fixture and kitchen appliance outlines are identified by their size in metres and the shape of rotated rectangles.
  Suspicious chords near fixtures are removed, and missing partitions are restored from parallel ink lines.
  Probes check the bathrooms and kitchens of A1–A15 with and without OCR, and the white partitions of A5/A12/A13/A14.
- [x] **T18. The hatched grid (drain board) in the kitchen row is not painted**: the paper between hatching lines must be filled like the rest of the worktop (A1, A2, A8, A11, A12 at 0–12 %, A3 partly). Hatching lines and walls stay unpainted. Test: `test_hatched_drain_boards_filled`.
- [x] **T20. In wing bathrooms, a 7–14 px white floor strip remains along the stairwell wall** (A1 in the left wing, A15 in the right; screenshots 2026-12-08). The fill reaches the inner wall line; the wall itself stays white. Test: `test_bathroom_strip_along_stairwell_wall_filled`.
  The side allowance of the stair mask wrapped around the wall ends and took the floor behind it. During rendering
  the strip behind the side wall is returned to the single adjacent apartment. Probes cover both wings
  and the main block with and without OCR, checking white walls, flights and landings.

## Stairwells (screenshot 2026-12-08)

- [x] **T19. The shared landing between apartments (Geschosspodest) is painted**: in section 11 the right half of the landing under the flight next to A13 is green. Landings and flights belong to no apartment in all sections and both wings, with and without OCR; partitions are white, apartment hallways next to the landing are painted. Tests: `test_stairwell_landings_unpainted` (example2), `test_example1_landings_unpainted`.
  Cause: in section 11 the dimension line "1.44/1.96" and figures cross the right flight, so its steps break into fragments
  and the segment comb finds only the left flight. The landing allowance (1.5 m) covered only the left half, and the right half
  became a separate room that joined the apartment through A13's entrance. Fix (`stair_partners.py`): next to a
  detected flight, a second flight is searched in the ink raster where the step lines repeat at the same positions
  (offset 0.85–1.55 m, ≥80 % of steps, not solid ink, no wall along it). Such a flight gets its own landing
  allowance, bounded by walls. Thresholds are in `stair_config.py`.


- [x] **T22. The storeroom in A3 at the junction with the left wing is not filled**: a false bridge from the door-arc detector cut the storeroom into pieces smaller than the minimum room area. We restore the original outline and attach the room through a confirmed free opening. Test: `test_service_room_gaps_filled` (`A3 closet …`).

## "Fenster" windows in room walls (screenshots 2026-12-08)

- [x] **T21. Windows labelled "Fenster" are painted** (Zimmer 1/2 of apartments A4, A6, A7, A9, A11 in the main block). The window frame is a stack of parallel lines through the wall between two jambs, with floor on both sides, so there is no exterior space nearby. The paper between the frame lines and in the jambs must stay original, and the floor next to it painted. Tests: `test_fenster_windows_unpainted`, `test_floor_beside_fenster_windows_painted`.
  T16 only cuts niches next to exterior space, and broken glazing lines let the room fill in between the frame lines.
  `glazing.py` looks for a narrow glazing strip with a closed jamb at each end and a stack of parallel lines,
  and cuts the frame back to the last solid line extending past the ends of the glazing (the label under the window is not affected).
  Windows without a recognised label were found the same way: A8, A10 and the diagonal window of A2 in the left wing.
  IoU example2 drops 0.9205 → 0.9165: the reference paints the window frames of A6–A9.


## "Fenster" window reveals and A1 floor by the window (screenshots 2026-12-08)

- [x] **T23. "Fenster" window jambs are painted, while the A1 floor by the diagonal window stays white.** A jamb is a closed box inside the outer outline with thin cells between them (an L-shaped strip at the side, strips at the top/bottom); all of this is wall and must stay original paper at both ends of each window (A4–A11 in the main block, A2 and A1 in the left wing, with and without OCR). In apartment A1 (left wing, "Fenster" window with dimension "2.00" between Zimmer 2 and the hallway) the white floor area between the wall corner and the jamb, the white strip under the frame and along the Zimmer 1 wall must be painted as A1; the frame and jambs of this window stay white. Tests: `test_fenster_windows_unpainted` (`… left/right`, `A2 jamb cells`, `A1 jamb boxes`, `A1 Zimmer 2`), `test_a1_floor_beside_its_window_painted`.
  Jambs: `glazing.py` cut out only the box on the glazing strip's axis, and the thin cells between the box and the outer outline
  disappeared when lines were closed and were painted as pockets. Now (`glazing_jambs.py`) we cut out the whole jamb zone
  between the frame lines from the end of the glazing to the far side of the box (+0.25 m), except paper leaving the zone (floor, wall cavity).
  A1: the long closing used to recover a leaking room (EXTERIOR_RECOVERY_SEAL_M) filled the concave corners of Zimmer 2
  (between the wall corner and the jamb, along the Zimmer 1 wall), and those pixels stayed "exterior": the floor was not painted,
  and `clean_fill_edges` also trimmed the fill next to them. `seal_barriers.py` returns a piece of the seal surrounded by a single room
  with no contact with exterior space: paper reachable from the floor without crossing a line becomes room floor, and cells between lines
  (a thin wall cavity, a frame) are simply not exterior. This happens only on the final labelling, so the first pass does not let new lines into walls.
  The A1 window glazing is an L-shaped strip (the sash line does not reach the jamb); `glazing_strip.py` takes the strip from the median
  strip along the span if it contains ≥60 % paper. IoU example2 0.9168 → 0.9164 (the reference paints the jambs), example1 unchanged.

## Bathtubs (screenshots 2026-12-08)

- [x] **T24. Bathtubs are not fully filled**: a bathtub is drawn as a double rectangle (outer rim and basin, sometimes a drain) against the bathroom wall. The paper between the rim lines stays white in A1, A2, A4, A5, A7, A8, A10, A14 (both wings and the main block). The rim must be filled with the apartment colour, like the basin; ink lines do not change, and the core of the adjacent room wall stays white. Tests: `test_bathtub_rims_filled`, `test_walls_beside_bathtubs_unpainted`, `test_example1_bathtub_rims_filled`.
  Cause: the outer rim and the basin line run parallel at the thickness of a thin partition, so the line-pair detector
  took the rim side for a partition band. The paper in the band became wall and belonged to no room.
  `drop_fixture_rings` only removes bands that close a ring by themselves; the rim of a bathtub standing in a corner touches
  wall bands and was not considered a ring. Fix (`bathtub_rims.py`): a partition band lying entirely within the outline
  of a detected bathtub with a `BATHTUB_RIM_REACH_M` (0.14 m) margin is a rim, not a wall. The adjacent room wall extends past
  the ends of the bathtub and stays a band. Bathtub rims in example1 (plan 1) and narrow strips next to
  kitchen worktops on plan 2 are filled the same way. IoU example2 0.9168 → 0.9180; mean error example1 4.70 % → 4.64 %.

## Room corners and fill boundaries (screenshots 2026-12-08)

- [x] **T25. Room corners must be filled, and the fill must not go beyond the room.** White wedges and cut corners where the floor meets the wall (A10 Zimmer 1/2 and the bay window corner, the A2 kitchen by the wing façade, the sharp A2 corner at the A2/A3 junction), and fill on the paper between wall lines and beyond the outer façade line (the hatched A2/A3 junction, the hatched façade walls of A1, the cavity and outer corner of the A13 bay window, the strip under the A11 bay window). The floor is painted up to the inner wall line with sharp corners; walls, hatched walls and outdoor space stay white. Tests: `test_room_corners_filled`, `test_wall_paper_between_lines_unpainted`, `test_fill_stays_inside_the_facade` (with and without OCR).
  Wedges: false door-arc chords and façade sealing bridges cut off a room corner as a piece smaller than the minimum
  room and pocket area, so it stayed white. `cut_corners.py` gives such a compact piece (≤0.35 m², width
  ≥0.12 m) to the single room around it if there is no exterior space or stairs nearby.
  Walls: gaps in scanned lines let room labels into double-wall cavities, `reclaim_furniture`/`fill_holes`
  took hatched and diagonal walls (the bbox thin-strip test does not see diagonals), and the bay window and
  façade cavities of A1 passed the inscribed-radius test at the corners. `wall_cavities.py` clears paper between two straight thin
  lines (≥0.9 m, sum of distances ≤0.28 m) or between a line and exterior space, except bathtub rims and the fixture zone.
  `fill_pockets` no longer fills pockets touching exterior space and treats cavities as walls.
  IoU example2 0.9168 → 0.9180, matched 14; example1 unchanged. Remaining: the lower vertical cavity of the A13 bay window (as before).


## Apartment area as the sum of room areas (T26)

- [x] **T26. Apartment area = weighted sum of its room areas.** A room is a real architectural space (Zimmer, Küche, Bad, WC, Flur, Abstellraum, …) measured by clear dimensions (WoFlV § 3); the API returns for each apartment a list of rooms with area, type and value source (`measured` | `printed`), and `area_m2` equals Σ(area × weight). The weight is 1.0 for indoor rooms and `OUTDOOR_AREA_WEIGHT` (0.25) for a balcony/loggia/terrace belonging only to this apartment. Shared stair landings are not counted. Painting (`owner`) does not change. Full description: `prompts/T26-room-sum-area.md`.
  Status: done. Room masks are implemented (`room_*.py`), all T26 tests pass; `area_m2` = Σ(area × weight) with the chosen value source (`measured` | `printed`). The ambiguity of outdoor spaces (balcony/terrace) is described in `QUESTIONS.md`.
  Check: example2: IoU 0.919397960737 (unchanged), 15/15 matches, A1=7, A11=6, A12=6, A13=7 rooms; all weights sum exactly; min room 1.107 m², max unassigned 0.067 m².
  example1: mean error 2.364 % (was 2.572 %), no unmatched groups.

## Repeat layout consensus (T27)

- [x] **T27. Repeat layouts via consensus.** Same-scale silhouettes plus internal walls; consensus preserves B.F. and is the display/room-estimate provenance. Exact groups on example1 and example2. Cropped DG integration test (`tests/test_regressions_repeat_crop.py`) now runs production mode (`ocr=True`, skipped if tesseract is missing): without captions grouping and masks differ and A2/A4 lack matching wall evidence, which is legitimate abstention.
