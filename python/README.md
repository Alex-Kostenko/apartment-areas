# Plan analysis with OpenCV

A standalone Python CLI. It takes a PDF or an image and writes a coloured plan as PDF, PNG, JPEG, WebP, TIFF or BMP. The PDF output contains the annotated raster of the chosen page or region. The CLI also prints a single JSON document to stdout and, on request, writes a CSV.

## Install and run

From the repository root. Verified with Python 3.13.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r python/requirements.txt
.venv/bin/python python/analyze_plan.py samples/example2_input.pdf colored.png --csv areas.csv
.venv/bin/python python/analyze_plan.py plan.png colored.pdf --dpi 300 --scale 100
```

- `--page 2` selects the second PDF page. The first page is processed by default.
- `--crop 0.45,0.055,0.40,0.415` sets page fractions as `x,y,width,height`.
- `--scale 100` means a 1:100 drawing scale. The script takes physical sizes from the PDF; for an image it uses the embedded DPI or `--dpi`. `--pixels-per-metre` sets the scale directly, in source-image pixels or PDF rasterisation pixels.
- `--rooms corners|kernel` selects room detection. `corners` (the default) finds wall corners with the Harris detector and joins corners on the same row or column, closing doors and windows (`room_detect.py`, based on the answer at https://stackoverflow.com/a/54277790, CC BY-SA 4.0). `kernel` closes gaps with linear kernels.
- Blocks rotated relative to the sheet axes (corner buildings) are found automatically (`wings.py`): the wall direction is taken from Hough lines, the block is analysed in a rotated frame and substituted for the result in the sheet frame. Works without `--seed`.
- `--corner-threshold 0.1` sets the fraction of the strongest Harris response that counts as a corner.
- `--no-ocr` turns off text reading. By default, automatic mode calls `tesseract` (the `deu` model is preferred, including the one from the repository's `@tesseract.js-data/deu` package when it is not installed system-wide). The script works without Tesseract; `warnings` then carries a note. OCR reads "Küche": a group with several kitchens is split into apartments by kitchen count (each part must be ≥ 32 m²); "Treppenhaus/Podest" labels exclude a room; printed areas such as "B.F. 16.50 m²" or "BF: 16.5 m²" are added to the report. For diagonal wings, OCR checks the text direction after rotation. Window-area labels "F.F." are excluded.
- `--min-area 8` drops automatic groups smaller than this area (m²) when there is no `--seed`.
- `--opening 1.2` sets the width of openings the algorithm tries to close when separating rooms.
- `--seed A5:0.306,0.626` ties a room to the apartment with that ID. Repeat the ID for its separate rooms. In normal mode with seeds, the script also propagates the ID to adjacent rooms through the opening graph.
- `--seed-only` restricts the fill to rooms explicitly marked by seeds.
- `--exclude 0.40,0.51` excludes the room at that point. Points for both options are fractions of the cropped image, measured from its top-left corner.

A short example with selective fill on the second plan:

```bash
.venv/bin/python python/analyze_plan.py samples/example2_input.pdf selected.pdf \
  --opening 0.85 --seed-only \
  --seed A5:0.263,0.616 --seed A5:0.306,0.626 --seed A10:0.593,0.689
```

## Contract for future integration

Exit code `0` means the script wrote the file. The JSON contains `page`, `output`, `mode`, `width`, `height`, `apartments` and `warnings`. An `apartments` entry has `id`, `area_m2`, `pixels`, `rooms`, `printed_read_m2` and `printed_rooms`. `printed_read_m2` is the sum of the legible printed room areas of the apartment, and `printed_rooms` is how many rooms were read; compare it with `area_m2` only when every room of the apartment was read (digits are hard to read on a 188 dpi raster, so the sum is usually incomplete). If the physical scale is unknown, `area_m2` is `null`. An empty list together with a warning means the script found no usable outlines. Input or output errors go to stderr with exit code `2`.

The geometry is built from stroke directions, closing of door gaps and OpenCV connected components. Automatic groups need review. Semantic classification of balconies and furniture is not implemented, and OCR on small scans misses some labels. On complex scans, apartments can merge, outlines can be incomplete and areas outside the building can be filled. IDs of automatic groups are generated for the current run.

```bash
.venv/bin/python -m unittest discover -s python -v
```
