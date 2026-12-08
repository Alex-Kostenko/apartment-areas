# Setup on a clean machine

How to set up the site (Next.js) and the Python LSD analyzer on a new computer, from scratch.

Tested on macOS; the steps are the same on Linux. On Windows use WSL (Ubuntu): the npm scripts call
`../.venv/bin/python`, a path that does not exist on native Windows.

## 1. Prerequisites

| Tool | Version | Used for |
|---|---|---|
| Git | any | getting the code |
| Node.js | 20.9 or newer (tested on 24) | the site |
| Python | 3.9 or newer | the LSD analyzer |
| Tesseract OCR | 4 or newer (tested on 5.5) | reading labels on the plan |

macOS (with [Homebrew](https://brew.sh)):

```bash
brew install git node python tesseract
```

Ubuntu / Debian / WSL:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip tesseract-ocr
# Node 20+ (distribution packages are often older):
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
```

Check:

```bash
node --version        # v20.9+
python3 --version     # 3.9+
tesseract --version   # 4.x or 5.x
```

## 2. Get the code

```bash
git clone https://github.com/Alex-Kostenko/apartment-areas.git
cd apartment-areas
```

All commands below run from the repository root (`apartment-areas/`) unless stated otherwise.

## 3. Site dependencies

```bash
npm install
```

This also installs the German OCR model package `@tesseract.js-data/deu`, which step 4 reuses.

## 4. Python analyzer (LSD)

The virtual environment must be `.venv` in the repository root: the npm scripts point to that path.

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r LSD/requirements.txt
```

Install the OCR models (German, English, osd) into `LSD/tessdata`. Run once, after `npm install`:

```bash
npm run lsd:setup
```

German comes from `node_modules` (hence step 3 first); English and osd are copied from the system
Tesseract. Anything missing is downloaded from GitHub (`tessdata_fast`). To re-download all models:
`cd LSD && ../.venv/bin/python scripts/setup_tessdata.py --force`.

## 5. Run

Use two terminals.

Terminal 1, the LSD service (FastAPI on `127.0.0.1:8765`):

```bash
npm run lsd
```

Terminal 2, the site:

```bash
npm run dev
```

Open http://localhost:3000, upload a plan (for example `samples/example2_input.pdf`), select
**Python (LSD)** as the analyzer in the parameters step and run the analysis.

Check that the service is up:

```bash
curl http://127.0.0.1:8765/health
```

Production build of the site instead of `npm run dev`:

```bash
npm run build && npm start
```

The LSD service does not reload on its own: after changing code in `LSD/`, stop it (Ctrl+C) and run
`npm run lsd` again.

## 6. Configuration (optional)

| Variable | Read by | Default | Purpose |
|---|---|---|---|
| `LSD_API_URL` | site | `http://127.0.0.1:8765` | address of the LSD service |
| `LSD_TESSDATA_DIR` | LSD | `LSD/tessdata` | folder with OCR models |
| `TESSERACT_CMD` | LSD | `tesseract` on `PATH` | path to the Tesseract binary |

Example: `LSD_API_URL=http://10.0.0.5:8765 npm run dev`.

## 7. Command line, API and tests

Without the site (from `LSD/`):

```bash
cd LSD
../.venv/bin/python -m lsd_plan.cli ../samples/example2_input.pdf --out out --lang en
```

Options: `--region x,y,w,h` (fractions of the page, 0..1), `--scale 100` (scale denominator),
`--dpi`, `--lang uk|en|he`, `--no-ocr`.

HTTP API of the running service:

```bash
curl -F file=@samples/example2_input.pdf -F locale=en http://127.0.0.1:8765/analyze
```

Tests and quality checks (from `LSD/`):

```bash
../.venv/bin/python -m pytest -q                 # ~2-3 min, runs the real sample plans
../.venv/bin/python scripts/eval_example2.py     # IoU against the reference, apartment areas
../.venv/bin/python scripts/eval_example1.py     # area errors
```

## 8. Troubleshooting

- **The site says the Python backend is unavailable.** `npm run lsd` is not running, or the address
  differs. Check `curl http://127.0.0.1:8765/health` and `LSD_API_URL`.
- **`../.venv/bin/python: No such file or directory`.** `.venv` was created somewhere else or under
  another name. Repeat step 4 from the repository root.
- **OCR finds nothing or misses German words.** `npm run lsd:setup` was not run, or ran before
  `npm install`. `LSD/tessdata` must contain `deu.traineddata`, `eng.traineddata` and `osd.traineddata`.
- **`tesseract: command not found`.** Install Tesseract (step 1) or set `TESSERACT_CMD`. Without it the
  analysis still runs, but apartment IDs and room labels are not read.
- **A large plan takes long.** Expected: OCR reads the sheet in full-resolution tiles. `example2` takes
  about 40-70 s; the site waits up to 280 s for the service.
