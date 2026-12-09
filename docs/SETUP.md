# Run Apartment Areas locally

This guide is for a reviewer starting with a clean checkout. The **Next.js site** exposes two analyzers. The built-in **TypeScript** engine runs in Node. The **Python LSD** engine runs in a separate FastAPI process and is the engine to select when reviewing repeat-layout area reconciliation.

## 1. Choose the runtime and verify your shell

| Tool      | Original local development environment |                         Verified clean installation |
| --------- | -------------------------------------: | --------------------------------------------------: |
| Platform  |    macOS 27.0.1, Apple Silicon (arm64) | Same host, fresh source tree and fresh dependencies |
| Node.js   |                                 26.5.0 |                                              26.5.0 |
| npm       |                                11.17.0 |                                             11.17.0 |
| Python    |               3.9.6, Xcode interpreter |                    **3.13.2**, Homebrew interpreter |
| pip       |                                 21.2.4 |                                                25.0 |
| Tesseract |                                  5.5.0 |                                               5.5.0 |
| Leptonica |                                 1.85.0 |                                              1.85.0 |
| Git       |                 2.54.0 (Apple Git-157) |                 Used to export the checked revision |

Use **Node 26.5.0 and Python 3.13.2** for the closest clean-room reproduction. The package manifests for Next.js and Sharp in this checkout declare Node 20.9 as a minimum. The clean-room check used Node 26.5.0. A newer patch release from the Python 3.13 line is a reasonable choice when exact reproduction is secondary. The existing 3.9.6 environment is recorded for comparison. Python 3.9 has reached end of life. [Python version status](https://devguide.python.org/versions/)

- **macOS:** install Git, Tesseract and a versioned Python with Homebrew as needed (`brew install git tesseract python@3.13`). Use a Node version manager to select Node 26.5.0. Homebrew generally installs the patch version available in its formula. To select exactly Python 3.13.2 if it is unavailable, use a trusted Python version manager or official installer. If Homebrew tools are missing from the terminal on Apple Silicon, initialize Homebrew for that shell with `eval "$(/opt/homebrew/bin/brew shellenv)"` (Intel Homebrew ordinarily uses `/usr/local/bin/brew`).
- **Ubuntu / Debian:** `sudo apt update && sudo apt install -y git curl tesseract-ocr`. Use a version manager for Node and Python if your distribution does not provide the desired release. If using system Python, install the matching venv support package, for example `python3.13-venv` where available. Install the distro's English and orientation OCR packs if needed, commonly `tesseract-ocr-eng` and `tesseract-ocr-osd`.
- **Windows:** use WSL2 and run the Linux commands in its shell. Keep the checkout and virtual environment under the WSL home directory. The npm scripts use Unix virtual-environment paths. Linux and WSL are documented paths that were not included in this macOS clean-room run.

Check each terminal before installing or starting services:

```bash
command -v git node npm python3.13 tesseract
git --version
node --version
npm --version
python3.13 --version
tesseract --version
```

## 2. Clone the review branch and install dependencies

All commands below start at the repository root unless a subshell changes directory.

```bash
git clone https://github.com/Alex-Kostenko/apartment-areas.git
cd apartment-areas
git branch --show-current
git rev-parse --short HEAD

npm ci

python3.13 -m venv .venv
.venv/bin/python --version
.venv/bin/python -m pip install --only-binary=:all: \
  -c docs/python-clean-versions.txt -r LSD/requirements.txt
.venv/bin/python -m pip check
```

`npm ci` uses the committed [package-lock.json](../package-lock.json), including exact transitive versions and the optional native packages applicable to the platform. It replaces the installed `node_modules` tree. Use the committed lockfile for review builds. [npm ci reference](https://docs.npmjs.com/cli/commands/npm-ci/)

The Python install uses the **clean-room dependency snapshot** as constraints. The project requirements remain in [LSD/requirements.txt](../LSD/requirements.txt). On another Python version or platform, if a pinned wheel is unavailable, first try the recorded Python and a supported native architecture. If you intentionally need a different environment, create a new venv and install with only `-r LSD/requirements.txt`. Record `pip freeze` and validate both analyzers again, since that installation resolves different versions. The exact package list from the older local interpreter is archived separately below.

### Exact application-library versions

| npm package                        | Installed version |
| ---------------------------------- | ----------------: |
| `next`                             |            16.5.0 |
| `react`, `react-dom`               |       19.3.1 each |
| `mupdf`                            |            1.28.6 |
| `sharp`                            |            0.35.6 |
| `tesseract.js`                     |             7.0.0 |
| `@tesseract.js-data/deu`           |             1.0.0 |
| `tsx`                              |           4.23.15 |
| `typescript`                       |             7.0.2 |
| `@types/node`                      |           26.6.11 |
| `@types/react`, `@types/react-dom` |    19.3.3, 19.3.0 |

| Python package           | Original local (3.9.6) | Clean-room (3.13.2) |
| ------------------------ | ---------------------: | ------------------: |
| `opencv-python-headless` |              4.14.0.94 |           4.14.0.94 |
| `PyMuPDF`                |                 1.26.5 |              1.28.2 |
| `numpy`                  |                  2.0.2 |               2.5.5 |
| `fastapi`                |                0.128.8 |             0.165.2 |
| `uvicorn`                |                 0.39.0 |              0.56.0 |
| `python-multipart`       |                 0.0.20 |              0.0.34 |
| `httpx`                  |                 0.28.1 |              0.29.0 |
| `pytest`                 |                  8.4.2 |               9.2.0 |

Complete Python snapshots: [original local environment](python-local-versions.txt) and [verified fresh environment](python-clean-versions.txt). To compare a reviewer's installation, run `npm ls --depth=0` and `.venv/bin/python -m pip freeze`. The root `.venv` path is required by `npm run lsd` and `npm run lsd:setup`.

## 3. Prepare OCR

```bash
npm run lsd:setup
tesseract --tessdata-dir "$PWD/LSD/tessdata" --list-langs
```

Expect `deu`, `eng` and `osd`. They are generated files. Setup first looks for the bundled German model in the installed npm package, then individual models in system Tesseract, then downloads missing files from `tessdata_fast`. The registry is needed for a cold npm installation. GitHub access for OCR setup is only needed when a model cannot be sourced locally. OCR results can vary with the actual model bytes and Tesseract version.

The TypeScript analyzer uses **its own German model** from `@tesseract.js-data/deu`, or `TESSDATA_DIR` if supplied. The Python analyzer uses `LSD/tessdata`, or `LSD_TESSDATA_DIR`. Set an absolute path to avoid current-directory surprises. `TESSERACT_CMD` sets the binary for the Python analyzer. The setup script's system-model discovery instead looks for `tesseract` on `PATH`.

## 4. Start the services and verify the review workflow

**Terminal 1, from the repository root:**

```bash
npm run lsd
```

**Terminal 2, from the repository root:**

```bash
npm run dev -- --hostname 127.0.0.1 --port 3000
```

1. Check `curl -fsS http://127.0.0.1:8765/health`. Expected response is `{"ok":true}`. This checks service startup only.
2. Open **http://127.0.0.1:3000/en**. The explicit `/en` route avoids the language redirect.
3. Upload `samples/example2_input.pdf`, choose **Python (LSD)** explicitly, leave OCR enabled and keep the full page at the sample's default 1:100 scale. Allow time for OCR.
4. Expect **15 apartments**, a colored plan and area output. Repeat groups A6/A8/A10 and A7/A9/A11 should share a displayed total within each group. To review the other full sheet use `samples/example1_input.pdf`. The profiled full-sheet path detects its three residential panels and the verified run produces **12 apartments**. Leave the original PDF intact and avoid cropping for that check.
5. For a site-only run, start just Next.js and select **TypeScript**. The Python process is needed only for the Python analyzer. An unavailable Python service is reported as an error when that engine is selected.

For a production-mode check, leave the Python process running and run:

```bash
npm run build
npm start -- --hostname 127.0.0.1 --port 3000
```

For an end-to-end check of the Python HTTP service that does not involve the browser:

```bash
curl --fail-with-body --max-time 280 \
  -F file=@samples/example2_input.pdf -F locale=en \
  http://127.0.0.1:8765/analyze -o /tmp/apartment-lsd-smoke.json
.venv/bin/python - <<'PY'
import json
from pathlib import Path

result = json.loads(Path("/tmp/apartment-lsd-smoke.json").read_text())
assert result["ok"] and len(result["apartments"]) == 15
assert result["colored_png"].startswith("iVBORw0KGgo")
print("Apartments:", len(result["apartments"]))
PY
```

For CLI analysis and automated checks:

```bash
npm test
(
  cd LSD
  ../.venv/bin/python -m lsd_plan.cli ../samples/example2_input.pdf --out /tmp/apartment-lsd-out --lang en
  ../.venv/bin/python -m pytest -q
)
```

The full LSD suite runs sample PDFs and may take several minutes. `scripts/eval_example1.py` prints an area report. `scripts/eval_example2.py` rewrites tracked `LSD/reports/example2.json`. Run the second benchmark in a disposable checkout when you need to preserve the repository report exactly.

## 5. Troubleshooting and edge cases

| Symptom                                                                       | Check and recovery                                                                                                                                                                                                                                                                                                                                                                                               |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Wrong branch, missing `LSD/`, scripts differ, or UI is outdated               | Check `git branch --show-current` and `git rev-parse --short HEAD`. Use the reviewer's supplied revision on `lsd`. Run `npm ci` again if the branch or lockfile changed.                                                                                                                                                                                                                                         |
| Clone denied or registry download fails                                       | Verify repository access and the GitHub account first. Check DNS, HTTPS, proxy and corporate CA trust for GitHub, the npm registry and the Python package index. Use your organization's configured proxy or trusted CA.                                                                                                                                                                                         |
| `node` or `tesseract` missing in another terminal                             | Inspect `command -v` and the versions in **both** shells. Initialize the version manager or Homebrew in that shell. Use one architecture for Node, npm, Python and native dependencies.                                                                                                                                                                                                                          |
| `npm ci` reports a lockfile mismatch or incompatible engine                   | Check you have both committed manifests from the same revision and the chosen Node version. Preserve the lockfile when reproducing. On npm 11.17.0, pending install-script warnings appeared on the verified run. Tests and build still succeeded. Investigate a concrete missing-binary error before approving dependency scripts.                                                                              |
| Sharp, SWC, esbuild or WASM module fails to load                              | Install from the same OS/CPU that runs the site, with optional packages enabled. On WSL use Linux Node and a Linux install. Re-run `npm ci --include=optional` from the correct shell. Check `node -p 'process.platform + " " + process.arch'` and reinstall if the architecture changed.                                                                                                                        |
| `../.venv/bin/python` missing, wrong pip, or `No matching distribution found` | Create the root venv with the selected interpreter, then invoke its `python -m pip`. If the venv was moved or created under another OS, recreate it. Use a supported binary wheel combination and an up-to-date pip when diagnosing wheel availability.                                                                                                                                                          |
| Tesseract works, but German captions or units are missing                     | Verify all three model files using the explicit `--tessdata-dir` command. Re-run `npm run lsd:setup -- --force` for corrupt or incomplete model files. If the download is blocked, install system language packs or supply models in an explicit trusted directory. Recheck whether OCR was enabled and whether the PDF has readable resolution.                                                                 |
| `EADDRINUSE`, connection refused, or site says Python unavailable             | Ensure both processes are running. Inspect service logs and call `/health` from the Next.js host. If port 8765 is occupied, use the explicit alternative-port commands below. Restart Next.js after changing the environment. In containers or WSL, check what `127.0.0.1` means from the Next.js server's network namespace.                                                                                    |
| `/health` passes but `/analyze` fails                                         | Run the multipart smoke test and inspect the FastAPI terminal. HTTP 400 can be a corrupt file, invalid region, unsupported page or raster-size limit. HTTP 415 indicates an unsupported extension or a signature mismatch. HTTP 500 warrants checking the service traceback and imports. A missing OCR binary can also return analysis with a warning and fewer detected labels.                                 |
| Large upload, long delay or busy service                                      | Python caps uploads at 50 MiB and ingested rasters at 60 million pixels. Next.js server actions also have a request-body cap. Use the original sample to distinguish setup issues from input size. Lower PDF DPI or split the source file if needed, and run requests sequentially. The Python service has two analysis slots and returns 503 when busy. Next.js allows up to 280 seconds on its Python request. |
| Plausible overlay but wrong m² or missing repeat groups                       | Check the scale denominator and image calibration, keep the intended region and turn on OCR. Compare warnings and try the original full PDF before editing or recompressing it. A different crop or DPI can affect ownership and repeat matching. The site reads the first page for the TypeScript engine, while the Python HTTP API can select a zero-based `page`.                                             |
| Changes to Python code appear ignored                                         | `npm run lsd` does not enable auto-reload. Restart it. For production Next.js, rebuild after source changes.                                                                                                                                                                                                                                                                                                     |

Alternative local ports, with one command in each terminal:

```bash
(cd LSD && ../.venv/bin/python -m uvicorn lsd_plan.service:app --host 127.0.0.1 --port 18765)
LSD_API_URL=http://127.0.0.1:18765 npm run dev -- --hostname 127.0.0.1 --port 3001
```

Configuration variables used during review:

| Variable           | Process               | Meaning                                                                        |
| ------------------ | --------------------- | ------------------------------------------------------------------------------ |
| `LSD_API_URL`      | Next.js server        | Python service address. Defaults to `http://127.0.0.1:8765`.                   |
| `LSD_TESSDATA_DIR` | Python service / CLI  | Python OCR language-data directory. Defaults to `LSD/tessdata` when it exists. |
| `TESSERACT_CMD`    | Python service / CLI  | Explicit Tesseract executable. Defaults to `tesseract` on `PATH`.              |
| `TESSDATA_DIR`     | TypeScript OCR worker | Optional location of compatible German model data for Tesseract.js.            |

## Verification record

Verified on the source tree at `06a73b4` exported into a temporary directory without its existing `node_modules`, `.venv` or OCR models. The clean run installed Node dependencies from the lockfile, installed Python wheels into Python 3.13.2, passed `pip check`, generated the three OCR models, passed 36 Node tests and produced a Next.js production build. In production mode `GET /en` and `GET /health` returned HTTP 200. FastAPI returned HTTP 200 for Example 2 with **15 apartments**, a PNG payload and a measured service time of **57.39 s**. A focused Python run covering options, input handling, service behavior and repeat-layout logic passed **51 tests**. The HTTP check used the FastAPI endpoint directly. Interactive browser upload, Linux, WSL and native Windows were not exercised.
