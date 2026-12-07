# Logo BG Remover

A Windows desktop app that makes the background of logos transparent, using a small matting model
trained for logos. Everything runs on your own machine, on the graphics card (DirectML) or the
processor. It saves PNG, lossless WebP or traced SVG, and comes with a command-line tool
(`logo-bg-cli`) for scripts and batch jobs.

- **Plan:** [docs/PLAN.md](docs/PLAN.md)
- **Results and benchmarks:** [docs/RESULTS.md](docs/RESULTS.md)
- **Tech stack options:** [docs/TECH_STACK.md](docs/TECH_STACK.md)
- **Model contract:** [models/MODEL_SPEC.md](models/MODEL_SPEC.md)

## Layout

| Folder | Contents |
|---|---|
| `app/` | Tauri 2 desktop app: React + TypeScript UI, Rust backend running ONNX Runtime |
| `app/src-tauri/src/bin/` | `logo-bg-cli`, the command-line tool |
| `models/` | Exported ONNX models (git-ignored), `manifest.json`, model spec, golden test images |
| `ml/` | Python training pipeline: data download, synthetic data, training, evaluation, ONNX export |
| `docs/` | Plan, results, tech stack notes |

> **The model files are not in git.** A fresh clone has `models/manifest.json` (what was exported, with
> sha256 per file) but not the `.onnx` files. To run or build the app you need them in `models/`:
> either copy them from an existing build/release, or train and export them yourself
> ([Training the model](#training-the-model-optional)). Without them the app starts but cannot process
> images.

## System requirements

### Running the app

| | Minimum | Notes |
|---|---|---|
| OS | **Windows 10 or 11, 64-bit** | The only supported platform: GPU inference uses DirectML and the bundle config ships `DirectML.dll` |
| WebView | Microsoft Edge WebView2 Runtime | Built into Windows 11; the installer fetches it on Windows 10 if missing |
| GPU | Optional: any DirectX 12 GPU (NVIDIA, AMD, Intel) | Without one the app falls back to the CPU automatically |
| CPU | Any x64 CPU | The CPU path (int8 model) is only ~1.6× slower than the GPU on the test machine |
| RAM | ~4 GB free | Idle ~100 MB; inference runs at ≤ 1024 px on the long side |
| VRAM | ~0.5 GB | ~0.9 GB with "Faster on the graphics card" enabled |
| Disk | ~150 MB | Installer is ~60 MB (app, CLI, both models, DirectML.dll) |

Reference speed (RTX 5070 Laptop, 1024² logo): ~95 ms per logo on the GPU by default, ~15 ms with
"Faster on the graphics card", ~200 ms on the CPU. Full numbers in [docs/RESULTS.md](docs/RESULTS.md).

### Building the app

| Tool | Version | Notes |
|---|---|---|
| Windows | 10/11 x64 | |
| [Rust](https://rustup.rs/) | **1.85+** (stable, `x86_64-pc-windows-msvc`) | The crate uses edition 2024. Tested with 1.99 |
| [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) | 2022 or newer | Workload "Desktop development with C++" (MSVC + Windows SDK) |
| [Node.js](https://nodejs.org/) | **20.19+ or 22.12+** (Vite 8) | Tested with Node 24 / npm 11 |
| WebView2 Runtime | | Already on Windows 11 |
| Internet on first build | | Cargo downloads ONNX Runtime + DirectML binaries (`ort` 2.0.0-rc.15); `tauri build` downloads NSIS and WiX |
| Disk | ~20 GB free | `app/src-tauri/target` grows to 10–16 GB with debug + release builds |
| RAM | 16 GB recommended | Release builds use LTO with one codegen unit, which is memory-hungry (see tips below) |

### Training the model (optional)

| | Requirement | Notes |
|---|---|---|
| GPU | **NVIDIA GPU with CUDA, 8 GB VRAM** | Trained on an RTX 5070 Laptop (8 GB); the default config peaks well under that |
| Driver | Recent NVIDIA driver (R580+) | PyTorch is installed from the CUDA 13.0 wheels (needed for RTX 50-series) |
| [uv](https://docs.astral.sh/uv/) | Recent | Installs Python 3.13 and all packages from `ml/uv.lock` |
| RAM | 16 GB+ | Int8 calibration during export needs ~2 GB per batch of 2 images |
| Disk | ~15 GB | Python env with CUDA PyTorch (several GB), downloaded logos/photos/fonts, runs |
| Time | ~2.6 h | 40k steps for the default 15 M-parameter model on the RTX 5070 Laptop |

## Quick start: run the app from source

```powershell
git clone <this repo> bg-remover
cd bg-remover
# put logo_matting_fp16.onnx and logo_matting_int8.onnx (and optionally logo_matting.onnx) in models\
cd app
npm install
npm run tauri dev
```

The first `npm run tauri dev` compiles the Rust backend and downloads ONNX Runtime, so it takes a
few minutes. Later starts are fast, and the UI hot-reloads when you edit `app/src`.

### Where the app looks for the model

| Build | Location |
|---|---|
| Dev (debug) | `models/` at the repo root |
| Release / installed | `models/` next to the installed exe (the installer puts them there) |
| Any | `LOGO_MODEL_PATH=<file.onnx>` overrides both and uses that one file on GPU and CPU |

The GPU uses `logo_matting_fp16.onnx`, the CPU uses `logo_matting_int8.onnx`; if one is missing the
other is used for both.

```powershell
$env:LOGO_MODEL_PATH = "C:\path\to\logo_matting.onnx"; npm run tauri dev
```

## Building the installer

```powershell
cd app
npm install
npm run bundle
```

`npm run bundle` first builds the release CLI (`logo-bg-cli.exe`), which also puts `DirectML.dll` in
`app/src-tauri/target/release/`, then runs `tauri build`. Use it rather than plain `npm run tauri build`:
the bundle config expects `DirectML.dll` and the two model files to exist already.

Output:

| File | Path |
|---|---|
| NSIS installer (per-user, no admin) | `app/src-tauri/target/release/bundle/nsis/Logo BG Remover_<version>_x64-setup.exe` |
| MSI installer | `app/src-tauri/target/release/bundle/msi/Logo BG Remover_<version>_x64_en-US.msi` |
| App / CLI without installing | `app/src-tauri/target/release/logo-bg-remover.exe`, `logo-bg-cli.exe` |

The installer contains the app, `logo-bg-cli.exe`, `models/logo_matting_fp16.onnx`,
`models/logo_matting_int8.onnx` and `DirectML.dll`.

**Low on RAM?** Limit parallel compile jobs before building:

```powershell
$env:CARGO_BUILD_JOBS = 4; npm run bundle
```

## Command-line tool

Installed with the app as `logo-bg-cli.exe`. From source:

```powershell
cd app/src-tauri
cargo run --bin logo-bg-cli -- --help
cargo run --bin logo-bg-cli -- C:\logos --out C:\logos\cut --format webp
```

A debug build (as above) reads the repo's `models/`. A release build (`--release`) looks for
`models\` next to the exe, which `target\release\` doesn't have, so point it at a file:

```powershell
$env:LOGO_MODEL_PATH = "$PWD\..\..\models\logo_matting_int8.onnx"; cargo run --release --bin logo-bg-cli -- C:\logos --cpu
```

Useful flags: `--format png|webp|svg`, `--trim`, `--padding <px>`, `--cpu`, `--gpu <name>`,
`--list-gpus`, `--fast`. Without `--out`, each result is saved next to its image as
`<name>-transparent.<format>`.

## Tests

Rust (app backend and CLI). Tests that need the model are skipped when `models/logo_matting.onnx`
is missing:

```powershell
cd app/src-tauri
cargo test
```

Pass any `.onnx` file to also test model loading on the GPU:

```powershell
$env:LOGO_TEST_MODEL = "C:\path\to\model.onnx"; cargo test -- --nocapture
```

Benchmarks and probes live in `app/src-tauri/examples/` (`bench`, `engine_speed`, `shape_probe`,
`dml_probe`, `trace`), for example `cargo run --release --example engine_speed -- --fast`.

Python (training pipeline):

```powershell
cd ml
uv run pytest
```

## Training the model (optional)

Only needed if you don't have the `.onnx` files or want to retrain. Commands run from `ml/`.

1. **Set up the environment** (Python 3.13 + CUDA PyTorch) and check the GPU is visible:

   ```powershell
   cd ml
   uv sync
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

2. **Download the training material and build the eval sets** (resumable; details and licences in
   `ml/data/README.md`):

   ```powershell
   uv run python scripts/fetch_wikimedia_logos.py --count 1000
   uv run python scripts/fetch_wikimedia_photos.py --count 400
   uv run python scripts/fetch_google_fonts.py
   uv run python scripts/make_smoke_evalset.py
   uv run python scripts/make_composite_evalset.py
   ```

3. **Train.** Check the pipeline with a 60-step smoke run first, then the real run (~2.6 h on an
   8 GB laptop GPU; `--resume` continues an interrupted run):

   ```powershell
   uv run python scripts/train.py --config configs/regnety016_unet.yaml --smoke
   uv run python scripts/train.py --config configs/regnety016_unet.yaml
   ```

4. **Export to ONNX** (writes fp32, fp16 and int8 files, `manifest.json` and goldens to `../models`):

   ```powershell
   uv run python scripts/export_onnx.py --run runs/train/regnety016_unet --version 0.1.0
   ```

5. **Evaluate** (optional):

   ```powershell
   uv run python scripts/evaluate.py --method ../models/logo_matting_int8.onnx --set data/eval/real_composite_v2
   ```

   `export_onnx.py` defaults to the `real_composite_v2` eval set; pass `--eval-set` if you built a
   different one.

## Troubleshooting

- **"The GPU could not be used … running on the CPU"**: DirectML failed to start on the selected
  adapter. Update the graphics driver, or pick another adapter in Settings → Processor. The CPU path
  gives the same results, just slower.
- **App starts but cannot process images**: the model files are missing from `models/` (dev) or next
  to the exe (release), or `LOGO_MODEL_PATH` points to a file that doesn't exist.
- **`tauri build` fails on a missing `DirectML.dll` or `.onnx` resource**: run `npm run bundle`
  instead, and make sure `models/logo_matting_fp16.onnx` and `models/logo_matting_int8.onnx` exist.
- **Linker errors (`link.exe` not found)**: install the Visual Studio Build Tools C++ workload and
  use the MSVC Rust toolchain (`rustup default stable-x86_64-pc-windows-msvc`).
- **Build runs out of memory / heavy swapping**: set `CARGO_BUILD_JOBS` to a lower number.
