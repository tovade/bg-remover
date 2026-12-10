# Project plan: logo background remover

**Goal:** a desktop app that removes backgrounds from logos using a model trained locally, and outputs
clean transparent PNGs (and later SVGs) with crisp edges, no colour fringing, and holes inside letters
(the inside of "o", "a", "e") removed correctly.

**Hardware for training:** RTX 5070 Laptop GPU (8 GB VRAM, Blackwell, needs CUDA 12.8+ / PyTorch cu130 wheels).

## Decisions

| Decision | Choice | Why |
|---|---|---|
| App stack | **Tauri 2 + React + TypeScript**, Rust backend | Small installer, low RAM, native inference (see [TECH_STACK.md](TECH_STACK.md)) |
| Inference | **ONNX Runtime via `ort` 2.0.0-rc.15**: DirectML (GPU) → CPU fallback | Any DX12 GPU (NVIDIA/AMD/Intel), no CUDA install needed by users |
| Model budget | **≤ 15 M parameters** (encoder + decoder + refiner together) | Quality headroom, while staying light enough to run alongside other apps |
| Background-coloured logo parts | **Opaque**: white text on a red badge, on white, stays white text | It's part of the logo's design. Only the background *around* the logo and genuine holes (inside of letters, rings) become transparent |

## Why logos need their own model

Generic background removers (rembg, BiRefNet etc.) are trained on photos of people and objects. Logos break their assumptions:

- **Thin strokes and small text** get eaten or blurred.
- **Enclosed holes** (counters in letters, rings) must become transparent, but salient-object models fill them in.
- **Flat colours + JPEG artefacts**: the ringing around edges must not become semi-transparent noise.
- **Colour fringing**: edge pixels are a blend of logo and background colour. Correct output needs the
  *foreground colour* recovered, not only alpha.
- **Low contrast** cases: white logo on light grey, logo that contains the background colour.

The good news: logos are easy to **synthesise**, so ground truth comes free and in unlimited amounts.

---

## Phase 0: Setup (in progress)

- [x] Git repo, folder structure, `.gitignore`
- [x] `ml/pyproject.toml` (PyTorch cu130, Python 3.13 pinned for the venv)
- [x] Choose the app stack: Tauri 2 + React + TS
- [x] Scaffold `app/`. The Rust engine loads an ONNX model with DirectML and falls back to CPU (tested with a dummy model)
- [x] Install `uv`, run `uv sync` in `ml/`: PyTorch 2.14.1 + CUDA 13.0 on the RTX 5070 (sm_120, bf16 supported)

**Done when:** a training env runs on the GPU. ✅ Phase 0 complete (2026-12-06).

## Phase 1: Evaluation set + classical baseline (in progress)

Build the measuring stick before the model.

- [x] **Metrics** (`metrics.py`): MAE, MSE, gradient error, IoU at α ≥ 0.5, boundary F-score (2 px),
  **hole accuracy** (enclosed regions: inside of letters, rings) and **edge composite error**
  (colour fringing). The standard "connectivity" metric is left out: it assumes one connected
  object, and logos are many separate parts.
- [x] **Classical baseline** (`baseline.py`): border-fitted background model (flat or quadratic
  gradient) → CIELAB distance → colour un-mixing against the nearest logo colour, or black/white
  for shadows/glows.
- [x] **Evaluation harness**: `scripts/evaluate.py --method <name> --set <dir>` prints per-category
  scores and writes report.md/json, plus an `overview.png` contact sheet with `--save-preds`.
- [x] **Synthetic smoke set** (`synth.py`, `scripts/make_smoke_evalset.py`): 150 procedural logos with
  exact ground truth across 5 categories (flat, gradient, textured, low_contrast, bg_inside).
- [x] Baseline scores recorded in [RESULTS.md](RESULTS.md): smoke MAE 21.2, IoU 0.897. Near-perfect on
  flat/gradient, fails on textured (MAE 62) and `bg_inside`.
- [ ] **Real eval set**: 150–300 real-world logo images with hand-checked mattes. Needs collecting by
  hand. `scripts/prelabel.py` makes baseline drafts to correct (workflow in `ml/data/README.md`).
- [x] Decide the `bg_inside` target: logo parts in the background colour stay **opaque** (decided
  2026-12-06). The smoke set already labels them that way. Label real `bg_inside` logos the same way.

**Done when:** one command evaluates a method and prints per-category scores (✅), and the baseline
score is recorded on the real set (pending the real set).

## Phase 2: Synthetic data pipeline

On-the-fly compositing: `image = α·FG + (1−α)·BG`, with augmentations. Ground truth = α (and FG colour).

**Foreground sources** (check every licence; keep a `ml/data/SOURCES.md`):
- Permissively licensed icon and logo SVG sets, rasterised at random sizes (e.g. `resvg`)
- Wordmarks rendered from OFL-licensed fonts (Google Fonts): random text, weights, outlines
- **Procedural logo generator:** shapes + text + strokes + gradients + drop shadows/glows (soft alpha)

**Backgrounds:** solid colours (heavily weighted, because that's what real logos sit on), gradients, noise, paper/fabric
textures, photos, and the hard cases: bg colour close to fg colour, bg colour used *inside* the logo.

**Degradations (applied after compositing):** JPEG at quality 30–95, chroma subsampling, down/up-scaling,
blur, sensor noise, slight perspective, scan artefacts, screenshot UI around the logo.

**Done when:** a `Dataset` produces unlimited varied samples, and a preview script shows a grid of them. ✅

**Status (2026-12-06): done.**
- [x] `LogoMattingDataset` (`dataset.py`): unlimited on-the-fly samples at 512². 60% real logos, 40% procedural.
  Category weights: flat 30%, textured 25%, bg_inside 18%, gradient 15%, low_contrast 12%.
- [x] Real foregrounds: **1,000** public-domain transparent logos from Wikimedia Commons
  (`scripts/fetch_wikimedia_logos.py`). Stable split by file name: 860 train / 140 held out.
- [x] **Photo backgrounds**: 400 CC0/public-domain photos from Wikimedia Commons
  (`scripts/fetch_wikimedia_photos.py`), used for half of the "textured" backgrounds. Split like the
  logos: 343 train / 57 held out.
- [x] **Fonts**: 391 Google Fonts files (271 families, regular + bold) for procedural wordmarks
  (`scripts/fetch_google_fonts.py`).
- [x] Augmentation: scale, position, small rotation, partial out-of-frame, recolouring (one-colour
  versions, palette shifts), JPEG 35–95 with 4:2:0 chroma subsampling, resampling, noise, blur.
- [x] `bg_inside` for real logos: background = a colour that appears in part of the logo; it stays
  opaque in the ground truth (per the decision above).
- [x] Throughput: 77 samples/s with 8 DataLoader workers (≥ the GPU's ~40–60 samples/s).
- [x] `scripts/preview_data.py`: grid + speed measurement.
- [x] **Held-out real-logo eval set** (`scripts/make_composite_evalset.py` → `data/eval/real_composite`):
  700 items from the 140 held-out logos on held-out photos/backgrounds, exact ground truth.
  Baseline: MAE 57.5, IoU 0.768 (see RESULTS.md). **This is the set that decides model comparisons.**
- [ ] Later, if a bigger model needs it: more logos (the fetcher resumes, `--count 3000`) and photos.

## Phase 3: Model + training

- **Parameter budget: ≤ 15 M total.** At that size: ~60 MB FP32 / ~30 MB FP16 / ~15 MB INT8 on disk;
  measured in Phase 4 (14.5 M model, 1024²): 119 ms on the RTX 5070 Laptop (DirectML, fp16), 194 ms on its CPU (int8).
- **Architecture v1:** U-Net with a pretrained `timm` encoder. Candidates within budget:
  - MobileNetV3-Large U-Net (6.7 M): fast baseline, leaves ~8 M for a refiner
  - EfficientNet-B2 / B3 U-Net (9.5 M / 12.6 M): stronger features for textured/photo backgrounds
  - ConvNeXt-Atto U-Net (5.8 M): compare if the above struggle on thin strokes
    (ConvNeXt-Nano is 18.6 M: over budget)

  Measured on the RTX 5070 Laptop (smp U-Net, 4 output channels, random init, bf16 AMP, channels_last):

  | Model | Params | Train step, batch 8 × 512² | Peak VRAM | Inference 1024² |
  |---|---|---|---|---|
  | MobileNetV3-L U-Net | 6.7 M | 130 ms | 2.0 GB | 20 ms |
  | ConvNeXt-Atto U-Net | 5.8 M | 131 ms | 1.8 GB | 25 ms |
  | EfficientNet-B2 U-Net | 9.5 M | 197 ms | 3.7 GB | 27 ms |
  | EfficientNet-B3 U-Net | 12.6 M | 220 ms | 4.5 GB | 30 ms |

  All candidates fit batch 8 at 512² with room to spare. At ~200 ms/step, 50k steps is about 3 hours
  (plus data loading, which may be the real bottleneck).
  Outputs: **α (1 ch)** + **foreground colour (3 ch)**, for decontaminated edges.
  Add a parameter-count assertion in the model factory so no config silently goes over budget.
- **Refinement (v2, if edges need it):** two-stage. Coarse prediction at 512² → a light refiner at full res
  on edge patches. Or guided-filter upsampling of α.
- **Losses:** L1 on α + Laplacian-pyramid loss + gradient loss (sharp edges) + BCE/IoU on the coarse mask +
  composition loss + FG-colour L1 weighted by α.
- **Training setup on 8 GB:** 512² random crops, bf16 AMP, `channels_last`, batch 8–16, AdamW + cosine
  schedule, EMA weights. Expect a few hours to overnight per run. Track with TensorBoard.
- Configs in `ml/configs/*.yaml`. Each run saves its config, git hash and eval report.

**Done when:** the model clearly beats the Phase 1 baseline on every eval category, especially gradients/photos/holes.

**Status: first comparison running.**
- [x] `MattingNet` (`model.py`): smp U-Net + a small full-resolution head that sees the raw image (the U-Net's
  highest skip is at ½ res). Normalisation and padding to ×32 happen inside: input RGB [0, 1], output
  (α, FG RGB). The budget is checked when the model is built.
- [x] Losses (`losses.py`): α L1 + Laplacian pyramid + gradient + composite on black and white + FG L1.
  (No separate BCE/IoU mask loss for now: the Laplacian pyramid's coarse levels cover the shape.)
- [x] `scripts/train.py`: bf16, channels_last, AdamW + warmup/cosine, EMA 0.999, resume, TensorBoard.
  Validates on generated images from training logos vs held-out logos: a growing gap means memorising.
- [x] `scripts/evaluate.py --method runs/train/<run>` evaluates a trained model.
- [x] **15 M vs 25 M** on identical data and schedule (40k steps, batch 8 × 512², ~2.6 h and ~3.5 h). Same family
  and decoder, so size is the only difference:

  | Config | Encoder (ImageNet weights) | Params |
  |---|---|---|
  | `regnety016_unet` | RegNetY-016 (`tv2_in1k`, BSD-3) | 14.5 M |
  | `regnety032_unet` | RegNetY-032 (`ra_in1k`, Apache-2.0) | 24.2 M |

  The 25 M model is over the shipping budget on purpose: it measures what extra capacity buys.
  **Result (2026-12-07, `docs/RESULTS.md`): nothing.** On the v2 test set the 15 M scores MAE 5.5 and the
  25 M scores 6.0. On 860 logos, more capacity only fits the training logos more closely.
- [ ] **Next: 35 M model on ~2,000 photos (overnight run, planned for 2026-12-07).**
  1. *Started 2026-12-07 00:40:* ~3,000 logos and ~2,000 photos, downloaded into separate folders
     (`wikimedia_pd_textlogo_3k`, `wikimedia_cc0_photos_2k`, each starting as a copy of the current set) so
     the running 15 M vs 25 M comparison keeps its data. The stable split keeps held-out logos and photos held
     out. `configs/regnety064_unet.yaml` already points at the new folders.
     `uv run python scripts/fetch_wikimedia_logos.py --out data/sources/wikimedia_pd_textlogo_3k --count 3000 --per-prefix 6`
     `uv run python scripts/fetch_wikimedia_photos.py --out data/sources/wikimedia_cc0_photos_2k --count 2000 --per-prefix 4`
     Also new since the 15/25 M runs: bg_inside only where the background-coloured parts are enclosed
     (see RESULTS.md, v2 test set).
  2. Check: `uv run python scripts/preview_data.py --workers 8` (photo count, ≥ 40 samples/s).
  3. *Overnight:* `uv run python scripts/train.py --config configs/regnety064_unet.yaml`
     RegNetY-064 U-Net, **35.2 M** params (`ra3_in1k`, Apache-2.0), same decoder and 40k-step schedule. Step time
     not measured yet: expect ~4–6 h. If the 25 M run's curves are still falling at the end, raise to 60k steps.
     **Alternative: 45 M** (RegNetY-080 U-Net, 45.7 M) if the 25 M clearly beats the 15 M (say ≥ 15% lower MAE).
     **Not met:** the 25 M was 9% *worse* (see above), so the rule says no 45 M. Measured step times: 217 ms
     (15 M) and 311 ms (25 M); a 45 M would be roughly 450–500 ms (~5–5.5 h), if it fits in 8 GB at batch 8.
  4. **Now the most important run:** `configs/regnety016_unet_3k.yaml`, the 15 M on the new data (~2.6 h).
     It answers whether more logos/photos help where more parameters didn't, and it is a shippable size.
     It was not run on the night of 2026-12-06: the photo download was not done by 04:15.
     **Result (2026-12-07, `docs/RESULTS.md`):** better on most images (bg_inside 17.0 → 14.9, median MAE
     1.59 → 1.38), but a few simple logos come out empty and white shapes inside badges get cut out. Overall
     mean 5.7 vs 5.5. Not exported: the app still ships model v0.1.0.
     **Empty results fixed at inference** (pad sides under 512 px to 512): the same model then scores
     4.88 vs 5.50, better in every category. Overnight: `configs/regnety016_unet_3k_hard_60k.yaml`
     (15% small padded items, 20% hard cases from `scripts/mine_hard.py`, 60k steps), then export the
     better of it and `regnety016_unet_3k` as the next model version.
     **Overnight result (2026-12-08):** `regnety016_unet_3k_hard_60k` scores 4.78 (median 1.30, 12 images
     over 50), against 4.88 for `regnety016_unet_3k` and 5.42 for v0.1.0. It is the best of the three and the
     next model version. **Exported as v0.2.0 on 2026-12-09; the app ships it.** Fast mode no longer costs quality with it.
     Suggested order for the night of 2026-12-07: 15 M on the new data first, then the 35 M on the same data
     (or skip the 35 M if the 15 M result already shows the data was the bottleneck).
  5. Evaluate on `data/eval/real_composite_v2` (all runs, the 15 M and 25 M included, are scored on it), and add the
     row to `docs/RESULTS.md`.
  Risk: a 35–45 M model may start memorising logos. The train-vs-held-out gap in the validation log shows it
  (the 15 M already ends at +0.7 MAE on 860 logos); the ~3,000 logos are there for that.

## Phase 4: Export + optimisation

Started 2026-12-07 with the 15 M model (v0.1.0). v0.2.0 (2026-12-09) is `regnety016_unet_3k_hard_60k`. A later model is a re-export with a new `--version`;
the app needs no changes while the contract (`logo-matting/1`) holds.

- [x] ONNX export (`scripts/export_onnx.py`): dynamic H/W, opset 18, one self-contained file, version and
  contract in the metadata. **Parity:** max diff to PyTorch 5·10⁻⁶ (limit 1e-3).
- [x] FP16 variant for GPU, INT8 (static, QDQ, Percentile calibration on generated *training* images) for
  CPU. Both score within 0.1 MAE of fp32 on v2 (`docs/RESULTS.md`).
- [x] Default inference size 1024 (512 costs 2 MAE points).
- [x] **Benchmark** DirectML / CPU at 512, 1024 and 2048 (`cargo run --release --example bench` in
  `app/src-tauri`). **Decision (2026-12-07): ship fp16 + int8 (46 MB):** fp16 on DirectML (119 ms at
  1024²), int8 on the CPU fallback (194 ms). The app loads the right one and asks DirectML for the
  high-performance GPU. CUDA is not a shipping path, so it was only measured through PyTorch, for reference.
  **Changed 2026-12-09 (model v0.2.0): ship fp16 + fp32.** v0.2.0's int8 failed the benchmark's golden
  check and costs 0.9 MAE on bg_inside, so the CPU runs fp32 (333 vs 205 ms per 1024 px logo, installer
  59 → 98 MB). Revisit if Automatic starts preferring the CPU on integrated-only PCs.
- [ ] Large images: bilinear upscaling of the 1024 result for now (in the spec). Guided upsampling only if
  real large logos show soft edges.
- [x] `models/MODEL_SPEC.md`: the contract, pre/post-processing, golden tests (`models/golden/`, checked by
  the bench in both runtimes). The app reads the model version and refuses another contract.

**Done when:** a `logo_matting_v1.onnx` (+ fp16/int8) with a spec, golden tests and benchmark numbers.

## Phase 5: Desktop app MVP

Built 2026-12-07 on model v0.1.0. The retrained model drops in with `export_onnx.py --version`; the app
needs no change while the contract holds.

- [x] Open files / drag-and-drop / paste from the clipboard. Batch-process a folder (top level only, into
  `<folder>\transparent` by default, failures listed, can be stopped).
- [x] Result / Compare (draggable split) / Original views; transparent, white, black or your own background.
- [x] Post-processing (`postprocess.rs`): remove faint pixels, solidify, feather, clean edge colours (the
  model's straight foreground), trim to the logo + margin. Previews render at ≤ 1600 px, saves at full size.
- [x] Export PNG or lossless WebP. Settings, view, background, format and processor are remembered.
- [x] Inference off the UI thread; GPU with automatic CPU fallback; progress events for batches.
- [x] Bundle the models and `DirectML.dll` via `bundle.resources` in `tauri.conf.json` (installed next to the
  exe: `models/logo_matting_fp16.onnx`, `models/logo_matting_int8.onnx`, `DirectML.dll`). `npm run tauri
  build` makes the NSIS (52 MB) and MSI (57 MB) installers; the release build was checked by hand.
- [x] Golden-image test (`app/src-tauri/tests/golden.rs`): the Rust pre/post-processing matches Python
  (max alpha diff 0.002 on all six cases).
- [x] **Settings page: choose the processor** (as designed below). Checked on this laptop: Automatic → RTX 5070,
  Intel graphics (fp16) and CPU only (int8) each load and run.
- [ ] Try it on 50 real logos (the "done when" below).

Design of the processor choice: a list of the PC's graphics adapters plus two fixed choices:
  - *Automatic* (default): the high-performance GPU through DirectML (fp16), CPU (fp32 since v0.2.0, int8 before) if that fails.
    This is what the app does today.
  - *One specific GPU*: for PCs where Windows picks the wrong one (laptops with integrated + discrete GPU,
    desktops with two cards, an eGPU).
  - *CPU only*: for a GPU that misbehaves or is busy (gaming, video), and for checking a GPU problem.

  How: enumerate adapters with DXGI (`IDXGIFactory1::EnumAdapters1`, `windows` crate). DirectML's
  `device_id` is that list's index, so the choice maps to `ep::DirectML::with_device_id(i)`. Skip software
  adapters (Microsoft Basic Render Driver). Show each adapter's name and dedicated VRAM. Store the
  adapter's name + LUID, not the index, because the order can change when drivers or hardware change.
  If the saved adapter is gone, fall back to Automatic and say so. Applying a choice reloads the engine
  (a new ONNX session, ~1 s) and shows which device and model file are in use (`EngineStatus` already
  reports provider, file and model version). Optional: a "Test speed" button that times one 1024² image
  on the chosen device.

**Done when:** you can drop in 50 real logos and get usable transparent PNGs without leaving the app.

## Phase 6: Polish + distribution

- [x] **SVG export** via vectorisation (`vtracer`, `app/src-tauri/src/vector.rs`): traced from the
  finished cut-out (sliders and touch-ups included), holes kept, optional colour limit (16/8/4/2). The
  preview shows the traced result when SVG is the chosen format.
- [x] Manual touch-up brush (Keep/Remove, size, Ctrl+Z, per image, `touchup.rs`). Strokes are stored in
  image pixels, so they apply at full size on export.
- [x] Windows installer (MSI/NSIS, per-user NSIS), app icon (registration mark, `icons/source/make_icon.py`),
  bundle descriptions. `npm run bundle` builds the CLI too and ships it next to the app.
- [ ] Auto-update: not yet (needs a signing key and a place to host releases).
- [x] Model versioning: done in Phase 5 (manifest metadata, shown in Settings).
- [x] CLI mode for scripting (`logo-bg-cli`, same post-processing settings as the app, `--help`).
- [x] Fixed-size fp16 sessions on DirectML, as the opt-in setting "Faster on the graphics card" (CLI
  `--fast`): ~6× faster per logo, but bg_inside MAE 17.0 → 18.8 on v2, so off by default. Re-check
  with the retrained model (`docs/RESULTS.md`, "Fixed-size sessions").
- [ ] **Hardware benchmark to run on other PCs:** `logo-bg-cli benchmark`. It ships with the installer,
  so the other PC needs no Rust or Python. **Built 2026-12-08** (`src/benchmark.rs`, `src/sysinfo.rs`,
  `gpu::details`); it has run on this laptop, including the first timing of its Intel GPU (`docs/RESULTS.md`,
  "Hardware benchmark"). Still to do: the runs on other PCs. How it differs from the plan below:
  - Each device runs in its own worker process (the CLI calling itself), so a driver crash or hang
    (15-minute limit) fails only that device, and the memory peaks are per device.
  - The first logo is 900×500, a size never timed: DirectML runs fp16 fast on the first size a session
    sees, which made 1024 px look 3× faster than in use.
  - Golden check: mean alpha difference and IoU of the logo masks, with limits per precision (fp16
    0.01 / 0.95, int8 0.04 / 0.75). The golden logos cover only 1–14% of each image, so a mean alone
    would pass an empty result.
  - Errors in the report have the profile folder and the user and PC names replaced, since they can
    quote file paths.
  - The report goes to `%LOCALAPPDATA%\com.logobgremover.app\benchmarks` (`--out` to choose), not
    "next to it": the install folder can be read-only (MSI), and the current folder depends on how the
    CLI was started (a double-click starts it in the install folder, an admin terminal in System32).
  - The installer now ships `models/golden/` (1.7 MB). `LOGO_MODELS_DIR` points a release build at the
    repo's `models/`.
  - **What it records about the PC:** Windows version; CPU name, cores and threads; RAM; and every
    graphics adapter (name, dedicated and shared memory, driver version, integrated or separate). It
    records no user name, PC name or files.
  - **What it times:** each graphics adapter with fp16 (normal and "Faster on the graphics card") and
    the CPU with int8. Each runs at 256, 512 and 1024 px (the app's real sizes, after the 512 minimum
    padding). It runs 2 warm-up rounds, then reports the median and slowest time per size. It also
    reports how long the model takes to load (the first image) and the peak memory per device.
  - **Golden check:** on each device, compare the output with the golden images (`models/golden/`).
    Older integrated-GPU drivers can give wrong results without an error, and the app only falls back
    to the CPU when loading fails. A device that fails is marked "wrong output", not reported as fast.
  - **Output:**
    - a short table on screen, ending with which device Automatic would pick and which was actually
      fastest;
    - `benchmark-<cpu>-<gpu>-<date>.json` next to it, to bring back.
  - **Options:** `--quick` (1024 px only, about a minute), `--device <n>|cpu`, `--rounds <n>`.
  - **Rules while it runs:** plug the laptop in and close other heavy programs. The report says
    whether it ran on battery (Windows power status), because laptops slow down a lot on battery.
  - **Collecting results:** `ml/scripts/hardware_table.py` turns the JSON files into the hardware table
    in `docs/RESULTS.md`.
  - **What it decides:**
    - Should Automatic prefer the CPU over an integrated-only GPU?
    - Does "Faster on the graphics card" help or hurt on integrated GPUs (up to ~2 GB of shared RAM
      with 6 sizes cached, measured on this laptop's Intel GPU)?
    - New from this laptop: up to 512 px the RTX's default (dynamic fp16) mode is slower than the CPU
      and the Intel GPU (93–99 vs 49 / 68 ms). Should Automatic weigh logo size, or turn on fixed-size
      sessions by default once the retrained model closes the bg_inside gap?
    - What minimum specs should the download page state?
  - Built from `examples/bench.rs` and `examples/engine_speed.rs`, which already do the timing and the
    golden check on this laptop.
  - **Done when:** it has run on at least 3 other PCs (ideally an Intel-only laptop, an AMD-only laptop
    and an older or low-end one), and Automatic's choice is checked against those results.

## Phase 7 (stretch): Improvement loop

- [x] "Report a bad result" saves the input, the model's alpha and the user's correction (touch-ups +
  sliders, where they painted, reason, model version) locally (`app/src-tauri/src/reports.rs`,
  `%APPDATA%\com.logobgremover.app\reports\`). Optional: keep touch-ups automatically on save.
- [x] `ml/scripts/import_reports.py`: 25% → `data/eval/reports` (real failures, test only), the rest
  → `data/reports/train`, mixed into training at 10% with painted pixels weighted 5×.
- [ ] Reports from other people: a "Export reports…" zip to send by hand first; an upload (e.g. a
  Cloudflare Worker + R2, free tier) only if there are enough users, opt-in per report.
- [ ] Periodic fine-tune → re-export → ship a new model file.

---

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Synthetic → real domain gap | Real eval set from day one. Realistic degradations. Small set of real labelled data for fine-tuning |
| Ambiguous cases (white logo with white inner fill on white) | Accept them as ambiguous. Touch-up brush in the app. Document the limits |
| Training-data licensing | Only permissive sources, recorded in `SOURCES.md`. Procedural generator as the main source |
| Pre-processing mismatch between Python and app | Written model spec + golden-image tests on both sides |
| 8 GB VRAM | Small encoders, 512² crops, bf16, gradient checkpointing if needed |
| Python 3.15 too new for some ML libs | The venv is pinned to 3.13 via `ml/.python-version` |
| DirectML is in maintenance mode at Microsoft | Execution-provider choice is isolated in `inference.rs`. ORT's WebGPU EP or Windows ML are drop-in alternatives |
| `ort` 2.0 is still a release candidate | Version pinned exactly (`=2.0.0-rc.15`). Upgrade deliberately |

## Repo layout

```
bg-remover/
├── docs/            PLAN.md, TECH_STACK.md
├── ml/              Python: data generation, training, evaluation, ONNX export
│   ├── src/logo_matting/
│   ├── configs/     training configs (yaml)
│   ├── scripts/     train.py, evaluate.py, export_onnx.py, preview_data.py
│   ├── data/        datasets (git-ignored)
│   └── tests/
├── models/          exported ONNX models + MODEL_SPEC.md (weights git-ignored)
└── app/             Tauri 2 desktop app
    ├── src/         React + TypeScript UI
    └── src-tauri/   Rust backend: ONNX Runtime engine (inference.rs), Tauri commands (lib.rs)
```
