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
- [ ] Install `uv`, run `uv sync` in `ml/`, check `torch.cuda.is_available()` on the 5070

**Done when:** a training env runs on the GPU.

## Phase 1: Evaluation set + classical baseline

Build the measuring stick before the model.

- **Real eval set:** 150–300 real-world logo images (screenshots, JPEGs, scans, photos of signage) with
  hand-checked alpha mattes. Split by difficulty: flat bg / gradient bg / textured or photo bg / low contrast.
- **Metrics:** SAD, MSE, gradient error, connectivity (standard matting metrics), IoU at α>0.5,
  boundary F-score, and a "hole accuracy" check on enclosed regions.
- **Classical baseline:** estimate the background colour from the image border → Lab-space colour distance →
  soft alpha + colour unmixing. This already handles maybe 50–70% of real logos (flat backgrounds).
- `ml/scripts/evaluate.py` runs any method (baseline, PyTorch checkpoint or ONNX) on the eval set and writes a report.

**Done when:** one command evaluates a method and prints per-category scores. The baseline score is recorded.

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

**Done when:** a `Dataset` produces unlimited varied samples, and a preview script shows a grid of them.

## Phase 3: Model + training

- **Parameter budget: ≤ 15 M total.** At that size: ~60 MB FP32 / ~30 MB FP16 / ~15 MB INT8 on disk;
  roughly 20–50 ms per 1024² logo on the RTX 5070 and ~0.6–1.5 s on a laptop CPU (estimates, measured in Phase 4).
- **Architecture v1:** U-Net with a pretrained `timm` encoder. Candidates within budget:
  - MobileNetV3-Large U-Net (~6 M): fast baseline, leaves ~9 M for a refiner
  - EfficientNet-B2/B3 U-Net (~10–13 M): stronger features for textured/photo backgrounds
  - ConvNeXt-Nano/Atto-based U-Net: compare if the above struggle on thin strokes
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

## Phase 4: Export + optimisation

- ONNX export (dynamic H/W, opset 17+). **Parity test:** PyTorch vs ONNX output max-diff < 1e-3.
- FP16 variant for GPU, INT8 (static, calibrated on the eval set) for CPU. Check quality loss against the eval set.
- Benchmark CPU / DirectML / CUDA at 512, 1024 and 2048. Pick the default inference resolution.
- Large images: infer at ≤1024 on the long side, then upsample α guided by the full-res image (or use tiling).
- Write `models/MODEL_SPEC.md`: input normalisation, padding to a multiple of 32, output meaning. **This is
  the contract the app implements**, plus golden input/output test images.

**Done when:** a `logo_matting_v1.onnx` (+ fp16/int8) with a spec, golden tests and benchmark numbers.

## Phase 5: Desktop app MVP

- Open file / drag-and-drop / paste from clipboard. Batch-process a folder.
- Before/after view on a checkerboard, plus a toggle to preview on a custom background colour.
- Post-processing controls: alpha threshold / feather, edge decontamination on/off, trim to content + padding.
- Export PNG (and WebP). Remember last-used settings.
- Inference in a background thread/worker, GPU with automatic CPU fallback (already in
  `app/src-tauri/src/inference.rs`), progress for batches.
- Bundle the model and `DirectML.dll` via `bundle.resources` in `tauri.conf.json` (the release build reads
  `resources/models/logo_matting.onnx`).
- Golden-image tests check the app's pre/post-processing matches Python exactly.

**Done when:** you can drop in 50 real logos and get usable transparent PNGs without leaving the app.

## Phase 6: Polish + distribution

- **SVG export** via vectorisation (`vtracer`). Logos are the ideal input for it.
- Manual touch-up brush (keep/remove) for the occasional failure.
- Windows installer (MSI/NSIS), app icon, auto-update. Model versioning (the app knows which model it ships).
- Optional CLI mode for scripting.

## Phase 7 (stretch): Improvement loop

- "Report bad result" saves the input plus the user's corrected mask locally into a folder `ml/` can train on.
- Periodic fine-tune → re-export → ship a new model file.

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
