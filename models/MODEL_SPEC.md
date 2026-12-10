# Model spec: `logo-matting/1`

The contract between the trained model and the app. Every model with `contract = logo-matting/1` in its
metadata works with the same app code. A new model is a new file, not an app change. Change the contract
version only if the meaning of the input or output changes.

The model files are not in git (see `manifest.json` for what was exported, from which run, with
sha256 per file). Rebuild them with:

```powershell
cd ml
uv run python scripts/export_onnx.py --run runs/train/<run> --version <x.y.z>
```

## Files

| File | Precision | For | Size (v0.2.0) |
|---|---|---|---|
| `logo_matting.onnx` | fp32 | reference; CPU | 59 MB |
| `logo_matting_fp16.onnx` | fp16 inside, fp32 in/out | GPU (DirectML) | 30 MB |
| `logo_matting_int8.onnx` | int8 (static, QDQ) inside, fp32 in/out | not shipped since v0.2.0 | 16 MB |

All three take the same input and give the same output (types included), so the app can choose a file
without changing anything else. **The app ships fp16 and fp32:** fp16 on DirectML (same quality as fp32), fp32
on the CPU. int8 was the CPU file up to v0.1.0; v0.2.0's int8 loses 0.9 MAE on bg_inside, so the CPU
now runs the reference itself (~60% slower than int8 at 1024 px; numbers in `docs/RESULTS.md`). `LOGO_MODEL_PATH=<file.onnx>` makes the app use one file everywhere.

### Metadata (ONNX `metadata_props`)

| Key | Example | Use |
|---|---|---|
| `model_version` | `0.2.0` | show in the app's About box, log it |
| `contract` | `logo-matting/1` | **refuse to run** a model with a different contract |
| `precision` | `fp32` / `fp16` / `int8` | |
| `max_side` | `1024` | long side the network runs at (see pre-processing) |
| `min_side` | `512` | shorter sides are padded up to it (see pre-processing) |
| `source_run`, `train_step`, `encoder`, `params`, `git`, `exported` | | where it came from |

## Input

- Name `image`, type float32, shape `(1, 3, H, W)`: batch 1, planar RGB (NCHW).
- H and W: any size from 8 to 8192. Padding to a multiple of 32 happens **inside** the model.
- Optional, for speed only: a runtime may pad further itself (edge pixels repeated at the bottom and
  right, as the model does) and crop the output back. The app does this for its "Faster on the
  graphics card" setting (multiples of 256, one fixed-size DirectML session per size). It is not the
  reference: it costs 0.1 MAE on v2 overall and 1.8 on `bg_inside` (`docs/RESULTS.md`). The Python
  reference does the same with `Predictor(pad_multiple=256)` / `evaluate.py --pad-multiple 256`.
- Values in [0, 1]: the 8-bit sRGB value / 255, as stored in the file. No gamma, colour management or
  mean/std normalisation: **normalisation happens inside the model.**
- Images with an alpha channel: flatten onto white first (`rgb · a + 1 · (1 − a)`), as training and
  evaluation do.
- Apply the EXIF orientation before anything else (JPEGs from phones and cameras).

## Pre-processing

1. Decode to 8-bit RGB, apply EXIF orientation, flatten alpha onto white.
2. If `max(H, W) > max_side` (1024): scale down to `(round(H·s), round(W·s))` with `s = max_side / max(H, W)`,
   using an **area / box filter** (`cv2.INTER_AREA`, `fast_image_resize` box, or similar). Otherwise leave
   it as is: never scale up.
3. Convert to float32 / 255, HWC → CHW, add the batch dimension.
4. If a side is under `min_side` (512): pad it up to 512, **centred** (top = ⌊(512 − H)/2⌋, the rest at
   the bottom; the same for left/right), repeating the edge pixels. Run the model, then crop the
   padding off the output. The model is trained on 512² canvases: without this it can drop small,
   tightly cropped logos whole (`docs/RESULTS.md`, "Small images"). Reference:
   `centre_pad` in `ml/src/logo_matting/onnx_infer.py`; `evaluate.py --min-side 0` turns it off.

## Output

- Name `matte`, type float32, shape `(1, 4, h, w)`: the same h and w as the input you passed in.
- Channel 0: **alpha** in [0, 1]. 1 = logo, 0 = background, in between = anti-aliased edges, shadows, glows.
- Channels 1–3: **foreground RGB** in [0, 1], *not* premultiplied: the logo's own colour with the
  background's colour removed from the edges (no fringe). Undefined where alpha is 0.

Background-coloured parts that the logo encloses (white text inside a badge, on white) count as logo
(alpha 1). Parts that touch the open background are background.

## Post-processing

1. If step 2 scaled down: scale all 4 channels back up to the original H × W **bilinearly with
   half-pixel centres** (`align_corners = false`, `cv2.INTER_LINEAR`), then clamp to [0, 1].
2. RGBA output: `R, G, B = fg`, `A = alpha`, each `round(x · 255)` to 8 bits. Optionally set RGB to 0
   where A = 0 (smaller PNGs, no hidden colours).

The Python reference implementation is `ml/src/logo_matting/onnx_infer.py` (`OnnxPredictor`).

## Golden tests (`golden/`)

`golden.json` lists the cases, with the sha256 of the fp32 model they were made with. Per case:

| File | Content |
|---|---|
| `<name>.png` | input, 8-bit RGB |
| `<name>.alpha.png` | expected alpha, 16-bit grey |
| `<name>.fg.png` | expected foreground, 8-bit RGB |

The expected output is the fp32 model run on the CPU through the steps above. Five cases are one per
background category, at sizes that are not multiples of 32. The `resized` case (1280 px) is over
`max_side`, so it also tests the app's resize steps.

Tolerances (absolute, values in [0, 1]; also in `golden.json`):

| Case | max abs | mean abs |
|---|---|---|
| no resize, fp32 | 0.01 | 0.001 |
| `resized` | 0.25 | 0.01 (resize implementations differ slightly) |

The fp16 (and int8) files are not expected to match these tolerances: compare them with the quality
numbers in `docs/RESULTS.md` instead. `cargo run --release --example bench` (in `app/src-tauri`) runs
every file against the goldens and times it on DirectML and the CPU.
