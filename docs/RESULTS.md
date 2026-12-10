# Results

Every method that gets evaluated is recorded here: what was run, on which set, with which numbers.

**Metrics** (see `ml/src/logo_matting/metrics.py`):

| Metric | Meaning | Scale |
|---|---|---|
| MAE / MSE ↓ | Alpha error per pixel | × 1000 |
| Grad ↓ | Edge sharpness error (Gaussian gradient magnitudes) | × 1000 |
| IoU ↑ | Overlap of logo masks at α ≥ 0.5 | 0–1 |
| BoundF ↑ | Outline F-score within 2 px | 0–1 |
| Holes ↑ | Share of enclosed holes (inside "o", rings) made transparent | 0–1 |
| EdgeComp ↓ | Edge error when placed on black and white: catches colour fringing | 8-bit levels |
| ms | Runtime per image (CPU for the baseline) | ms |

Reproduce:

```powershell
cd ml
uv run python scripts/make_smoke_evalset.py
uv run python scripts/evaluate.py --method baseline --save-preds
```

---

## Smoke set (synthetic, 150 items, seed 1234)

Procedural logos with exact ground truth: 30 per category, 256–1024 px, 70% JPEG-compressed
(quality 35–95), 25% resampled. It tests the pipeline. **It doesn't stand in for real logos.**

### Classical baseline, 2026-12-06

Border-fitted background model (flat or quadratic gradient) + colour un-mixing against the
nearest logo colour, or black/white for shadows/glows. CPU, NumPy/SciPy.

| category | n | MAE↓ | MSE↓ | Grad↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ | ms |
|---|---|---|---|---|---|---|---|---|---|
| flat | 30 | 4.8 | 1.9 | 0.10 | 0.959 | 0.979 | 0.924 | 13.3 | 123 |
| gradient | 30 | 5.8 | 2.8 | 0.12 | 0.951 | 0.975 | 0.921 | 10.3 | 123 |
| textured | 30 | 61.6 | 44.3 | 0.56 | 0.734 | 0.669 | 0.837 | 18.5 | 142 |
| low_contrast | 30 | 9.3 | 5.7 | 0.22 | 0.901 | 0.917 | 0.906 | 14.1 | 117 |
| bg_inside | 30 | 24.3 | 21.4 | 0.91 | 0.940 | 0.656 | 0.897 | 16.5 | 145 |
| **all** | 150 | 21.2 | 15.2 | 0.38 | 0.897 | 0.839 | 0.899 | 14.6 | 130 |

(Regenerated after the Phase 2 rendering speed-up, which layers shapes after anti-aliasing. The scores
moved by at most 0.01.)

Reference floor, "opaque" (keeps everything): MAE 821, IoU 0.178, BoundF 0, Holes 0.

**What it gets wrong (the model's job):**
- **Textured backgrounds:** fails outright (MAE 62). No smooth colour model fits noise, patterns or photos.
- **`bg_inside`:** logo parts in the background colour (white text on a badge, on white) are punched
  out as holes. BoundF 0.66.
- **Shadows:** light ones become soft black alpha; dark ones look like solid grey logo pixel by pixel.
  Over gradients they leave streaks.
- **JPEG colour smearing** thickens edges and adds speckle on strong colour contrasts.
- **Strokes 1–2 px wide** keep some colour fringe.

## Held-out real logos, composited (700 items): the main comparison set

The 140 real public-domain logos that training never sees (stable split by file name), each placed
once on every background category. Textured backgrounds use held-out real photos half the time.
Exact ground truth. One-colour logos can't be `bg_inside`, so they fall back to `flat`
(hence flat 202 / bg_inside 78).

```powershell
uv run python scripts/make_composite_evalset.py
uv run python scripts/evaluate.py --method baseline --set data/eval/real_composite --save-preds
```

### Classical baseline, 2026-12-06

| category | n | MAE↓ | MSE↓ | Grad↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ | ms |
|---|---|---|---|---|---|---|---|---|---|
| flat | 202 | 6.8 | 3.7 | 0.12 | 0.941 | 0.978 | 0.875 | 11.7 | 132 |
| gradient | 140 | 7.8 | 4.3 | 0.12 | 0.931 | 0.954 | 0.846 | 12.2 | 123 |
| textured | 140 | 212.1 | 174.0 | 2.42 | 0.449 | 0.424 | 0.689 | 25.7 | 117 |
| low_contrast | 140 | 31.5 | 25.3 | 0.56 | 0.726 | 0.739 | 0.867 | 21.6 | 113 |
| bg_inside | 78 | 47.2 | 42.8 | 1.15 | 0.679 | 0.629 | 0.916 | 28.7 | 130 |
| **all** | 700 | 57.5 | 46.5 | 0.78 | 0.768 | 0.776 | 0.835 | 18.5 | 123 |

Real photos behind logos are where the baseline collapses (textured MAE 212). On procedural
textures alone it was 104 (earlier 140-item version of this set, 14 logos, no photos).

### `regnety016_unet` (14.5 M), 2026-12-07

40k steps, batch 8 × 512², 860 training logos, 343 photos, ~2.6 h on the RTX 5070 Laptop. Commit 45f90ea.
`ms` is PyTorch bf16 on the GPU, not the app's ONNX path.

| category | n | MAE↓ | MSE↓ | Grad↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ | ms |
|---|---|---|---|---|---|---|---|---|---|
| flat | 202 | 2.7 | 1.3 | 0.05 | 0.972 | 0.985 | 0.935 | 6.6 | 34 |
| gradient | 140 | 2.5 | 1.2 | 0.04 | 0.961 | 0.982 | 0.911 | 7.0 | 30 |
| textured | 140 | 4.1 | 2.1 | 0.10 | 0.935 | 0.950 | 0.960 | 8.5 | 28 |
| low_contrast | 140 | 5.0 | 2.6 | 0.09 | 0.920 | 0.967 | 0.926 | 8.8 | 29 |
| bg_inside | 78 | 29.1 | 26.8 | 0.71 | 0.761 | 0.742 | 0.900 | 23.3 | 31 |
| **all** | 700 | 6.3 | 4.5 | 0.14 | 0.929 | 0.947 | 0.930 | 9.4 | 31 |

9× lower MAE than the baseline overall, 50× on photo backgrounds. Beats it on every category and metric.
Training-time validation: generated images from training logos MAE 2.0 vs held-out logos 2.7 (gap +0.7 by
the end, from −0.8 at 10k steps): it is starting to fit its 860 logos.

What the worst items show (contact sheet `runs/eval/regnety016_unet__real_composite__*/overview.png`):
- **Many bg_inside "errors" can't be solved from pixels.** When the background-coloured part of the logo is
  not enclosed by other logo parts (e.g. blue letters on the same blue, cut off at the image border), the
  pixels are identical to background. The ground truth calls them opaque; nothing in the image says so.
  The eval set (and the training data) should only use bg_inside when those parts are enclosed.
- **Knock-out logos conflict with the "keep opaque" rule.** A logo whose white parts are really transparent
  holes (RIAA, mpb) looks exactly like white parts on a white background. The model fills them in, which
  is the product decision, but the ground truth says transparent and scores it as an error (MAE 114).
  The training data has the same contradiction.
- Busy real photos are still the hardest real errors: parts of the logo get lost in the photo.

## Held-out real logos, v2 (781 items): the comparison set from 2026-12-07 on

Same logos, photos and seed as v1, with the first finding above fixed (`synth.settle_bg_coloured`):
on solid backgrounds, a background-coloured logo part counts as logo only when the rest of the logo
encloses it. Parts that run into the open background become transparent. Only about a quarter of logos have an
enclosed colour, so bg_inside gets up to two extra images per qualifying logo: 118 images from 42 logos (v1:
78 from 78, many unsolvable). The training data uses the same rule from now on (the 15 M and 25 M runs
started before the change). The knock-out finding is not fixed yet.

```powershell
uv run python scripts/make_composite_evalset.py      # → data/eval/real_composite_v2
uv run python scripts/evaluate.py --method baseline --set data/eval/real_composite_v2 --save-preds
```

### Classical baseline

| category | n | MAE↓ | MSE↓ | Grad↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ |
|---|---|---|---|---|---|---|---|---|
| flat | 243 | 7.9 | 4.6 | 0.13 | 0.940 | 0.979 | 0.874 | 11.8 |
| gradient | 140 | 7.8 | 4.3 | 0.12 | 0.931 | 0.954 | 0.846 | 12.2 |
| textured | 140 | 212.1 | 174.0 | 2.42 | 0.449 | 0.424 | 0.689 | 25.7 |
| low_contrast | 140 | 30.9 | 25.0 | 0.56 | 0.736 | 0.740 | 0.872 | 22.2 |
| bg_inside | 118 | 36.6 | 32.1 | 0.95 | 0.798 | 0.691 | 0.922 | 15.1 |
| **all** | 781 | 52.9 | 42.7 | 0.74 | 0.793 | 0.789 | 0.839 | 16.7 |

### 15 M vs 25 M, 2026-12-07

Same data (860 training logos, 343 photos, generated before the bg_inside fix), same 40k-step schedule,
batch 8 × 512². Only the encoder differs: RegNetY-016 (14.5 M) vs RegNetY-032 (24.2 M). Step time 217 vs
311 ms (~2.6 h vs ~3.5 h on the RTX 5070 Laptop). Commit 480f40e.

`regnety016_unet` (14.5 M):

| category | n | MAE↓ | MSE↓ | Grad↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ | ms |
|---|---|---|---|---|---|---|---|---|---|
| flat | 243 | 2.5 | 1.1 | 0.05 | 0.973 | 0.987 | 0.941 | 6.6 | 32 |
| gradient | 140 | 2.5 | 1.2 | 0.04 | 0.961 | 0.982 | 0.911 | 7.0 | 29 |
| textured | 140 | 4.1 | 2.1 | 0.10 | 0.935 | 0.950 | 0.960 | 8.5 | 27 |
| low_contrast | 140 | 5.5 | 2.9 | 0.09 | 0.916 | 0.962 | 0.922 | 10.0 | 27 |
| bg_inside | 118 | 17.0 | 15.0 | 0.39 | 0.889 | 0.840 | 0.704 | 14.4 | 28 |
| **all** | 781 | **5.5** | 3.7 | 0.12 | 0.941 | 0.953 | 0.912 | 8.8 | 29 |

`regnety032_unet` (24.2 M):

| category | n | MAE↓ | MSE↓ | Grad↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ | ms |
|---|---|---|---|---|---|---|---|---|---|
| flat | 243 | 3.1 | 1.7 | 0.06 | 0.964 | 0.977 | 0.942 | 7.0 | 34 |
| gradient | 140 | 2.5 | 1.2 | 0.04 | 0.962 | 0.978 | 0.915 | 6.9 | 30 |
| textured | 140 | 4.3 | 2.4 | 0.10 | 0.937 | 0.957 | 0.942 | 8.4 | 27 |
| low_contrast | 140 | 6.4 | 3.8 | 0.10 | 0.910 | 0.954 | 0.923 | 10.2 | 28 |
| bg_inside | 118 | 17.7 | 15.7 | 0.40 | 0.886 | 0.835 | 0.703 | 14.3 | 28 |
| **all** | 781 | **6.0** | 4.2 | 0.12 | 0.937 | 0.948 | 0.909 | 8.9 | 30 |

On v1 (700 items) the 25 M scores MAE 7.0 vs 6.3 for the 15 M (flat 3.3, gradient 2.5, textured 4.3,
low_contrast 6.1, bg_inside 31.6; IoU 0.924).

**Findings:**
- **The 25 M is not better: it is ~9% worse overall** (MAE 6.0 vs 5.5 on v2, 7.0 vs 6.3 on v1), level on
  gradient/textured, worse on flat and low_contrast. Its training-time validation matched the 15 M at every
  checkpoint from 12k steps on (held-out logos MAE 2.8 at the end, gap +0.9 vs +0.7). With 860 logos, extra
  capacity goes into fitting the training logos, not into generalising. **Size is not the bottleneck at this
  amount of data.**
- v2 roughly halves the bg_inside error compared to v1 (17 vs 29), because unsolvable items are gone. The
  remaining weak spot is Holes on bg_inside (0.70, baseline 0.92): both models were trained under the old
  rule, where every background-coloured part was opaque, so they fill letter counters that share the
  background colour. Training on data with the new rule should fix most of this.

### 15 M on the new data (`regnety016_unet_3k`), 2026-12-07

Same 15 M model and 40k-step schedule, on 2,568 training logos (was 860) and 1,702 photos (was 343), with
bg_inside only where the background-coloured parts are enclosed. 6 data workers, 255 ms/step, 3 h.
Training-time validation at 40k: held-out logos MAE 7.7, IoU 0.963 (not comparable with the 2.7 of the
earlier run: different held-out logos and the new bg_inside rule).

| category | n | MAE↓ | MSE↓ | Grad↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ | ms |
|---|---|---|---|---|---|---|---|---|---|
| flat | 243 | 4.7 | 3.4 | 0.08 | 0.963 | 0.977 | 0.947 | 6.8 | 33 |
| gradient | 140 | 2.6 | 1.2 | 0.04 | 0.963 | 0.980 | 0.917 | 6.8 | 29 |
| textured | 140 | 4.3 | 2.5 | 0.10 | 0.935 | 0.956 | 0.956 | 8.4 | 27 |
| low_contrast | 140 | 4.3 | 2.1 | 0.08 | 0.918 | 0.964 | 0.909 | 9.4 | 28 |
| bg_inside | 118 | 14.9 | 13.1 | 0.35 | 0.902 | 0.863 | 0.716 | 13.0 | 28 |
| **all** | 781 | **5.7** | 4.1 | 0.12 | 0.941 | 0.954 | 0.913 | 8.5 | 30 |

Padded to ×256 (as the app's "Faster on the graphics card"): all 5.2, flat 2.6, low_contrast 4.1,
bg_inside 16.4 (the old model: 5.6 / 18.8).

Per image, against `regnety016_unet` on v2:

| | mean | median | MAE > 20 | MAE > 50 | MAE < 5 |
|---|---|---|---|---|---|
| `regnety016_unet` | 5.5 | 1.59 | 43 | 15 | 79% |
| `regnety016_unet_3k` | 5.7 | 1.38 | 40 | 17 | 81% |
| `regnety016_unet_3k`, ×256 | 5.2 | 1.43 | 38 | 17 | 80% |

By image size (long side): < 400 px 7.6 → 11.5 (worse), 400–700 px 5.6 → 5.0, ≥ 700 px 4.6 → 3.9.

**Findings:**
- **More data helps most images:** bg_inside 17.0 → 14.9 (38 images better, 12 worse), low_contrast
  5.5 → 4.3 (44 better, 7 worse), median MAE 1.59 → 1.38. It fixes several of the old model's worst
  failures: badges it hollowed out (CE Lejaedense 45.8 → 0.4, Uzbek Railways 39.9 → 0.1), red-on-red
  (KCBA 57.1 → 2.3), the Mc logo (205 → 92).
- **But it has new total failures**, which hide in the mean: a few small, simple logos on a near-white
  background come out **completely empty** (DWC wordmark 2.3 → 407, Cracker Barrel 1.5 → 150, a Line 6
  icon 3.6 → 45). Upscaling small images before the network does not fix it (tested at 512/640/768 px):
  it is these images, not their size.
- **The enclosed-only bg_inside rule over-applies:** it now cuts out white shapes enclosed by a coloured
  badge that the truth keeps (the "4" in a green disc 2.2 → 72, the lines in a purple tile 0.3 → 64, "mpb"
  in a blue drop 0.4 → 15). Whether white inside a badge is logo or background is ambiguous; the eval set
  says logo.
- Not shipped yet: an empty result on a simple logo is the worst failure the app can show.

Image | truth | old model | new model: [new failures](img/3k_new_failures.png), [fixed](img/3k_fixed.png).

### Small images: pad them to 512 before the network, 2026-12-07

**Cause of the empty results:** the failing images are small and tight, e.g. Cracker Barrel at
260 × 96 px. Training only ever shows 512² canvases with room around the logo; at 96 px high the
deepest features are 3 px tall. Upscaling first does not help (tested at 512/640/768 px long side).
Adding 5% of margin (edge pixels repeated) fixes Cracker Barrel (150 → 1.1) and the Line 6 icon
(45 → 6.2); the DWC wordmark, whose letters run off the edge, needs 30% (407 → 15).

**Fix at inference:** pad every side under 512 px up to 512, centred, edge pixels repeated, run the
model, crop the padding off (`min_side`, `models/MODEL_SPEC.md`). On v2:

| | all | median | MAE > 20 | MAE > 50 | flat | gradient | textured | low_contrast | bg_inside |
|---|---|---|---|---|---|---|---|---|---|
| `regnety016_unet` | 5.50 | 1.59 | 43 | 15 | 2.5 | 2.5 | 4.1 | 5.5 | 17.0 |
| `regnety016_unet`, min 512 | 5.42 | 1.58 | 42 | 15 | 2.0 | 2.5 | 4.1 | 5.4 | 17.4 |
| `regnety016_unet_3k` | 5.72 | 1.38 | 40 | 17 | 4.7 | 2.6 | 4.3 | 4.3 | 14.9 |
| `regnety016_unet_3k`, min 256 | 5.07 | 1.36 | 37 | 17 | 2.8 | 2.5 | 4.3 | 4.2 | 14.7 |
| `regnety016_unet_3k`, min 384 | 4.99 | 1.36 | 37 | 15 | 2.5 | 2.5 | 4.3 | 4.2 | 14.9 |
| **`regnety016_unet_3k`, min 512** | **4.88** | 1.38 | **34** | **14** | 2.3 | 2.4 | 4.2 | 4.0 | 14.9 |

With the padding the new model beats the old one in every category, 11% lower MAE overall. The old
model hardly changes. The app and `evaluate.py` now pad to 512 by default; earlier tables are without it.

**Fix in training** (`data.small_ratio`, `dataset.pad_to`): 15% of items are made small (long side
96–480 px, mostly wide) and padded to 512 the same way, so the model learns the inputs it now gets.
Running overnight with 60k steps instead of 40k (held-out error was still falling at 40k), together
with hard cases (below): `configs/regnety016_unet_3k_hard_60k.yaml`.

**In the app:** a result that keeps under 0.1% of the image counts as "almost nothing kept" and says
so, with a link to report it; a folder run lists those images after saving.

### Hard cases: train more on what the model gets wrong, 2026-12-07

`scripts/mine_hard.py` puts every *training* logo (2,568) on every background type, twice, runs
`regnety016_unet_3k` and records the alpha MAE per (logo, category): 11,062 pairs in 9 minutes
(`data/hard/regnety016_unet_3k.csv`; bg_inside falls back to flat for logos without an enclosed colour).
Held-out logos and the test sets are not mined, so their scores stay honest.

MAE per pair: median 1.5, 75th percentile 2.9, 90th 6.0, 95th 10.2, 99th 48.9. By category: flat 2.0,
gradient 2.0, low_contrast 3.6, textured 4.1, bg_inside 14.3. The worst 10% (MAE > 6) are 1,106 pairs over
733 logos: textured 324, low_contrast 313, bg_inside 294, gradient 88, flat 87.

The overnight run takes 20% of its items from those pairs (`data.hard_list`, `hard_ratio: 0.2`,
`hard_top: 0.1`): each hard pair is then seen about 3× as often as an average one. Moderate on purpose:
the very worst pairs may be unsolvable (e.g. a logo on a background colour too close to its own).

### `regnety016_unet_3k_hard_60k` (overnight), 2026-12-08

Same 15 M model, `regnety016_unet_3k`'s data plus 15% small padded items and 20% hard cases, 60k steps
instead of 40k (4 h 30 at 260 ms/step). All three changed at once, so their effects can't be separated.

The quick validation during training (held-out logos, a small set) improved a lot: 4.4 at the end vs 7.7 for
`regnety016_unet_3k`. The train/held-out gap shrank from +5.8 to +1.9.

v2 (781 items), all with the app's 512 minimum padding:

| model | all MAE↓ | median | > 50 | > 20 | > 10 | flat | gradient | textured | low_contrast | bg_inside |
|---|---|---|---|---|---|---|---|---|---|---|
| `regnety016_unet` (v0.1.0) | 5.42 | 1.58 | 15 | 42 | 87 | **2.0** | 2.5 | 4.1 | 5.4 | 17.4 |
| `regnety016_unet_3k` | 4.88 | 1.38 | 14 | 34 | **65** | 2.3 | 2.4 | 4.2 | **4.0** | 14.9 |
| `regnety016_unet_3k_hard_60k` | **4.78** | **1.30** | **12** | **30** | 70 | 2.3 | 2.4 | **3.8** | 4.4 | **14.3** |
| same, ×256 padding (fast mode) | 4.74 | 1.28 | 12 | 29 | 67 | 2.3 | 2.1 | 3.8 | 4.5 | 14.3 |

Per image (difference > 1 MAE): better than `regnety016_unet_3k` on 68, worse on 35, tie on 678;
better than v0.1.0 on 101, worse on 29. bg_inside images over 20 MAE: 29 → 24 → 18.

- **A smaller gain on the test set than the validation suggested** (4.88 → 4.78). Fewer big failures,
  textured and bg_inside better, low_contrast slightly worse.
- **bg_inside is still mostly a coin flip on one question:** a shape in the background colour inside the
  logo (the train inside the yellow disc, the white "4" in the green disc). The truth keeps both. Each
  model keeps some and removes others, and the hard-case run flipped several in each direction
  ([biggest gains](img/hard_better.png), [biggest losses](img/hard_worse.png)). Hard-case training does
  not settle this; it is the step 2 decision in PLAN (keep or remove such shapes).
- **Two new non-bg_inside mistakes:** Ooblets (gradient) has its letter holes filled in, and a low-contrast
  tree diagram gets a white wedge. Both were fine before.
- **Fast mode (×256 padding) now costs nothing:** 4.74 vs 4.78, bg_inside 14.3 in both. With v0.1.0 it
  cost 1.8 on bg_inside, which is why it is off by default.

## Model v0.2.0 (`regnety016_unet_3k_hard_60k`), 2026-12-09

```powershell
uv run python scripts/export_onnx.py --run runs/train/regnety016_unet_3k_hard_60k --version 0.2.0
```

Same design, size and speed as v0.1.0. The v0.1.0 files are kept in `ml/runs/models_v0.1.0/`. v2 (781 items),
ONNX Runtime on the CPU, Python pre/post-processing with the 512 minimum padding:

| file | all MAE↓ | flat | gradient | textured | low_contrast | bg_inside | IoU↑ |
|---|---|---|---|---|---|---|---|
| PyTorch (reference) | 4.8 | 2.3 | 2.4 | 3.8 | 4.4 | 14.3 | 0.951 |
| `logo_matting_fp16.onnx` (GPU) | 4.8 | 2.3 | 2.5 | 3.9 | 4.5 | 14.3 | 0.951 |
| `logo_matting_int8.onnx` (CPU) | 4.9 | 2.4 | 2.3 | 3.9 | 4.5 | 15.2 | 0.950 |
| *v0.1.0 int8, for comparison (no minimum padding)* | *5.6* | | | | *5.8* | | *0.942* |

- **fp16 costs nothing.** int8 costs 0.9 on bg_inside (int8 vs fp32 on 30 calibration-check images: mean
  alpha difference 2.19 ×1000, against 1.62 for v0.1.0), and nothing measurable elsewhere.
- Rust golden test (`tests/golden.rs`) passes against the regenerated goldens.
- **The CPU now runs fp32, not int8.** `logo-bg-cli benchmark` rejected v0.2.0's int8 on the low_contrast
  golden: mask IoU 0.67 against the fp32 output (limit 0.75), bg_inside 0.86 (v0.1.0's int8: 0.90 and
  0.90). On the tree diagram int8 happens to skip fp32's white-wedge mistake; on the badge it punches holes.
  Recalibrating on 128 images instead of 64 made it worse (int8 vs fp32 2.19 → 5.67). fp32 on the CPU is
  the reference itself. Cost, from `logo-bg-cli benchmark` on this laptop (app path): 333 vs 205 ms per
  1024 px logo (+60%), 80 vs 49 ms at 512 px, 877 vs 778 MB RAM; installer 59 → 98 MB (NSIS), 67 → 106 MB
  (MSI). In the hardware table below, the 2026-12-08 run is v0.1.0 (CPU int8) and 2026-12-09 is v0.2.0
  (CPU fp32).

## Phase 4: ONNX export (`regnety016_unet` → model v0.1.0), 2026-12-07

```powershell
uv run python scripts/export_onnx.py --run runs/train/regnety016_unet --version 0.1.0
uv run python scripts/evaluate.py --method ../models/logo_matting_int8.onnx --set data/eval/real_composite_v2
```

**Quality on v2 (781 items)**, ONNX Runtime 1.32 on the CPU, Python reference pre/post-processing:

| file | size | MAE↓ | IoU↑ | BoundF↑ | Holes↑ | EdgeComp↓ | low_contrast MAE |
|---|---|---|---|---|---|---|---|
| PyTorch (reference) | – | 5.5 | 0.941 | 0.953 | 0.912 | 8.8 | 5.5 |
| `logo_matting.onnx` (fp32) | 59 MB | 5.5 | 0.941 | 0.953 | 0.911 | 8.8 | 5.7 |
| `logo_matting_fp16.onnx` | 30 MB | 5.5 | 0.941 | 0.953 | 0.911 | 8.8 | 5.6 |
| `logo_matting_int8.onnx` (Percentile calibration) | 16 MB | 5.6 | 0.942 | 0.954 | 0.909 | 9.1 | 5.8 |
| int8, MinMax calibration (first try, discarded) | 16 MB | 11.7 | 0.922 | 0.931 | 0.916 | 9.6 | 17.2 |
| PyTorch at `max_side` 512 instead of 1024 | – | 7.5 | 0.922 | 0.943 | 0.887 | 13.3 | 7.0 |

- **The fp32 export is exact:** max difference to PyTorch 5·10⁻⁶ at five sizes, odd ones included
  (the padding to ×32 is inside the graph). DirectML gives the same output as the CPU (golden check
  max 0.0001).
- **fp16 and int8 cost nothing measurable.**
- **int8 needs Percentile calibration.** With MinMax, a few extreme activations stretch the 8-bit ranges.
  Error doubles, low-contrast logos lose their edges (17.2 vs 5.7). Keeping the sensitive layers in fp32
  did not fix it (14.2 on a 75-item subset); Percentile (99.99 %) did (5.6). Calibration uses generated
  images from *training* logos, never the eval set.
- **Calibration memory:** ONNX Runtime keeps every layer's output for all calibration images at once,
  ~0.9 GB per 512² image: 64 images needed ~60 GB (filled the pagefile). The export now calibrates
  2 images at a time (`CalibStridedMinMax`, which despite its name works for every method).
- **1024 stays the default inference size:** 512 + bilinear upscaling costs 2 MAE points (7.5 vs 5.5).

**Speed**, median ms per image through the app's own ONNX Runtime (`ort` 2.0.0-rc.15,
`cargo run --release --example bench` in `app/src-tauri`), idle machine, RTX 5070 Laptop (100 W TGP),
input and output copies included. The app runs at ≤ 1024 on the long side, so 2048² is for reference.

| file | DirectML 512² | DirectML 1024² | DirectML 2048² | CPU 512² | CPU 1024² | CPU 2048² |
|---|---|---|---|---|---|---|
| fp32 (59 MB) | 62 | 160 | 600 | 73 | 277 | 1237 |
| fp16 (30 MB) | 92 | **119** | 254 | 102 | 390 | 1715 |
| int8 (16 MB) | **44** | 132 | 540 | **50** | **194** | 833 |
| *PyTorch + CUDA, fp32 / bf16 (not shippable)* | *26 / 25* | *77 / 53* | *293 / 199* | | | |

- **DirectML is ~2× slower than CUDA** on this GPU (fp32 160 vs 77 ms at 1024²). That is normal for
  DirectML on NVIDIA. The setup is not to blame: every heavy op runs on the GPU (ONNX Runtime's node
  placement log: only the size arithmetic for padding/upsampling falls back to the CPU), and a fixed-size
  export is no faster (146 vs 143 ms).
- The laptop also has an Intel GPU. Asking DirectML for the high-performance adapter made no difference
  here (Windows already picked the RTX), but the app should ask for it anyway: on other laptops the
  first adapter is the integrated one.
- **The CPU is not far behind:** int8 on the CPU (194 ms) is within 1.6× of the best GPU time (119 ms).
- fp16 has a fixed overhead (92 ms already at 512²): it only wins at 1024² and up.
- `ms` in the CPU evaluation tables above was measured with another heavy job running: ignore it.

### fp16 on DirectML: fast only at a fixed input size (found in Phase 5)

`cargo run --release --example shape_probe` in `app/src-tauri` times one session over a list of sizes.
Times in ms after warm-up, RTX 5070, 1024²:

| File | Size not seen first | First size the session saw | Size fixed at load (`with_dimension_override`) |
|---|---|---|---|
| fp32 | 165 | 148 | |
| int8 | 126 | 128 | |
| fp16 | 111 | **37** | **27** (512²: 10, 768×1024: 20) |

- DirectML fuses the fp16 graph only for one input size (the first, or the fixed one). Every other size
  runs unfused at ~3–4× the time. fp32 and int8 show no such effect, which is why the fixed-size
  fp32 export above was no faster.
- The app sees a new size with almost every logo, so it runs at the slow fp16 rate: ~110 ms at 1024²
  plus ~400 ms the first time a session meets an unaligned size. That is fine in use, since inference runs
  once per image and the sliders only redo post-processing.
- The fix: pad inputs to a few fixed sizes and keep one fixed-size session per size. Done in Phase 6
  as an opt-in setting, below.

### The app (Phase 5), release build

- Starts with the bundled models and DirectML.dll; Automatic picks the RTX 5070 (fp16).
- A 1280×426 logo (resized to 1024 wide): 278 ms from opening the file to the finished preview, the
  first image after start-up included. A 267×200 logo: 220 ms.
- Batch output matches the fp32 goldens to mean alpha difference ≤ 0.0004 (fp16 on DirectML).
- Installers: NSIS 52 MB, MSI 57 MB (both models included).

## Phase 6, 2026-12-07

### Fixed-size sessions ("Faster on the graphics card")

Inputs padded at the bottom/right (edge pixels repeated) to a multiple of 256, run on a fixed-size fp16
DirectML session for that size (built in the background the first time a size comes up, ~0.8 s, at most
6 kept), output cropped back.

Quality on v2 (781 items, the Python reference with the same padding, `evaluate.py --pad-multiple` /
`--pad-canvas`):

| Padding | flat | gradient | textured | low_contrast | bg_inside | **all** |
|---|---|---|---|---|---|---|
| model's own (to ×32), the reference | 2.5 | 2.5 | 4.1 | 5.5 | 17.0 | **5.5** |
| to ×256 | 1.9 | 2.3 | 4.3 | 5.3 | 18.8 | **5.6** |
| one 1024² canvas for everything | 2.1 | 6.7 | 18.6 | 8.8 | 22.7 | **10.2** |

Speed, `cargo run --release --example engine_speed [-- --fast]`: the 6 golden logos in turn, 3 rounds,
RTX 5070, ms per logo in rounds 2–3:

| | median | max |
|---|---|---|
| dynamic fp16 session (default) | 94 | 175 |
| fixed-size sessions (`--fast`) | 15 | 89 |
| CPU int8 | 26 | |

- The ×256 padding is nearly free overall (flat and gradient even improve) but costs 1.8 MAE on bg_inside (more repeated border around
  the logo shifts what counts as "enclosed"), the category that matters most here. So it is opt-in, off
  by default. VRAM peak +870 MB vs +470 MB for the dynamic session.
- The rust path matches the Python ×256 reference (same alpha within fp16 noise on the goldens).

### SVG export

`cargo run --release --example trace` traces the golden cut-outs (vtracer Poster preset, holes cut out,
upscaled to ~1024 px before tracing). Coverage error = share of pixels where the rendered SVG and the
cut-out disagree on opaque/transparent: 1.1–3.3% on most cases; the `gradient` case, with hairlines,
18%. 20–100 ms per trace, 15–160 KB per file.

### Installers

NSIS 58 MB, MSI 65 MB (`npm run bundle`): app, `logo-bg-cli.exe`, both models, DirectML.dll. Tauri
ships every binary of the crate by itself, so the CLI needs no `resources` entry (one made the MSI
fail with a duplicate component).

### Hardware benchmark (`logo-bg-cli benchmark`), 2026-12-08

The app's own path (`pipeline::predict`, pre/post-processing included) on square test logos. Each
device runs in its own worker process. Warm-up is 2 rounds, then the median of 10. "First" = loading
the model + the first logo, which is 900×500 so it never matches a timed size (DirectML runs fp16 fast
on the first size a session sees; timing 1024 first made 1024 look 3× faster than in real use). Each
device must match the fp32 goldens first: mean alpha difference and IoU of the logo masks (alpha > 0.5),
limits 0.01 / 0.95 for fp16 and 0.04 / 0.75 for int8. A device that fails is reported as wrong output
and not timed. Memory = this process's peak on the graphics card (own + shared), or peak RAM for the
CPU. Reports in `docs/benchmarks/`; regenerate the table with `ml/scripts/hardware_table.py --update`.

<!-- hardware-table:start -->
| PC | Device | Type | Model | First (s) | 256 px ms | 512 px ms | 1024 px ms | Memory MB | Output |  |
|---|---|---|---|---|---|---|---|---|---|---|
| Intel Core Ultra 9 275HX, 31 GB, Win 26300 (2026-12-08) | Intel(R) Graphics | integrated, shared, driver 32.0.101.6737 | fp16 | 1.7 | 69 | 68 | 190 | 725 | ok |  |
|  | Intel(R) Graphics | integrated, shared, driver 32.0.101.6737 | fp16 fast | 0.6 | 43 | 43 | 164 | 1954 | ok |  |
|  | NVIDIA GeForce RTX 5070 Laptop GPU | separate, 8 GB, driver 32.0.16.1692 | fp16 | 0.8 | 93 | 99 | 125 | 876 | ok | A F |
|  | NVIDIA GeForce RTX 5070 Laptop GPU | separate, 8 GB, driver 32.0.16.1692 | fp16 fast | 0.8 | 13 | 12 | 46 | 2104 | ok | F+ |
|  | Intel(R) Core(TM) Ultra 9 275HX | CPU 24c/24t (8P+16E) | int8 | 0.2 | 51 | 49 | 205 | 778 | ok |  |
| Intel Core Ultra 9 275HX, 31 GB, Win 26300 (2026-12-09) | Intel(R) Graphics | integrated, shared, driver 32.0.101.6737 | fp16 | 0.6 | 68 | 67 | 192 | 725 | ok |  |
|  | Intel(R) Graphics | integrated, shared, driver 32.0.101.6737 | fp16 fast | 0.6 | 43 | 42 | 168 | 1954 | ok |  |
|  | NVIDIA GeForce RTX 5070 Laptop GPU | separate, 8 GB, driver 32.0.16.1692 | fp16 | 0.7 | 91 | 91 | 121 | 876 | ok | A F |
|  | NVIDIA GeForce RTX 5070 Laptop GPU | separate, 8 GB, driver 32.0.16.1692 | fp16 fast | 0.7 | 12 | 11 | 43 | 2103 | ok | F+ |
|  | Intel(R) Core(TM) Ultra 9 275HX | CPU 24c/24t (8P+16E) | fp32 | 0.3 | 74 | 80 | 333 | 877 | ok |  |
<!-- hardware-table:end -->

This laptop (RTX 5070 Laptop, Intel graphics, Core Ultra 9 275HX):

- **For logos up to 512 px, the RTX's default mode is the slowest device:** 93–99 ms, against 49 ms
  on the CPU (int8) and 68 ms on the Intel graphics. Dynamic-size fp16 on DirectML has a fixed cost of
  ~90 ms (see "fp16 on DirectML" above). The RTX only wins at 1024 px (125 vs 190 / 205 ms).
  Automatic picks the RTX, which is right for large logos and costs ~45 ms per small one.
- The **Intel graphics** (first timing): close to the CPU in every mode. "Faster on the graphics card"
  helps it at 512 (43 vs 68 ms) but barely at 1024 (164 vs 190).
- **Golden check:** fp16 on both GPUs matches the fp32 reference to a mean alpha difference of ≤ 0.0003;
  int8 on the CPU to ≤ 0.012, with mask IoU ≥ 0.92 (bg_inside, low_contrast: the edges of ambiguous
  inner parts move).
- **Memory with "Faster on the graphics card":** ~2 GB on either GPU once 6 fixed-size sessions are
  cached (the app's limit, reached when a batch has many sizes), against ~0.9 GB by default. On the Intel
  graphics that is shared RAM.
- The whole run takes 26 s here, and `--quick` 9 s.

## Real eval set (hand-labelled)

Not collected yet. 60 L3D logos are downloaded to `ml/data/sources/l3d_sample/` as a start.
See `ml/data/README.md` for the labelling workflow.
