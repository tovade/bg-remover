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

## Real eval set (hand-labelled)

Not collected yet. 60 L3D logos are downloaded to `ml/data/sources/l3d_sample/` as a start.
See `ml/data/README.md` for the labelling workflow.
