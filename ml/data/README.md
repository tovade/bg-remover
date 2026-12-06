# Data

Everything in this folder is git-ignored except this README. Datasets are rebuilt from scripts
or kept outside git (real logos may be copyrighted or trademarked: don't publish them).

```
data/
├── eval/
│   ├── smoke/           synthetic, generated: scripts/make_smoke_evalset.py
│   ├── real_composite/  held-out real logos on held-out photos/backgrounds: scripts/make_composite_evalset.py
│   └── real/            real logos, hand-checked mattes (you build this, see below)
└── sources/     downloaded raw material, each folder with a sources.csv (origin + licence per file)
    ├── wikimedia_pd_textlogo/   transparent logo PNGs: scripts/fetch_wikimedia_logos.py
    ├── wikimedia_cc0_photos/    background photos: scripts/fetch_wikimedia_photos.py
    ├── fonts/                   Google Fonts TTFs: scripts/fetch_google_fonts.py
    └── l3d_sample/              256×256 trademark images, mostly on white: scripts/fetch_l3d_sample.py
```

Rebuild everything from scratch (the fetchers are resumable; `--count` is the total to reach):

```powershell
uv run python scripts/fetch_wikimedia_logos.py --count 1000
uv run python scripts/fetch_wikimedia_photos.py --count 400
uv run python scripts/fetch_google_fonts.py
uv run python scripts/make_smoke_evalset.py
uv run python scripts/make_composite_evalset.py
```

Logos and photos are split into train/val by file name (`synth.split_of`, 85/15), so the held-out
eval set never shares a logo or a photo with training. Fonts are shared.

## Logo sources

| Source | What | Licence | Script |
|---|---|---|---|
| Wikimedia Commons, Category:PD_textlogo | SVG logos rendered to PNG **with transparency**: exact ground truth when composited onto a background | Public domain (simple text/shapes). Trademark rights still apply | `fetch_wikimedia_logos.py` |
| Wikimedia Commons, Category:CC-Zero | Photos (≥ 800 px) used as busy backgrounds. Licence checked per file | CC0 or public domain only | `fetch_wikimedia_photos.py` |
| Google Fonts | ~270 Latin families (sans 35%, display 25%, serif 18%, handwriting 18%, mono 4%), regular + bold | OFL / Apache 2.0 / UFL: rendering images is allowed | `fetch_google_fonts.py` |
| L3D (EUIPO trademark register) | Real logo images, 256×256, mostly on white, no transparency: need labelling | CC BY 4.0 (dataset). Cite arXiv:2112.05404. Marks belong to their owners | `fetch_l3d_sample.py` |

Not used: LLD-logo (academic research only, and its own page warns it contains unwanted non-logo images).

Private use for evaluation and training is fine. The project isn't open source, but **shipping the app
still distributes the trained model**, so prefer the public-domain and CC BY sources for training data.

Each eval set has a `manifest.csv` (`id,image,alpha,fg,category,source,notes`, paths relative to
the set folder). Format details: `src/logo_matting/evalset.py`.

## Building the real eval set

Target: 150–300 real-world logo images covering the categories below.

1. **Collect** logos as people actually encounter them: screenshots, JPEGs from websites, scans,
   photos of print. Put them in `data/eval/real/images/`. Aim for a spread across categories:
   - `flat`: logo on a single colour
   - `gradient`: logo on a colour gradient
   - `textured`: logo on a texture, pattern or photo
   - `low_contrast`: logo colour close to the background colour
   - `bg_inside`: logo contains the background colour (e.g. white text in a badge, on white).
     Label those parts as **opaque** (white in the matte): they're part of the logo.
2. **Pre-label**: `uv run python scripts/prelabel.py`. It writes baseline drafts to `alpha_draft/`
   and adds rows to `manifest.csv`.
3. **Correct** each draft in an image editor (GIMP, Krita, Photopea). White = logo, black =
   background, grey = partly transparent edges. Save it as `alpha/<id>.png`. For flat backgrounds
   the draft is often already right: check it, then copy it across.
4. **Categorise**: fill in the `category` column of `manifest.csv`.
5. **Evaluate**: `uv run python scripts/evaluate.py --method baseline --set data/eval/real --save-preds`.
   Items without an `alpha/` file yet are skipped, so the set can grow gradually.

Real items have no `fg` (true colour), so EdgeComp is blank for them.
