from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from logo_matting import synth
from logo_matting.baseline import to_lab
from logo_matting.dataset import LogoMattingDataset, find_logos, small_size

RED, WHITE = (220, 30, 40), (255, 255, 255)


@pytest.fixture
def logo_dir(tmp_path):
    """Transparent badge logos: a red disc with white text, padded with transparency."""
    for i in range(40):
        im = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse((60, 10, 240, 190), fill=(*RED, 255))
        d.rectangle((100, 80, 200, 120), fill=(*WHITE, 255))  # "text" bar
        im.save(tmp_path / f"badge_{i:02d}.png")
    return tmp_path


def test_split_is_stable_and_disjoint(logo_dir):
    train, val = find_logos([logo_dir], "train"), find_logos([logo_dir], "val")
    assert train and val
    assert not {p.name for p in train} & {p.name for p in val}
    assert synth.split_of("same_name.png") == synth.split_of("same_name.png")


def test_load_logo_crops_to_visible_pixels(logo_dir):
    fg, alpha = synth.load_logo(next(logo_dir.glob("*.png")))
    assert alpha.shape == (181, 181)  # the disc's bounding box, not the 300×200 canvas
    assert alpha.max() == 1.0 and fg.shape == (*alpha.shape, 3)


def test_resize_rgba_has_no_dark_fringe():
    # Red square on fully transparent (black) pixels: naive resizing would darken the edges.
    fg = np.zeros((64, 64, 3), np.float32)
    alpha = np.zeros((64, 64), np.float32)
    fg[16:48, 16:48], alpha[16:48, 16:48] = (0.9, 0.1, 0.1), 1.0
    out_fg, out_a = synth.resize_rgba(fg, alpha, 23, 23)
    edge = (out_a > 0.05) & (out_a < 0.95)
    assert edge.any()
    assert np.abs(out_fg[edge] - (0.9, 0.1, 0.1)).max() < 0.02


def test_place_logo_fits_canvas():
    rng = np.random.default_rng(0)
    fg = np.ones((100, 300, 3), np.float32)
    alpha = np.ones((100, 300), np.float32)
    for _ in range(20):
        out_fg, out_a = synth.place_logo(rng, fg, alpha, 256, 192)
        assert out_a.shape == (192, 256) and out_fg.shape == (192, 256, 3)
        assert 0 < out_a.mean() < 1


def test_bg_inside_uses_a_logo_colour_and_keeps_it_opaque(logo_dir):
    fg, alpha = synth.load_logo(next(logo_dir.glob("*.png")))
    for seed in range(5):
        s = synth.make_real_sample(np.random.default_rng(seed), "bg_inside", fg, alpha, (256, 256))
        assert s.meta["category"] == "bg_inside"  # two-colour logo: no fallback to flat
        bg_pixel = s.image[s.alpha < 0.01].astype(np.float32).mean(axis=0) / 255
        logo_colours = to_lab(np.array([RED, WHITE], np.float32) / 255)
        assert np.linalg.norm(logo_colours - to_lab(bg_pixel), axis=1).min() < 6
        # The logo stays fully opaque in the ground truth, background-coloured parts included
        assert s.alpha.max() == pytest.approx(1.0, abs=1e-3)
        assert ((s.alpha > 0.99) & (np.abs(s.image / 255 - bg_pixel).max(-1) < 0.03)).any()


def test_one_colour_logo_falls_back_from_bg_inside():
    fg = np.full((50, 50, 3), 0.2, np.float32)
    alpha = np.ones((50, 50), np.float32)
    s = synth.make_real_sample(np.random.default_rng(0), "bg_inside", fg, alpha, (128, 128))
    assert s.meta["category"] == "flat"


def test_dataset_items(logo_dir):
    ds = LogoMattingDataset([logo_dir], size=128, length=16, deterministic=True)
    item = ds[3]
    assert item["image"].shape == (3, 128, 128) and item["image"].dtype == torch.float32
    assert item["alpha"].shape == (1, 128, 128) and item["fg"].shape == (3, 128, 128)
    for t in item.values():
        assert 0 <= t.min() and t.max() <= 1
    assert torch.equal(ds[3]["alpha"], item["alpha"])  # deterministic mode repeats


def test_photo_backgrounds_are_used_and_split(tmp_path, logo_dir):
    photos = tmp_path / "photos"
    photos.mkdir()
    rng = np.random.default_rng(0)
    for i in range(30):
        noise = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
        Image.fromarray(noise).save(photos / f"photo_{i:02d}.jpg")
    train = LogoMattingDataset([logo_dir], split="train", bg_dirs=[photos], size=96)
    val = LogoMattingDataset([logo_dir], split="val", bg_dirs=[photos], size=96)
    assert train.bg_images and val.bg_images
    assert not set(train.bg_images) & set(val.bg_images)

    fg, alpha = synth.load_logo(next(logo_dir.glob("*.png")))
    busy = [
        synth.make_real_sample(np.random.default_rng(s), "textured", fg, alpha, (128, 128), train.bg_images)
        for s in range(10)
    ]
    # Random-noise photos are far busier than any procedural texture
    assert max(float(s.image[s.alpha < 0.01].std()) for s in busy) > 60


def test_fonts_are_used_when_given():
    fonts = sorted(Path("data/sources/fonts").glob("*.ttf"))[:3]
    if not fonts:
        pytest.skip("fonts not downloaded (scripts/fetch_google_fonts.py)")
    rng = np.random.default_rng(0)
    mask = synth._text_mask(rng, 400, 200, (10, 10, 390, 190), text="Logo", fonts=[str(f) for f in fonts])
    assert np.asarray(mask).max() == 255
    assert synth._font.cache_info().currsize > 0


def test_dataset_without_real_logos_is_procedural():
    ds = LogoMattingDataset([], size=96, length=4, deterministic=True)
    assert ds.real_ratio == 0
    assert ds.sample(0).meta["source"] == "procedural"


def test_unenclosed_bg_coloured_part_becomes_transparent():
    # Red square next to a white square, on white: the white square touches the open background,
    # so nothing in the image shows it exists.
    fg = np.zeros((40, 80, 3), np.float32)
    fg[:, :40], fg[:, 40:] = np.array(RED) / 255, np.array(WHITE) / 255
    alpha = np.zeros((60, 100), np.float32)
    canvas_fg = np.zeros((60, 100, 3), np.float32)
    alpha[10:50, 10:90], canvas_fg[10:50, 10:90] = 1.0, fg
    settled, enclosed = synth.settle_bg_coloured(canvas_fg, alpha, np.array(WHITE, np.float32) / 255)
    assert enclosed == 0
    assert settled[10:50, 50:90].max() == 0  # white square dropped
    assert settled[10:50, 10:50].min() == 1  # red square kept


def test_enclosed_bg_coloured_part_stays_opaque(logo_dir):
    fg, alpha = synth.load_logo(next(logo_dir.glob("*.png")))  # white bar inside a red disc
    settled, enclosed = synth.settle_bg_coloured(fg, alpha, np.array(WHITE, np.float32) / 255)
    assert enclosed > 0
    np.testing.assert_array_equal(settled, alpha)


def test_side_by_side_two_colour_logo_falls_back_from_bg_inside():
    # Two colours, but neither encloses the other: no valid bg_inside background exists.
    fg = np.zeros((50, 100, 3), np.float32)
    fg[:, :50], fg[:, 50:] = np.array(RED) / 255, np.array(WHITE) / 255
    alpha = np.ones((50, 100), np.float32)
    s = synth.make_real_sample(np.random.default_rng(0), "bg_inside", fg, alpha, (200, 120))
    assert s.meta["category"] == "flat"


def test_procedural_bg_inside_keeps_only_enclosed_text():
    for seed in range(6):
        s = synth.make_sample(np.random.default_rng(seed), "bg_inside", size=(256, 256))
        if s.meta["category"] != "bg_inside":
            continue
        bg = s.image[0, 0].astype(np.float32) / 255
        same = np.abs(s.image / 255 - bg).max(-1) < 0.03
        # Opaque background-coloured pixels exist (the text), and none of them touch the border
        assert (same & (s.alpha > 0.99)).any()
        border = np.concatenate([s.alpha[0], s.alpha[-1], s.alpha[:, 0], s.alpha[:, -1]])
        assert border.max() < 0.5


def test_logo_cache_is_capped(logo_dir):
    ds = LogoMattingDataset([logo_dir], size=96, length=200, cache_size=5)
    for i in range(60):
        ds.sample(i)
    assert 0 < len(ds._cache) <= 5


def test_small_items_are_padded_like_inference():
    rng = np.random.default_rng(0)
    for _ in range(200):
        w, h = small_size(rng, 512)
        assert 32 <= min(w, h) and max(w, h) <= 480
    ds = LogoMattingDataset([], size=128, length=16, small_ratio=1.0, deterministic=True)
    for i in range(16):
        s = ds.sample(i)
        assert s.image.shape == (128, 128, 3) and s.alpha.shape == (128, 128) and s.fg.shape == (128, 128, 3)
        assert "padded_from" in s.meta
        # Edge pixels repeated: the padded rows equal the first image row.
        w, h = map(int, s.meta["padded_from"].split("x"))
        top = (128 - h) // 2
        if top:
            assert (s.image[0] == s.image[top]).all() and (s.alpha[0] == s.alpha[top]).all()


def test_hard_cases_come_from_the_mined_list(tmp_path):
    from logo_matting.dataset import load_hard

    logos = [tmp_path / f"logo{i}.png" for i in range(4)]
    for i, p in enumerate(logos):
        img = Image.new("RGBA", (60, 40), (0, 0, 0, 0))
        ImageDraw.Draw(img).rectangle((10, 10, 50, 30), fill=(200, 20 * i, 30, 255))
        img.save(p)
    csv_path = tmp_path / "hard.csv"
    rows = ["logo,category,mae", "logo2.png,textured,90", "held_out.png,flat,80", "logo1.png,flat,40",
            "logo0.png,gradient,5", "logo3.png,flat,1"]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    hard = load_hard(csv_path, logos, top=0.5)
    assert hard == [(logos[2], "textured"), (logos[1], "flat")], "worst half, held-out logos left out"

    ds = LogoMattingDataset([], size=64, length=8, deterministic=True, hard_ratio=1.0)
    ds.logos, ds.hard = logos, hard
    for i in range(8):
        s = ds.sample(i)
        assert s.meta["hard"] and s.meta["logo"] in {"logo2.png", "logo1.png"}
