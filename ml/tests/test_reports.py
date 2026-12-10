"""Bad-result reports: import into test/train sets, dataset items, weighted loss."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from logo_matting.dataset import LogoMattingDataset
from logo_matting.evalset import load_manifest
from logo_matting.losses import matting_loss
from logo_matting.reports import FORMAT, ReportItems, find_reports, import_reports, load_matte


def write16(path, a):
    Image.fromarray((np.clip(a, 0, 1) * 65535).round().astype(np.uint16)).save(path)


def make_report(root, rid, corrected=True, strokes=True):
    d = root / rid
    d.mkdir(parents=True)
    h, w = 60, 90
    img = np.full((h, w, 3), 255, np.uint8)
    img[15:45, 20:70] = (200, 30, 30)
    Image.fromarray(img).save(d / "input.png")
    model = np.zeros((h, w), np.float32)
    model[15:45, 20:50] = 1  # the model dropped the right part of the logo
    write16(d / "model_alpha.png", model)
    if corrected:
        fixed = model.copy()
        fixed[15:45, 50:70] = 1
        write16(d / "corrected_alpha.png", fixed)
    if strokes:
        painted = np.zeros((h, w), np.uint8)
        painted[15:45, 50:70] = 255
        Image.fromarray(painted).save(d / "painted.png")
    meta = {"format": FORMAT, "name": f"{rid}.png", "reason": "logo_removed", "note": "a, b",
            "model": {"version": "0.1.0"}, "strokes": int(strokes), "corrected": corrected}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture
def reports(tmp_path):
    root = tmp_path / "reports"
    for i in range(12):
        make_report(root, f"{i:016x}")
    make_report(root, "uncorrected00000", corrected=False, strokes=False)
    (root / "not-a-report").mkdir()
    return root


def test_load_matte_reads_16_bit(tmp_path):
    a = np.linspace(0, 1, 50, dtype=np.float32).reshape(5, 10)
    write16(tmp_path / "a.png", a)
    assert np.abs(load_matte(tmp_path / "a.png") - a).max() < 1e-4


def test_import_splits_and_skips_uncorrected(reports, tmp_path):
    test_out, train_out = tmp_path / "eval", tmp_path / "train"
    s = import_reports(reports, test_out, train_out)
    assert s["reports"] == 13 and s["uncorrected"] == ["uncorrected00000"]
    assert s["test"] + s["train"] == 12 and s["test"] > 0 and s["train"] > 0
    test_ids = {i.id for i in load_manifest(test_out)}
    train_ids = {i.id for i in load_manifest(train_out)}
    assert not test_ids & train_ids
    # The split is by name: the same on every import.
    assert {r.id for r in find_reports(reports) if r.split == "test" and r.corrected} == test_ids
    item = load_manifest(test_out)[0]
    assert item.category == "logo_removed" and item.fg is None
    alpha = load_matte(item.alpha)
    assert alpha[30, 60] == 1.0, "the corrected alpha, not the model's"
    # Model MAE on its own reported failures: 600 wrong pixels of 5400.
    assert s["model_mae_test"] == pytest.approx(600 / 5400 * 1000, rel=0.01)

    # Re-import rebuilds rather than appends.
    import_reports(reports, test_out, train_out)
    assert len(load_manifest(test_out)) == s["test"]


def test_report_items_and_weighted_loss(reports, tmp_path):
    import_reports(reports, tmp_path / "eval", tmp_path / "train")
    items = ReportItems(tmp_path / "train", size=64, painted_weight=4.0)
    r = items.sample(np.random.default_rng(0))
    assert r["image"].shape == (64, 64, 3) and r["image"].dtype == np.uint8
    assert r["alpha"].shape == r["weight"].shape == (64, 64)
    assert r["weight"].min() >= 1.0 and r["weight"].max() == pytest.approx(5.0, abs=0.05)

    ds = LogoMattingDataset([], size=64, length=8, report_dir=tmp_path / "train", report_ratio=0.5,
                            deterministic=True)
    kinds = {float(ds[i]["fg_valid"]) for i in range(8)}
    assert kinds == {0.0, 1.0}, "a mix of reported and generated items"
    batch = torch.utils.data.default_collate([ds[i] for i in range(8)])
    out = torch.rand(8, 4, 64, 64)
    loss, _ = matting_loss(out, batch["alpha"], batch["fg"], pixel_weight=batch["weight"],
                               fg_valid=batch["fg_valid"])
    assert torch.isfinite(loss)

    # Uniform weights and all-valid items give exactly the plain loss.
    plain, _ = matting_loss(out, batch["alpha"], batch["fg"])
    same, _ = matting_loss(out, batch["alpha"], batch["fg"], pixel_weight=torch.ones_like(batch["alpha"]),
                           fg_valid=torch.ones(8))
    assert torch.allclose(plain, same, atol=1e-5)


def test_no_reports_leaves_items_unchanged(tmp_path):
    ds = LogoMattingDataset([], size=64, length=2, report_dir=tmp_path / "missing", report_ratio=0.5)
    assert ds.reports is None
    assert set(ds[0]) == {"image", "alpha", "fg"}
