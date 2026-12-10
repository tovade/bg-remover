"""Export a trained model to ONNX for the app: fp32, fp16 (GPU) and int8 (CPU), plus golden test images.

    uv run python scripts/export_onnx.py --run runs/train/regnety016_unet --version 0.1.0

Writes to ../models/ (the folder the app bundles):
    logo_matting.onnx        fp32, the reference. Dynamic H and W.
    logo_matting_fp16.onnx   fp16 weights and maths, fp32 in/out: for GPUs (DirectML).
    logo_matting_int8.onnx   static int8 (QDQ), calibrated on generated images from training logos: for CPUs.
    manifest.json            version, source run, sha256 per file, parity numbers.
    golden/                  test images with the fp32 model's exact output (see MODEL_SPEC.md).

Fails if the fp32 file differs from PyTorch by more than 1e-3 anywhere. Swapping in a new model later
means re-running this script with the new run folder and a new --version; the app needs no changes as
long as the contract in MODEL_SPEC.md holds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch

from logo_matting import io
from logo_matting.dataset import (
    DEFAULT_BG_DIRS,
    DEFAULT_FONT_DIRS,
    DEFAULT_LOGO_DIRS,
    LogoMattingDataset,
)
from logo_matting.evalset import load_manifest
from logo_matting.model import count_params, load_checkpoint
from logo_matting.onnx_infer import DEFAULT_MAX_SIDE, DEFAULT_MIN_SIDE, OnnxPredictor

CONTRACT = "logo-matting/1"  # bump only if the input/output meaning in MODEL_SPEC.md changes
OPSET = 18
PARITY_TOL = 1e-3
PARITY_SIZES = [(512, 512), (333, 517), (64, 1000), (1024, 768), (37, 41)]
GOLDEN_PER_CATEGORY = 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        return rev + ("+dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def set_metadata(path: Path, meta: dict[str, str]) -> None:
    """Store metadata in the file, so the app can show/check which model it runs (weights stay inline)."""
    m = onnx.load(str(path))
    del m.metadata_props[:]
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=str(v))
    onnx.save(m, str(path))


def export_fp32(model: torch.nn.Module, path: Path) -> None:
    x = torch.rand(1, 3, 320, 480)
    h = torch.export.Dim("height", min=8, max=8192)
    w = torch.export.Dim("width", min=8, max=8192)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prog = torch.onnx.export(model, (x,), dynamo=True, opset_version=OPSET, input_names=["image"],
                                 output_names=["matte"], dynamic_shapes={"x": {2: h, 3: w}}, verbose=False)
    # One self-contained file (the default writes weights to a separate .data file).
    prog.save(str(path), external_data=False)


def check_parity(model: torch.nn.Module, path: Path) -> dict[str, float]:
    sess = OnnxPredictor(path)
    rng = np.random.default_rng(0)
    worst = {}
    for h, w in PARITY_SIZES:
        x = rng.random((1, 3, h, w), dtype=np.float32)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        out = sess.run_raw(x)
        if out.shape != ref.shape:
            raise SystemExit(f"Parity: shape {out.shape} vs PyTorch {ref.shape} at {h}x{w}")
        worst[f"{h}x{w}"] = float(np.abs(out - ref).max())
    if max(worst.values()) > PARITY_TOL:
        raise SystemExit(f"Parity failed (max diff over {PARITY_TOL}): {worst}")
    return worst


def export_fp16(src: Path, dst: Path) -> None:
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    onnx.save(m, str(dst))


class Calibration:
    """Feeds generated images from training logos (never the eval sets) to the int8 calibrator.

    ``__len__`` and ``set_range`` let ONNX Runtime calibrate a few images at a time: it keeps the output
    of every layer for the images in one chunk, ~0.9 GB per 512² image, so all 64 at once needs ~60 GB.
    """

    def __init__(self, n: int, size: int, input_name: str = "image"):
        self.ds = LogoMattingDataset(DEFAULT_LOGO_DIRS, split="train", size=size, length=n, deterministic=True,
                                     seed=11, bg_dirs=DEFAULT_BG_DIRS, font_dirs=DEFAULT_FONT_DIRS)
        self.n, self.input_name = n, input_name
        self.set_range(0, n)

    def __len__(self) -> int:
        return self.n

    def set_range(self, start_index: int, end_index: int) -> None:
        self.items = iter(range(start_index, min(end_index, self.n)))

    def get_next(self):
        i = next(self.items, None)
        return None if i is None else {self.input_name: self.ds[i]["image"][None].numpy()}


def export_int8(src: Path, dst: Path, n_calib: int, calib_size: int, tmp: Path, chunk: int = 2) -> None:
    """Static int8. Percentile calibration (99.99 %): MinMax let rare extreme activations stretch the
    8-bit ranges, which doubled the error (low-contrast logos lost their edges)."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = tmp / "pre.onnx"
    # Symbolic shape inference gives up on the size-dependent padding; ONNX shape inference is enough here.
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    n_calib -= n_calib % chunk  # ONNX Runtime wants whole chunks
    quantize_static(str(pre), str(dst), Calibration(n_calib, calib_size), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile,
                    # "StridedMinMax" is a misnomer: the chunking works for every calibration method.
                    extra_options={"CalibPercentile": 99.99, "CalibStridedMinMax": chunk})


def compare(a: Path, b: Path, images: list[np.ndarray]) -> dict[str, float]:
    """Mean / max |difference| in alpha between two ONNX files (alpha × 1000, like MAE in the reports)."""
    pa, pb = OnnxPredictor(a), OnnxPredictor(b)
    diffs = [np.abs(pa(im)[0] - pb(im)[0]) for im in images]
    return {"alpha_mean_x1000": float(np.mean([d.mean() for d in diffs]) * 1000),
            "alpha_max": float(max(d.max() for d in diffs))}


def save_png(path: Path, x: np.ndarray, bits: int) -> None:
    """[0, 1] float → 8- or 16-bit PNG (grey, or RGB: OpenCV wants BGR)."""
    top, dtype = (65535, np.uint16) if bits == 16 else (255, np.uint8)
    u = np.clip(np.rint(x * top), 0, top).astype(dtype)
    if u.ndim == 3:
        u = u[..., ::-1]
    cv2.imwrite(str(path), u)


def make_goldens(onnx_path: Path, eval_set: Path, out: Path) -> list[dict]:
    """A few eval images (one per category, plus one big enough to need resizing) with the fp32 model's
    output. The app's tests run the same files through its own pre/post-processing and compare."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pred = OnnxPredictor(onnx_path)
    by_cat: dict[str, list] = {}
    for it in sorted(load_manifest(eval_set), key=lambda it: it.id):
        by_cat.setdefault(it.category, []).append(it)

    def shape(it) -> tuple[int, int]:
        return cv2.imread(str(it.image)).shape[:2]

    cases = []
    for cat, items in sorted(by_cat.items()):
        # Small (keeps the repo small) and not a multiple of 32, so the padding inside the model runs.
        pick = [it for it in items if max(shape(it)) <= 512 and any(s % 32 for s in shape(it))] or items
        cases += [(cat, it, 1.0) for it in pick[:GOLDEN_PER_CATEGORY]]
    # One over max_side, so the app's resize path runs: a flat-background logo (compresses well) scaled
    # up to a long side of 1280.
    big = by_cat["flat"][1]
    cases.append(("resized", big, 1280 / max(shape(big))))

    entries = []
    for name, it, scale in cases:
        rgb8 = cv2.cvtColor(cv2.imread(str(it.image)), cv2.COLOR_BGR2RGB)
        if scale != 1.0:
            rgb8 = cv2.resize(rgb8, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR))
        alpha, fg = pred(rgb8.astype(np.float32) / 255)
        # Alpha in 16 bits (it is what the tests are about); colours in 8 bits, which keeps the repo small
        # and rounds by at most 0.002, well inside the tolerance.
        save_png(out / f"{name}.alpha.png", alpha, 16)
        save_png(out / f"{name}.fg.png", fg, 8)
        resized = max(rgb8.shape[:2]) > DEFAULT_MAX_SIDE
        entries.append({"name": name, "source_item": it.id, "height": rgb8.shape[0], "width": rgb8.shape[1],
                        "resized": resized,
                        # Same maths, other runtime: float noise only. The resize path also depends on the
                        # resize implementation, so it gets a looser bound.
                        "tolerance": {"max_abs": 0.25, "mean_abs": 0.01} if resized
                        else {"max_abs": 0.01, "mean_abs": 0.001}})
    return entries


def write_goldens(fp32: Path, args) -> int:
    goldens = make_goldens(fp32, args.eval_set, args.out / "golden")
    (args.out / "golden" / "golden.json").write_text(json.dumps(
        {"model_version": args.version, "model_sha256": sha256(fp32), "max_side": DEFAULT_MAX_SIDE,
         "min_side": DEFAULT_MIN_SIDE,
         "note": "Expected output of the fp32 model on the CPU. Regenerated by scripts/export_onnx.py.",
         "cases": goldens}, indent=1), encoding="utf-8")
    return len(goldens)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("runs/train/regnety016_unet"))
    ap.add_argument("--out", type=Path, default=Path("../models"))
    ap.add_argument("--name", default="logo_matting")
    ap.add_argument("--version", required=True, help="model version the app shows, e.g. 0.1.0")
    ap.add_argument("--eval-set", type=Path, default=Path("data/eval/real_composite_v2"),
                    help="source of the golden images and the int8/fp32 comparison")
    ap.add_argument("--calib-items", type=int, default=64)
    ap.add_argument("--calib-size", type=int, default=512)
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--goldens-only", action="store_true", help="only regenerate golden/ from the existing fp32 file")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.goldens_only:
        n = write_goldens(args.out / f"{args.name}.onnx", args)
        print(f"{n} golden images in {args.out / 'golden'}")
        return

    ckpt_path = args.run / "model.pt" if args.run.is_dir() else args.run
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = load_checkpoint(ckpt_path)
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / ".tmp"
    tmp.mkdir(exist_ok=True)

    fp32 = args.out / f"{args.name}.onnx"
    fp16 = args.out / f"{args.name}_fp16.onnx"
    int8 = args.out / f"{args.name}_int8.onnx"
    meta = {
        "model_version": args.version,
        "contract": CONTRACT,
        "source_run": ckpt_path.parent.name,
        "train_step": ckpt.get("step", "?"),
        "encoder": model.cfg.encoder,
        "params": count_params(model),
        "git": git_rev(),
        "exported": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_side": DEFAULT_MAX_SIDE,
        "min_side": DEFAULT_MIN_SIDE,
    }

    t0 = time.perf_counter()
    print(f"Exporting {ckpt_path} ({meta['params'] / 1e6:.1f} M, step {meta['train_step']}) …", flush=True)
    export_fp32(model, fp32)
    parity = check_parity(model, fp32)
    print(f"  fp32 parity vs PyTorch, max |diff|: {max(parity.values()):.2e}", flush=True)

    export_fp16(fp32, fp16)
    print("  fp16 written (checked on the GPU by the app's benchmark: ORT's CPU runtime has no fp16 kernels)")

    # 6 per category: an unstratified sample is mostly easy images and hid the first int8 problem.
    by_cat: dict[str, list] = {}
    for it in load_manifest(args.eval_set):
        by_cat.setdefault(it.category, []).append(it)
    sample = [io.load_rgb(it.image) for items in by_cat.values() for it in items[::7][:6]]
    variants = {"fp32": fp32, "fp16": fp16}
    quality = {}
    if not args.skip_int8:
        print(f"  int8: calibrating on {args.calib_items} generated images …", flush=True)
        export_int8(fp32, int8, args.calib_items, args.calib_size, tmp)
        quality["int8_vs_fp32"] = compare(fp32, int8, sample)
        print(f"  int8 vs fp32 on {len(sample)} eval images: alpha MAE {quality['int8_vs_fp32']['alpha_mean_x1000']:.2f}"
              f" (×1000), max {quality['int8_vs_fp32']['alpha_max']:.2f}", flush=True)
        variants["int8"] = int8

    for precision, path in variants.items():
        set_metadata(path, {**meta, "precision": precision})

    n_goldens = write_goldens(fp32, args)
    shutil.rmtree(tmp, ignore_errors=True)

    manifest = {
        **meta,
        "files": {p: {"file": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)} for p, f in variants.items()},
        "parity_fp32_vs_pytorch_max_abs": parity,
        "quality": quality,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for p, f in variants.items():
        print(f"  {p}: {f} ({f.stat().st_size / 1e6:.1f} MB)")
    print(f"  {n_goldens} golden images in {args.out / 'golden'}")
    print(f"Done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
