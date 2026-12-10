"""Train a matting model from a config.

    uv run python scripts/train.py --config configs/regnety016_unet.yaml
    uv run python scripts/train.py --config configs/regnety016_unet.yaml --resume      # continue a run
    uv run python scripts/train.py --config configs/regnety016_unet.yaml --smoke       # 60-step check

Writes to runs/train/<name>/: config.yaml (as run), git.txt, TensorBoard logs, last.pt (for --resume)
and model.pt (EMA weights: the model to evaluate and export).

Validation every ``val_every`` steps, on two fixed sets of generated images: one from training logos,
one from held-out logos. A widening gap between the two means the model is memorising logos.
"""

from __future__ import annotations

import argparse
import copy
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from logo_matting.dataset import (
    DEFAULT_BG_DIRS,
    DEFAULT_FONT_DIRS,
    DEFAULT_LOGO_DIRS,
    LogoMattingDataset,
)
from logo_matting.losses import matting_loss
from logo_matting.model import build_model, count_params

DEFAULTS = {
    "name": None,
    "model": {},
    "data": {"size": 512, "real_ratio": 0.6, "logo_dirs": list(DEFAULT_LOGO_DIRS),
             "bg_dirs": list(DEFAULT_BG_DIRS), "font_dirs": list(DEFAULT_FONT_DIRS),
             # Bad-result reports from the app, imported by scripts/import_reports.py (skipped if empty).
             "report_dir": "data/reports/train", "report_ratio": 0.1, "painted_weight": 4.0,
             # Small, tightly cropped images padded to 512 like inference pads them (dataset.pad_to).
             "small_ratio": 0.0,
             # Hard cases mined by scripts/mine_hard.py: the worst hard_top of (logo, category) pairs.
             "hard_list": None, "hard_ratio": 0.0, "hard_top": 0.25},
    "train": {"steps": 40_000, "batch_size": 8, "lr": 4e-4, "weight_decay": 1e-4, "warmup": 1000,
              "ema": 0.999, "grad_clip": 1.0, "workers": 8, "val_every": 2000, "val_items": 128,
              "log_every": 50, "seed": 0},
    "loss": {},
}


def load_config(path: Path) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for k, v in user.items():
        if isinstance(v, dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    cfg["name"] = cfg["name"] or path.stem
    return cfg


class EMA:
    """Exponential moving average of all weights and buffers (BatchNorm statistics included)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        d = min(self.decay, (1 + step) / (10 + step))  # warm up: early weights are not worth keeping
        ema_sd, sd = self.model.state_dict(), model.state_dict()
        floats = [k for k, v in ema_sd.items() if v.dtype.is_floating_point]
        torch._foreach_lerp_([ema_sd[k] for k in floats], [sd[k] for k in floats], 1 - d)
        for k, v in ema_sd.items():
            if not v.dtype.is_floating_point:
                v.copy_(sd[k])


def lr_lambda(warmup: int, steps: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


def param_groups(model: torch.nn.Module, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def validate(model, loader, device, loss_weights) -> dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "mae": 0.0, "iou": 0.0}
    n = 0
    for batch in loader:
        img = batch["image"].to(device).contiguous(memory_format=torch.channels_last)
        gt_a, gt_fg = batch["alpha"].to(device), batch["fg"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img)
        loss, _ = matting_loss(out, gt_a, gt_fg, loss_weights)
        a = out[:, :1].float()
        b = len(img)
        sums["loss"] += float(loss) * b
        sums["mae"] += float((a - gt_a).abs().mean(dim=(1, 2, 3)).sum()) * 1000
        p, g = a >= 0.5, gt_a >= 0.5
        inter = (p & g).sum(dim=(1, 2, 3)).float()
        union = (p | g).sum(dim=(1, 2, 3)).float()
        sums["iou"] += float(torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)).sum())
        n += b
    return {k: v / n for k, v in sums.items()}


def git_info() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        return rev.strip() + (" (uncommitted changes)" if dirty.strip() else "") + "\n"
    except (OSError, subprocess.CalledProcessError):
        return "unknown\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/train"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="60 steps, tiny validation: checks the pipeline")
    ap.add_argument("--steps", type=int, help="override train.steps")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tc, dc = cfg["train"], cfg["data"]
    if args.steps:
        tc["steps"] = args.steps
    if args.smoke:
        cfg["name"] += "_smoke"
        tc.update(steps=60, val_every=30, val_items=16, log_every=10, warmup=10)
    run_dir = args.out / cfg["name"]
    if run_dir.exists() and not args.resume and not args.smoke:
        raise SystemExit(f"{run_dir} exists: pass --resume to continue it, or change the name.")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(cfg["model"]).to(device).to(memory_format=torch.channels_last)
    n_params = count_params(model)
    print(f"{cfg['name']}: {model.cfg.encoder}, {n_params / 1e6:.2f} M parameters")
    ema = EMA(model, tc["ema"])
    opt = torch.optim.AdamW(param_groups(model, tc["weight_decay"]), lr=tc["lr"], betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(tc["warmup"], tc["steps"]))

    start = 0
    last = run_dir / "last.pt"
    if args.resume and last.is_file():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start = ck["step"]
        print(f"Resumed at step {start}")

    cfg["model"] = {**vars(model.cfg), "decoder_channels": list(model.cfg.decoder_channels)}
    cfg["params"] = n_params
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "git.txt").write_text(git_info(), encoding="utf-8")

    common = {"size": dc["size"], "bg_dirs": dc["bg_dirs"], "font_dirs": dc["font_dirs"],
              "real_ratio": dc["real_ratio"]}
    train_ds = LogoMattingDataset(dc["logo_dirs"], split="train", length=(tc["steps"] - start) * tc["batch_size"],
                                  report_dir=dc["report_dir"], report_ratio=dc["report_ratio"],
                                  painted_weight=dc["painted_weight"], small_ratio=dc["small_ratio"],
                                  hard_list=dc["hard_list"], hard_ratio=dc["hard_ratio"], hard_top=dc["hard_top"],
                                  **common)
    if train_ds.hard:
        print(f"Hard cases: {len(train_ds.hard)} (logo, category) pairs from {dc['hard_list']}, "
              f"{dc['hard_ratio']:.0%} of items")
    n_reports = len(train_ds.reports) if train_ds.reports is not None else 0
    print(f"Data: {len(train_ds.logos)} training logos, {len(train_ds.bg_images)} photos, {len(train_ds.fonts)} fonts, "
          f"{n_reports} reported images ({dc['report_ratio']:.0%} of items)" if n_reports else
          f"Data: {len(train_ds.logos)} training logos, {len(train_ds.bg_images)} photos, {len(train_ds.fonts)} fonts")
    loader = DataLoader(train_ds, batch_size=tc["batch_size"], num_workers=tc["workers"], pin_memory=True,
                        persistent_workers=tc["workers"] > 0, prefetch_factor=4 if tc["workers"] else None,
                        drop_last=True)
    # Fixed validation images: training logos vs held-out logos, same generator settings.
    val_loaders = {
        split: DataLoader(
            LogoMattingDataset(dc["logo_dirs"], split=split, length=tc["val_items"], deterministic=True,
                               seed=7, **common),
            batch_size=16, num_workers=min(4, tc["workers"]), persistent_workers=tc["workers"] > 0)
        for split in ("train", "val")
    }

    writer = SummaryWriter(run_dir / "tb", purge_step=start or None)
    model.train()
    step = start
    t_log, data_wait, running = time.perf_counter(), 0.0, {}
    t_data = time.perf_counter()
    for batch in loader:
        data_wait += time.perf_counter() - t_data
        img = batch["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        gt_a = batch["alpha"].to(device, non_blocking=True)
        gt_fg = batch["fg"].to(device, non_blocking=True)
        pw = batch["weight"].to(device, non_blocking=True) if "weight" in batch else None
        fg_valid = batch["fg_valid"].to(device, non_blocking=True) if "fg_valid" in batch else None

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img)
        loss, parts = matting_loss(out, gt_a, gt_fg, cfg["loss"], pixel_weight=pw, fg_valid=fg_valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        sched.step()
        ema.update(model, step)
        step += 1

        for k, v in {"total": loss.detach(), **parts}.items():
            running[k] = running.get(k, 0) + v
        if step % tc["log_every"] == 0:
            dt = time.perf_counter() - t_log
            n = tc["log_every"]
            vals = {k: float(v) / n for k, v in running.items()}
            for k, v in vals.items():
                writer.add_scalar(f"loss/{k}", v, step)
            writer.add_scalar("lr", sched.get_last_lr()[0], step)
            writer.add_scalar("perf/step_ms", dt / n * 1000, step)
            writer.add_scalar("perf/data_wait_ms", data_wait / n * 1000, step)
            eta = (tc["steps"] - step) * dt / n / 3600
            print(f"step {step:6d}/{tc['steps']}  loss {vals['total']:.4f}  {dt / n * 1000:.0f} ms/step "
                  f"(data wait {data_wait / n * 1000:.0f})  ETA {eta:.1f} h", flush=True)
            t_log, data_wait, running = time.perf_counter(), 0.0, {}

        if step % tc["val_every"] == 0 or step == tc["steps"]:
            t0 = time.perf_counter()
            res = {split: validate(ema.model, vl, device, cfg["loss"]) for split, vl in val_loaders.items()}
            for split, r in res.items():
                for k, v in r.items():
                    writer.add_scalar(f"val_{split}_logos/{k}", v, step)
            gap = res["val"]["mae"] - res["train"]["mae"]
            writer.add_scalar("val_gap/mae", gap, step)
            print(f"  val @ {step}: train logos MAE {res['train']['mae']:.1f} IoU {res['train']['iou']:.3f} | "
                  f"held-out logos MAE {res['val']['mae']:.1f} IoU {res['val']['iou']:.3f} | gap {gap:+.1f}"
                  f"  ({time.perf_counter() - t0:.0f} s)", flush=True)
            torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, last)
            torch.save({"model": ema.model.state_dict(), "model_cfg": cfg["model"], "step": step,
                        "val": res}, run_dir / "model.pt")
            model.train()
            t_log = time.perf_counter()
        if step >= tc["steps"]:
            break
        t_data = time.perf_counter()

    writer.close()
    print(f"Done: {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
