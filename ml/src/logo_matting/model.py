"""The matting network: image → alpha + foreground colour.

Contract (also what the ONNX export and the app implement):
    input   (N, 3, H, W) float32 RGB in [0, 1], any H and W (padded to a multiple of 32 inside)
    output  (N, 4, H, W) float32 in [0, 1]: channel 0 = alpha, channels 1–3 = foreground RGB

ImageNet normalisation and padding happen inside the model, so callers never need to know about them.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ModelConfig:
    encoder: str = "tu-regnety_016"
    decoder_channels: list[int] = field(default_factory=lambda: [256, 128, 64, 32, 16])
    pretrained: bool = True
    head_channels: int = 32
    max_params_m: float = 15.0  # hard budget: building a bigger model is an error


class MattingNet(nn.Module):
    """smp U-Net on a timm encoder, plus a small full-resolution head that sees the raw image.

    The U-Net's highest skip connection is at 1/2 resolution; the head concatenates the input
    pixels back in so thin strokes and 1-px edges are decided with full-resolution evidence.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.cfg = cfg
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.unet = smp.Unet(
                cfg.encoder,
                encoder_weights="imagenet" if cfg.pretrained else None,
                decoder_channels=list(cfg.decoder_channels),
                classes=cfg.head_channels,
            )
        c = cfg.head_channels
        self.head = nn.Sequential(
            nn.Conv2d(c + 3, c, 3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, 4, 1),
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        n = count_params(self) / 1e6
        if n > cfg.max_params_m:
            raise ValueError(f"{cfg.encoder}: {n:.1f} M parameters is over the {cfg.max_params_m} M budget")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        # Always pad (by 0 when already a multiple of 32): no branch on the size, so the ONNX export
        # keeps H and W dynamic.
        x = F.pad(x, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")
        feats = self.unet((x - self.mean) / self.std)
        out = torch.sigmoid(self.head(torch.cat([feats, x], dim=1)))
        return out[..., :h, :w]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(cfg: ModelConfig | dict) -> MattingNet:
    if isinstance(cfg, dict):
        cfg = ModelConfig(**cfg)
    return MattingNet(cfg)


def load_checkpoint(path, device: str | torch.device = "cpu") -> MattingNet:
    """Load a trained model (EMA weights) saved by scripts/train.py."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["model_cfg"], pretrained=False)
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
