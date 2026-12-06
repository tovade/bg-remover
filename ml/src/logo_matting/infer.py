"""Run a trained PyTorch model on one image (numpy in, numpy out)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class Predictor:
    """Wraps a MattingNet for single images.

    Images larger than ``max_side`` are downscaled for the network; the outputs are scaled back to the
    input size (bilinear). Phase 4 replaces this with guided upsampling for big images.
    """

    def __init__(self, model: torch.nn.Module, device: str | torch.device | None = None, max_side: int = 1024,
                 amp: bool = True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval().to(memory_format=torch.channels_last)
        self.max_side = max_side
        self.amp = amp and self.device.type == "cuda"

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)).permute(2, 0, 1)[None].to(self.device)
        scale = min(1.0, self.max_side / max(h, w))
        if scale < 1:
            x = F.interpolate(x, size=(round(h * scale), round(w * scale)), mode="area")
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            out = self.model(x).float()
        if scale < 1:
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False).clamp_(0, 1)
        out = out[0].cpu().numpy()
        return out[0], out[1:].transpose(1, 2, 0)


def load_predictor(path, **kwargs) -> Predictor:
    from .model import load_checkpoint

    return Predictor(load_checkpoint(path), **kwargs)
