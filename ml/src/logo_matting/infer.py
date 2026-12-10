"""Run a trained PyTorch model on one image (numpy in, numpy out)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .onnx_infer import DEFAULT_MIN_SIDE, centre_pad


class Predictor:
    """Wraps a MattingNet for single images.

    Images larger than ``max_side`` are downscaled for the network; the outputs are scaled back to the
    input size (bilinear). Sides shorter than ``min_side`` are padded up to it, centred, edge pixels
    repeated (``centre_pad``): the model is trained on 512² crops and can drop small, tightly cropped logos
    whole without it (``docs/RESULTS.md``, "Small images").
    """

    def __init__(self, model: torch.nn.Module, device: str | torch.device | None = None, max_side: int = 1024,
                 amp: bool = True, pad_multiple: int = 0, pad_canvas: int = 0, min_side: int = DEFAULT_MIN_SIDE):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval().to(memory_format=torch.channels_last)
        self.max_side = max_side
        self.amp = amp and self.device.type == "cuda"
        self.pad_multiple, self.pad_canvas = pad_multiple, pad_canvas
        self.min_side = min_side

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)).permute(2, 0, 1)[None].to(self.device)
        scale = min(1.0, self.max_side / max(h, w))
        if scale < 1:
            x = F.interpolate(x, size=(round(h * scale), round(w * scale)), mode="area")
        th, tw = x.shape[-2:]
        top, bottom, left, right = centre_pad(th, tw, self.min_side)
        if top or bottom or left or right:
            x = F.pad(x, (left, right, top, bottom), mode="replicate")
        ch, cw = x.shape[-2:]
        ph, pw = padded_size(ch, cw, self.pad_multiple, self.pad_canvas)
        if (ph, pw) != (ch, cw):
            x = F.pad(x, (0, pw - cw, 0, ph - ch), mode="replicate")
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            out = self.model(x).float()[..., top : top + th, left : left + tw]
        if scale < 1:
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False).clamp_(0, 1)
        out = out[0].cpu().numpy()
        return out[0], out[1:].transpose(1, 2, 0)


def padded_size(h: int, w: int, multiple: int = 0, canvas: int = 0) -> tuple[int, int]:
    """The size an (h, w) network input is padded to (bottom/right, edge pixels repeated), so that runtimes
    which are only fast at a fixed input size (DirectML with fp16) see few different sizes:
    ``multiple``: round each side up to it; ``canvas``: one fixed canvas, ``canvas`` × ``canvas``."""
    if canvas:
        return max(h, canvas), max(w, canvas)
    if multiple:
        return -(-h // multiple) * multiple, -(-w // multiple) * multiple
    return h, w


def load_predictor(path, **kwargs) -> Predictor:
    from .model import load_checkpoint

    return Predictor(load_checkpoint(path), **kwargs)
