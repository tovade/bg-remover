"""Run an exported ONNX model on one image: the reference for what the app does.

Pre- and post-processing here follow ``models/MODEL_SPEC.md``. The app's Rust code must match it:
    1. RGB float32 in [0, 1] (8-bit values / 255, no colour management), HWC → NCHW.
    2. If the long side is over ``max_side``: downscale with an area (box) filter so it fits.
    3. If a side is under ``min_side`` (512): pad it up to that, centred, repeating the edge pixels.
    4. Run the model. Output (1, 4, h, w): alpha, then foreground RGB, all in [0, 1]. Crop the padding off.
    5. If downscaled: upscale all 4 channels bilinearly (half-pixel centres) to the input size.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DEFAULT_MAX_SIDE = 1024
# Shortest side the network sees. Smaller inputs are padded up to it (``centre_pad``).
DEFAULT_MIN_SIDE = 512


def centre_pad(h: int, w: int, min_side: int) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) padding that grows an (h, w) network input to at least ``min_side`` on
    each side, centred (edge pixels repeated). All zero when ``min_side`` is 0 or the input is big enough."""
    py, px = max(0, min_side - h), max(0, min_side - w)
    return py // 2, py - py // 2, px // 2, px - px // 2


def fit_size(h: int, w: int, max_side: int) -> tuple[int, int]:
    """The size the network runs at: the input size, or scaled down so the long side is max_side."""
    scale = min(1.0, max_side / max(h, w))
    return max(1, round(h * scale)), max(1, round(w * scale))


class OnnxPredictor:
    def __init__(self, path: str | Path, providers: list[str] | None = None, max_side: int = DEFAULT_MAX_SIDE,
                 threads: int = 0, min_side: int = DEFAULT_MIN_SIDE):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.max_side = max_side
        self.min_side = min_side

    def run_raw(self, x: np.ndarray) -> np.ndarray:
        """(1, 3, H, W) float32 → (1, 4, H, W) float32, no resizing."""
        return self.session.run(None, {self.input_name: x})[0]

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        rgb = np.ascontiguousarray(rgb, dtype=np.float32)
        th, tw = fit_size(h, w, self.max_side)
        if (th, tw) != (h, w):
            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        top, bottom, left, right = centre_pad(th, tw, self.min_side)
        if top or bottom or left or right:
            rgb = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_REPLICATE)
        out = self.run_raw(rgb.transpose(2, 0, 1)[None])[0].transpose(1, 2, 0)  # (h, w, 4)
        out = out[top : top + th, left : left + tw]
        if (th, tw) != (h, w):
            out = np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
        return np.ascontiguousarray(out[..., 0]), np.ascontiguousarray(out[..., 1:])
