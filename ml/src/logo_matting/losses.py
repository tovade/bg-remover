"""Training losses for alpha + foreground prediction.

All take predictions and targets as (N, C, H, W) float tensors in [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_SOBEL = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4


def _gauss_kernel(device, dtype) -> torch.Tensor:
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype)
    k = torch.outer(k, k)
    return (k / k.sum()).view(1, 1, 5, 5)


def laplacian_loss(pred: torch.Tensor, gt: torch.Tensor, levels: int = 5) -> torch.Tensor:
    """L1 between Laplacian pyramids: weighs fine edges and coarse shape on every scale."""
    k = _gauss_kernel(pred.device, pred.dtype)
    loss = pred.new_zeros(())
    for i in range(levels):
        p_low = F.conv2d(F.pad(pred, (2, 2, 2, 2), mode="replicate"), k)
        g_low = F.conv2d(F.pad(gt, (2, 2, 2, 2), mode="replicate"), k)
        loss = loss + (2**i) * F.l1_loss(pred - p_low, gt - g_low)
        pred, gt = p_low[..., ::2, ::2], g_low[..., ::2, ::2]
        if min(pred.shape[-2:]) < 4:
            break
    return loss


def gradient_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    kx = _SOBEL.to(pred.device, pred.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)

    def grad(a):
        a = F.pad(a, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(a, kx), F.conv2d(a, ky)

    (px, py), (gx, gy) = grad(pred), grad(gt)
    return F.l1_loss(px, gx) + F.l1_loss(py, gy)


def composite_loss(alpha, fg, gt_alpha, gt_fg) -> torch.Tensor:
    """The cut-out composited onto black and onto white, compared with the true composites.
    This is what users see, and it catches colour fringes that alpha-only losses miss."""
    p_pm, g_pm = alpha * fg, gt_alpha * gt_fg
    return F.l1_loss(p_pm, g_pm) + F.l1_loss(p_pm + 1 - alpha, g_pm + 1 - gt_alpha)


def fg_loss(fg, gt_fg, gt_alpha) -> torch.Tensor:
    """Foreground colour only matters where the logo has any coverage."""
    w = (gt_alpha > 0.01).to(fg.dtype)
    return ((fg - gt_fg).abs() * w).sum() / (w.sum() * 3 + 1.0)


DEFAULT_WEIGHTS = {"alpha": 1.0, "lap": 1.0, "grad": 1.0, "comp": 1.0, "fg": 0.5}


def matting_loss(out: torch.Tensor, gt_alpha: torch.Tensor, gt_fg: torch.Tensor,
                 weights: dict[str, float] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    out = out.float()
    alpha, fg = out[:, :1], out[:, 1:]
    parts = {
        "alpha": F.l1_loss(alpha, gt_alpha),
        "lap": laplacian_loss(alpha, gt_alpha),
        "grad": gradient_loss(alpha, gt_alpha),
        "comp": composite_loss(alpha, fg, gt_alpha, gt_fg),
        "fg": fg_loss(fg, gt_fg, gt_alpha),
    }
    total = sum(w[k] * v for k, v in parts.items())
    return total, {k: v.detach() for k, v in parts.items()}
