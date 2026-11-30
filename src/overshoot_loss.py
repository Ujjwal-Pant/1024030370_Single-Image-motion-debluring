"""Differentiable overshoot penalty loss for Arm D fine-tuning (Section 5.7).

Uses distinct hyperparameters (r=3, tau=0.08, d=5, c_radius=6) from the
evaluation ringing index (r=2, tau=0.05, d=8, c_radius=8) so the loss never grades itself.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PSNRLoss(nn.Module):
    """Official NAFNet PSNRLoss (basicsr/models/losses/losses.py)."""

    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.scale = 10.0 / math.log(10.0)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = ((pred - target) ** 2).mean(dim=(1, 2, 3))
        return self.loss_weight * self.scale * torch.log(mse + 1e-8).mean()


class OvershootPenaltyLoss(nn.Module):
    """Edge-conditioned overshoot penalty: mean over band S of [relu(y - U) + relu(L - y)] / C."""

    def __init__(
        self,
        r: int = 3,
        tau: float = 0.08,
        d: int = 5,
        sigma: float = 1.0,
        c_radius: int = 6,
    ):
        super().__init__()
        self.r = r
        self.tau = tau
        self.d = d
        self.c_radius = c_radius

        # BT.601 RGB -> Y weights
        self.register_buffer(
            "rgb_weights", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)
        )

        # 2D Gaussian kernel for edge detection
        ksize = 7
        half = ksize // 2
        coords = torch.arange(-half, half + 1, dtype=torch.float32)
        g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1d = g1d / g1d.sum()
        g2d = torch.outer(g1d, g1d).view(1, 1, ksize, ksize)
        self.register_buffer("gauss_kernel", g2d)

        # Circular disk kernel for band dilation (radius d)
        yy, xx = torch.meshgrid(
            torch.arange(-d, d + 1, dtype=torch.float32),
            torch.arange(-d, d + 1, dtype=torch.float32),
            indexing="ij",
        )
        disk = ((xx ** 2 + yy ** 2) <= (d * d)).float().view(1, 1, 2 * d + 1, 2 * d + 1)
        self.register_buffer("band_disk", disk)

    def _to_lum(self, img: torch.Tensor) -> torch.Tensor:
        return (img * self.rgb_weights).sum(dim=1, keepdim=True)

    @torch.no_grad()
    def _compute_gt_masks(self, gt_lum: torch.Tensor):
        # Smooth GT luminance
        pad_g = self.gauss_kernel.shape[-1] // 2
        x_s = F.conv2d(F.pad(gt_lum, (pad_g, pad_g, pad_g, pad_g), mode="reflect"), self.gauss_kernel)

        # Central differences matching np.gradient interior
        x_p = F.pad(x_s, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (x_p[:, :, 1:-1, 2:] - x_p[:, :, 1:-1, :-2])
        gy = 0.5 * (x_p[:, :, 2:, 1:-1] - x_p[:, :, :-2, 1:-1])
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-12)

        edges = (grad_mag >= self.tau).float()
        band = (F.conv2d(edges, self.band_disk, padding=self.d) > 0.5).float()

        # Local upper/lower bounds U, L in (2r+1)x(2r+1)
        r = self.r
        xp_r = F.pad(gt_lum, (r, r, r, r), mode="replicate")
        u_map = F.max_pool2d(xp_r, kernel_size=2 * r + 1, stride=1)
        l_map = -F.max_pool2d(-xp_r, kernel_size=2 * r + 1, stride=1)

        # Local contrast C within c_radius
        cr = self.c_radius
        xp_c = F.pad(gt_lum, (cr, cr, cr, cr), mode="replicate")
        c_max = F.max_pool2d(xp_c, kernel_size=2 * cr + 1, stride=1)
        c_min = -F.max_pool2d(-xp_c, kernel_size=2 * cr + 1, stride=1)
        c_safe = torch.clamp(c_max - c_min, min=0.02)

        return band, u_map, l_map, c_safe

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gt_lum = self._to_lum(target.clamp(0.0, 1.0))
        pred_lum = self._to_lum(pred)
        band, u_map, l_map, c_safe = self._compute_gt_masks(gt_lum)
        overshoot = (F.relu(pred_lum - u_map) + F.relu(l_map - pred_lum)) / c_safe
        denom = torch.clamp(band.sum(), min=1.0)
        return (overshoot * band).sum() / denom


class ResidualBlurLoss(nn.Module):
    """Section 5.6 fallback loss targeting residual blur (edge gradient shortfall) on strong edges.

    Uses tau=0.08 (distinct from evaluation tau=0.05) and penalizes only G(y) < G(x) on strong
    ground-truth edges so it does not reward over-sharpening.
    """

    def __init__(self, tau: float = 0.08, sigma: float = 1.0):
        super().__init__()
        self.tau = tau
        self.register_buffer(
            "rgb_weights", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)
        )
        ksize = 7
        half = ksize // 2
        coords = torch.arange(-half, half + 1, dtype=torch.float32)
        g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1d = g1d / g1d.sum()
        g2d = torch.outer(g1d, g1d).view(1, 1, ksize, ksize)
        self.register_buffer("gauss_kernel", g2d)

    def _grad_mag(self, lum: torch.Tensor) -> torch.Tensor:
        pad_g = self.gauss_kernel.shape[-1] // 2
        s = F.conv2d(F.pad(lum, (pad_g, pad_g, pad_g, pad_g), mode="reflect"), self.gauss_kernel)
        sp = F.pad(s, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (sp[:, :, 1:-1, 2:] - sp[:, :, 1:-1, :-2])
        gy = 0.5 * (sp[:, :, 2:, 1:-1] - sp[:, :, :-2, 1:-1])
        return torch.sqrt(gx * gx + gy * gy + 1e-12)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gt_lum = (target.clamp(0.0, 1.0) * self.rgb_weights).sum(dim=1, keepdim=True)
        pred_lum = (pred * self.rgb_weights).sum(dim=1, keepdim=True)
        with torch.no_grad():
            g_gt = self._grad_mag(gt_lum)
            edges = (g_gt >= self.tau).float()
        g_pred = self._grad_mag(pred_lum)
        shortfall = F.relu(g_gt - g_pred) / torch.clamp(g_gt, min=self.tau)
        return (shortfall * edges).sum() / torch.clamp(edges.sum(), min=1.0)
