"""Unified image-quality metrics module (Section 6.1).

Implements:
- PSNR on 8-bit RGB (no border crop)
- SSIM under BOTH conventions:
  1) ssim_3d (3-D Gaussian kernel, NAFNet/BasicSR convention)
  2) ssim_per_channel (2-D Gaussian window averaged across RGB channels)
- Independent reference implementations for Phase 1 cross-checking
- LPIPS (AlexNet variant)
"""

from typing import Dict, Optional

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr_uint8(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Compute PSNR on 8-bit RGB images with no border crop."""
    gt_f = gt_rgb.astype(np.float64)
    pr_f = pred_rgb.astype(np.float64)
    mse = float(np.mean((gt_f - pr_f) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


def compute_psnr_skimage(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Independent PSNR using scikit-image."""
    if np.array_equal(gt_rgb, pred_rgb):
        return float("inf")
    return float(peak_signal_noise_ratio(gt_rgb, pred_rgb, data_range=255))


def _generate_3d_gaussian_kernel(device: torch.device) -> torch.nn.Conv3d:
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    kernel_3 = cv2.getGaussianKernel(11, 1.5)
    k3d = torch.tensor(np.stack([window * float(k) for k in kernel_3], axis=0), dtype=torch.float32)
    conv3d = torch.nn.Conv3d(
        1, 1, (11, 11, 11), stride=1, padding=(5, 5, 5), bias=False, padding_mode="replicate"
    )
    conv3d.weight.requires_grad = False
    conv3d.weight[0, 0, :, :, :] = k3d
    return conv3d.to(device)


class SSIM3DCalculator:
    """3-D Gaussian kernel SSIM matching NAFNet/BasicSR (basicsr/metrics/psnr_ssim.py)."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.conv3d = _generate_3d_gaussian_kernel(self.device)

    @torch.no_grad()
    def __call__(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        t1 = torch.from_numpy(gt_rgb.astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(0)
        t2 = torch.from_numpy(pred_rgb.astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(0)
        mu1 = self.conv3d(t1).squeeze(0).squeeze(0)
        mu2 = self.conv3d(t2).squeeze(0).squeeze(0)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = self.conv3d(t1 * t1).squeeze(0).squeeze(0) - mu1_sq
        sigma2_sq = self.conv3d(t2 * t2).squeeze(0).squeeze(0) - mu2_sq
        sigma12 = self.conv3d(t1 * t2).squeeze(0).squeeze(0) - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        )
        return float(ssim_map.mean().item())


def compute_ssim_per_channel(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Per-channel 2-D SSIM averaged across RGB channels (OpenCV Gaussian 11x11, valid crop 5:-5, BasicSR/Wang 2004)."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    g1 = gt_rgb.astype(np.float64)
    g2 = pred_rgb.astype(np.float64)
    scores = []
    for ch in range(3):
        i1 = g1[:, :, ch]
        i2 = g2[:, :, ch]
        mu1 = cv2.filter2D(i1, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(i2, -1, window)[5:-5, 5:-5]
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        s1_sq = cv2.filter2D(i1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
        s2_sq = cv2.filter2D(i2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
        s12 = cv2.filter2D(i1 * i2, -1, window)[5:-5, 5:-5] - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
        )
        scores.append(float(ssim_map.mean()))
    return float(np.mean(scores))


def compute_ssim_skimage_per_channel(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """Independent per-channel SSIM using scikit-image Gaussian window."""
    return float(
        structural_similarity(
            gt_rgb,
            pred_rgb,
            channel_axis=2,
            data_range=255,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


class LPIPSCalculator:
    """AlexNet LPIPS perceptual distance on 8-bit RGB images."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = lpips.LPIPS(net="alex").to(self.device).eval()

    @torch.no_grad()
    def __call__(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
        t1 = (
            torch.from_numpy(gt_rgb.astype(np.float32) / 127.5 - 1.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        t2 = (
            torch.from_numpy(pred_rgb.astype(np.float32) / 127.5 - 1.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        val = self.model(t1, t2)
        return float(val.item())


class SSIMPerChannelGPU:
    """GPU-accelerated per-channel 2-D SSIM matching OpenCV filter2D [5:-5, 5:-5] to <1e-5."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        k1d = cv2.getGaussianKernel(11, 1.5)
        w2d = torch.tensor(np.outer(k1d, k1d.T), dtype=torch.float32).view(1, 1, 11, 11)
        self.weight = w2d.repeat(3, 1, 1, 1).to(self.device)

    def _conv(self, x: torch.Tensor) -> torch.Tensor:
        # cv2.filter2D uses BORDER_REFLECT_101 ('reflect' in PyTorch) then [5:-5, 5:-5] (valid conv)
        xp = torch.nn.functional.pad(x, (5, 5, 5, 5), mode="reflect")
        out = torch.nn.functional.conv2d(xp, self.weight, groups=3)
        return out[:, :, 5:-5, 5:-5]

    @torch.no_grad()
    def __call__(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        t1 = torch.from_numpy(gt_rgb.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t2 = torch.from_numpy(pred_rgb.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mu1 = self._conv(t1)
        mu2 = self._conv(t2)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        s1_sq = self._conv(t1 * t1) - mu1_sq
        s2_sq = self._conv(t2 * t2) - mu2_sq
        s12 = self._conv(t1 * t2) - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
        )
        return float(ssim_map.mean(dim=(2, 3)).mean().item())


class MetricSuite:
    """Computes PSNR, both SSIM conventions, and LPIPS in one call."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ssim3d = SSIM3DCalculator(device=self.device)
        self.ssim_ch = SSIMPerChannelGPU(device=self.device)
        self.lpips_fn = LPIPSCalculator(device=self.device)

    def evaluate(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> Dict[str, float]:
        return {
            "psnr": compute_psnr_uint8(gt_rgb, pred_rgb),
            "ssim_3d": self.ssim3d(gt_rgb, pred_rgb),
            "ssim_ch": self.ssim_ch(gt_rgb, pred_rgb),
            "lpips": self.lpips_fn(gt_rgb, pred_rgb),
        }
