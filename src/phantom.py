"""Synthetic 36-image edge phantom generator and independent reader (Section 5.4).

Shares ZERO code with src/ringing.py to guard against the index grading itself.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


CONTRASTS = (0.10, 0.25, 0.50, 0.75)
BLUR_LENGTHS = (8, 16, 24, 32)  # 9 frames displaced by 1, 2, 3, or 4 px per frame
ORIENTATIONS = (0, 45)  # 0 deg = vertical edge (full horiz blur); 45 deg = diagonal (~0.71x)
PARALLEL_ANGLE = 90     # 90 deg = horizontal edge (parallel to horiz motion -> zero blur)
SIZE = 512
GAMMA = 2.2


@dataclass
class PhantomSpec:
    name: str
    angle_deg: int
    contrast: float
    blur_length: int  # 0 for parallel-edge sharp-input control
    low_level: float
    high_level: float


def _make_step_frame(size: int, angle_deg: int, low: float, high: float, shift_x: float) -> np.ndarray:
    """Create a gamma-encoded [0, 1] grayscale step-edge frame shifted horizontally by shift_x."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cx = size / 2.0 + shift_x
    cy = size / 2.0
    if angle_deg == 0:
        # Vertical edge: left is low, right is high; normal along +x
        signed_dist = xx - cx
    elif angle_deg == 45:
        # 45-deg edge: normal at 45 deg to x-axis
        signed_dist = ((xx - cx) + (yy - cy)) / np.sqrt(2.0)
    elif angle_deg == 90:
        # Horizontal edge: parallel to x-axis motion -> shift_x has no effect
        signed_dist = yy - cy
    else:
        raise ValueError(f"Unsupported angle: {angle_deg}")
    frame = np.where(signed_dist >= 0.0, high, low)
    return frame


def generate_phantom_pair(spec: PhantomSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (blurry_rgb_uint8, sharp_rgb_uint8) following the GoPro linear-light gamma-2.2 recipe."""
    low = 0.5 - spec.contrast / 2.0
    high = 0.5 + spec.contrast / 2.0

    sharp_gray = _make_step_frame(SIZE, spec.angle_deg, low, high, shift_x=0.0)
    if spec.blur_length == 0:
        blur_gray = sharp_gray.copy()
    else:
        step_per_frame = spec.blur_length / 8.0  # 9 frames: offsets -4..+4 * step_per_frame
        offsets = np.arange(-4, 5, dtype=np.float64) * step_per_frame
        linear_sum = np.zeros((SIZE, SIZE), dtype=np.float64)
        for dx in offsets:
            frame = _make_step_frame(SIZE, spec.angle_deg, low, high, shift_x=dx)
            linear_sum += np.power(np.clip(frame, 0.0, 1.0), GAMMA)
        blur_gray = np.power(np.clip(linear_sum / len(offsets), 0.0, 1.0), 1.0 / GAMMA)

    sharp_u8 = np.clip(np.round(sharp_gray * 255.0), 0, 255).astype(np.uint8)
    blur_u8 = np.clip(np.round(blur_gray * 255.0), 0, 255).astype(np.uint8)
    return np.stack([blur_u8] * 3, axis=2), np.stack([sharp_u8] * 3, axis=2)


def list_phantom_specs() -> List[PhantomSpec]:
    specs: List[PhantomSpec] = []
    for angle in ORIENTATIONS:
        for contrast in CONTRASTS:
            low = 0.5 - contrast / 2.0
            high = 0.5 + contrast / 2.0
            for blur_len in BLUR_LENGTHS:
                name = f"deg{angle}_c{int(round(contrast * 100)):02d}_b{blur_len:02d}"
                specs.append(PhantomSpec(name, angle, contrast, blur_len, low, high))
    for contrast in CONTRASTS:
        low = 0.5 - contrast / 2.0
        high = 0.5 + contrast / 2.0
        name = f"deg{PARALLEL_ANGLE}_c{int(round(contrast * 100)):02d}_b00"
        specs.append(PhantomSpec(name, PARALLEL_ANGLE, contrast, 0, low, high))
    return specs


def build_phantom_dataset(out_dir: Path) -> List[PhantomSpec]:
    """Write all 36 phantom (blur, sharp) pairs to out_dir and return specs."""
    blur_dir = out_dir / "blur"
    sharp_dir = out_dir / "sharp"
    blur_dir.mkdir(parents=True, exist_ok=True)
    sharp_dir.mkdir(parents=True, exist_ok=True)
    specs = list_phantom_specs()
    for spec in specs:
        blur_rgb, sharp_rgb = generate_phantom_pair(spec)
        cv2.imwrite(str(blur_dir / f"{spec.name}.png"), cv2.cvtColor(blur_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(sharp_dir / f"{spec.name}.png"), cv2.cvtColor(sharp_rgb, cv2.COLOR_RGB2BGR))
    return specs


@dataclass
class PhantomMeasurement:
    name: str
    angle_deg: int
    contrast: float
    blur_length: int
    peak_overshoot_pct: float
    peak_undershoot_pct: float
    peak_total_pct: float
    dist_overshoot_px: float
    dist_undershoot_px: float
    edge_slope_ratio: float = 1.0


def measure_phantom_output(output_rgb_u8: np.ndarray, spec: PhantomSpec) -> PhantomMeasurement:
    """Measure peak overshoot/undershoot along edge normal directly from plateau levels.

    Completely independent from src/ringing.py (no gradient, no band mask, no min/max filter).
    """
    arr = output_rgb_u8.astype(np.float64) / 255.0
    if arr.ndim == 3:
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    else:
        lum = arr

    h, w = lum.shape
    margin = 80  # avoid border effects
    if spec.angle_deg == 0:
        profile = np.mean(lum[margin : h - margin, margin : w - margin], axis=0)
        xs = np.arange(margin, w - margin, dtype=np.float64) - (w / 2.0)
    elif spec.angle_deg == 90:
        profile = np.mean(lum[margin : h - margin, margin : w - margin], axis=1)
        xs = np.arange(margin, h - margin, dtype=np.float64) - (h / 2.0)
    elif spec.angle_deg == 45:
        # Bin pixels by signed normal coordinate s = ((x - cx) + (y - cy)) / sqrt(2)
        yy, xx = np.mgrid[margin : h - margin, margin : w - margin].astype(np.float64)
        s = ((xx - w / 2.0) + (yy - h / 2.0)) / np.sqrt(2.0)
        vals = lum[margin : h - margin, margin : w - margin]
        bins = np.arange(-120, 121, 1, dtype=np.float64)
        idx = np.round(s).astype(int)
        valid = (idx >= -120) & (idx <= 120)
        profile = np.array([np.mean(vals[(idx == b) & valid]) for b in bins], dtype=np.float64)
        xs = bins
    else:
        raise ValueError(f"Unsupported angle: {spec.angle_deg}")

    step = spec.high_level - spec.low_level
    high_side = xs >= 0.0
    low_side = xs < 0.0

    over = np.maximum(0.0, profile[high_side] - spec.high_level) / step * 100.0
    under = np.maximum(0.0, spec.low_level - profile[low_side]) / step * 100.0

    over_idx = int(np.argmax(over))
    under_idx = int(np.argmax(under))

    peak_over = float(over[over_idx])
    peak_under = float(under[under_idx])
    dist_over = float(abs(xs[high_side][over_idx])) if peak_over > 0 else 0.0
    dist_under = float(abs(xs[low_side][under_idx])) if peak_under > 0 else 0.0

    # Peak edge slope normalized by ideal step height (1.0 = full sharp step recovery)
    dprof = np.abs(np.diff(profile)) / max(step, 1e-6)
    edge_slope = float(np.max(dprof)) if len(dprof) > 0 else 1.0

    return PhantomMeasurement(
        name=spec.name,
        angle_deg=spec.angle_deg,
        contrast=spec.contrast,
        blur_length=spec.blur_length,
        peak_overshoot_pct=peak_over,
        peak_undershoot_pct=peak_under,
        peak_total_pct=max(peak_over, peak_under),
        dist_overshoot_px=dist_over,
        dist_undershoot_px=dist_under,
        edge_slope_ratio=edge_slope,
    )
