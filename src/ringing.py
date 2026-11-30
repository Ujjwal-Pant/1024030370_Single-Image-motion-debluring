"""Isolated edge-conditioned ringing diagnostics module (Section 5.1 & 5.3).

Strictly receives only ground-truth and output images (no model imports or references).
All ringing metrics operate on BT.601 luminance Y in the display gamma-encoded [0, 1] domain.
"""

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def to_luminance(img: np.ndarray) -> np.ndarray:
    """Convert uint8 [0, 255] or float [0, 1] RGB (or 2D gray) image to BT.601 luminance in [0, 1]."""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float64) / 255.0
    else:
        arr = arr.astype(np.float64)
        if arr.max() > 1.5:
            arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 3:
        # Assumes RGB order
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    raise ValueError(f"Unsupported image shape for luminance conversion: {arr.shape}")


def _disk_footprint(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy) <= (radius * radius)


def compute_gradient_magnitude(lum: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Compute gradient magnitude G(lum; p) after Gaussian smoothing with std sigma."""
    if sigma > 0:
        if abs(sigma - 1.0) < 1e-6:
            smoothed = cv2.GaussianBlur(
                lum.astype(np.float32), (9, 9), sigmaX=1.0, borderType=cv2.BORDER_REFLECT
            ).astype(np.float64)
        else:
            smoothed = gaussian_filter(lum, sigma=sigma, mode="reflect")
    else:
        smoothed = lum
    gy, gx = np.gradient(smoothed)
    return np.hypot(gx, gy)


@dataclass
class RingingResult:
    ri_plus_mean: float
    ri_minus_mean: float
    ri_total_mean: float
    ri_plus_p95: float
    ri_minus_p95: float
    ri_total_p95: float
    egr: float
    n_edge_pixels: int
    n_band_pixels: int
    mean_local_contrast: float


def prepare_gt_cache(
    gt_img: np.ndarray,
    r: int = 2,
    tau: float = 0.05,
    d: int = 8,
    sigma: float = 1.0,
    c_radius: int = 8,
) -> Dict:
    """Precompute GT-only maps (edge_mask, band_mask, u_map, l_map, c_safe, gx_sum) once per image."""
    x = to_luminance(gt_img)
    gx = compute_gradient_magnitude(x, sigma=sigma)
    edge_mask = gx >= tau
    n_edge = int(np.sum(edge_mask))
    disk_d = _disk_footprint(d).astype(np.uint8)
    if n_edge > 0:
        band_mask = cv2.dilate(edge_mask.astype(np.uint8), disk_d, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    else:
        band_mask = np.zeros_like(edge_mask, dtype=bool)
    n_band = int(np.sum(band_mask))

    x32 = x.astype(np.float32)
    win = 2 * r + 1
    rect_r = np.ones((win, win), dtype=np.uint8)
    u_map = cv2.dilate(x32, rect_r, borderType=cv2.BORDER_REPLICATE)
    l_map = cv2.erode(x32, rect_r, borderType=cv2.BORDER_REPLICATE)
    fp_c = _disk_footprint(c_radius).astype(np.uint8)
    c_map = cv2.dilate(x32, fp_c, borderType=cv2.BORDER_REPLICATE) - cv2.erode(
        x32, fp_c, borderType=cv2.BORDER_REPLICATE
    )
    c_safe = np.maximum(c_map, 0.05)
    denom = float(np.sum(gx[edge_mask])) if n_edge > 0 else 0.0
    return {
        "sigma": sigma,
        "edge_mask": edge_mask,
        "band_mask": band_mask,
        "n_edge": n_edge,
        "n_band": n_band,
        "u_band": u_map[band_mask],
        "l_band": l_map[band_mask],
        "c_band": c_safe[band_mask],
        "mean_c": float(np.mean(c_map[band_mask])) if n_band > 0 else 0.0,
        "gx_sum": denom,
    }


def _fast_p95(arr: np.ndarray) -> float:
    """Exact 95th percentile (linear interpolation) using O(N) np.partition instead of full sort."""
    n = len(arr)
    if n == 0:
        return 0.0
    pos = 0.95 * (n - 1)
    k = int(pos)
    k2 = min(k + 1, n - 1)
    part = np.partition(arr, [k, k2])
    return float(part[k] + (pos - k) * (part[k2] - part[k]))


def compute_ringing_with_cache(gt_cache: Dict, pred_img: np.ndarray, skip_split_p95: bool = False) -> RingingResult:
    """Fast ringing evaluation reusing precomputed GT maps across arms and operating-curve alphas."""
    n_edge = gt_cache["n_edge"]
    n_band = gt_cache["n_band"]
    if n_edge == 0 or n_band == 0:
        return RingingResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, n_edge, n_band, 0.0)

    y = to_luminance(pred_img)
    gy = compute_gradient_magnitude(y, sigma=gt_cache["sigma"])
    y_band = y[gt_cache["band_mask"]].astype(np.float32)
    vp = np.maximum(0.0, y_band - gt_cache["u_band"]) / gt_cache["c_band"] * 100.0
    vm = np.maximum(0.0, gt_cache["l_band"] - y_band) / gt_cache["c_band"] * 100.0
    vt = vp + vm
    denom = gt_cache["gx_sum"]
    egr = float(np.sum(gy[gt_cache["edge_mask"]]) / denom) if denom > 0 else 1.0

    return RingingResult(
        ri_plus_mean=float(np.mean(vp)),
        ri_minus_mean=float(np.mean(vm)),
        ri_total_mean=float(np.mean(vt)),
        ri_plus_p95=0.0 if skip_split_p95 else _fast_p95(vp),
        ri_minus_p95=0.0 if skip_split_p95 else _fast_p95(vm),
        ri_total_p95=_fast_p95(vt),
        egr=egr,
        n_edge_pixels=n_edge,
        n_band_pixels=n_band,
        mean_local_contrast=gt_cache["mean_c"],
    )


def compute_ringing_maps(
    gt_img: np.ndarray,
    pred_img: np.ndarray,
    r: int = 2,
    tau: float = 0.05,
    d: int = 8,
    sigma: float = 1.0,
    c_radius: int = 8,
) -> Dict[str, np.ndarray]:
    """Compute per-pixel overshoot maps v+, v-, strong-edge mask E, band mask S, and C(p)."""
    x = to_luminance(gt_img)
    y = to_luminance(pred_img)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: gt {x.shape} vs pred {y.shape}")

    gx = compute_gradient_magnitude(x, sigma=sigma)
    gy = compute_gradient_magnitude(y, sigma=sigma)

    edge_mask = gx >= tau
    disk_d = _disk_footprint(d).astype(np.uint8)
    if np.any(edge_mask):
        band_mask = cv2.dilate(edge_mask.astype(np.uint8), disk_d, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    else:
        band_mask = np.zeros_like(edge_mask, dtype=bool)

    x32 = x.astype(np.float32)
    y32 = y.astype(np.float32)
    win = 2 * r + 1
    rect_r = np.ones((win, win), dtype=np.uint8)
    u_map = cv2.dilate(x32, rect_r, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    l_map = cv2.erode(x32, rect_r, borderType=cv2.BORDER_REPLICATE).astype(np.float64)

    fp_c = _disk_footprint(c_radius).astype(np.uint8)
    c_map = (
        cv2.dilate(x32, fp_c, borderType=cv2.BORDER_REPLICATE)
        - cv2.erode(x32, fp_c, borderType=cv2.BORDER_REPLICATE)
    ).astype(np.float64)
    # Floor C(p) at tau (0.05) so pixels 9-10 px from an edge step do not blow up v/C
    c_safe = np.maximum(c_map, 0.05)

    v_plus = np.maximum(0.0, y32.astype(np.float64) - u_map) / c_safe * 100.0
    v_minus = np.maximum(0.0, l_map - y32.astype(np.float64)) / c_safe * 100.0

    return {
        "x": x,
        "y": y,
        "gx": gx,
        "gy": gy,
        "edge_mask": edge_mask,
        "band_mask": band_mask,
        "u_map": u_map,
        "l_map": l_map,
        "c_map": c_map,
        "v_plus": v_plus,
        "v_minus": v_minus,
    }


def compute_ringing_metrics(
    gt_img: np.ndarray,
    pred_img: np.ndarray,
    r: int = 2,
    tau: float = 0.05,
    d: int = 8,
    sigma: float = 1.0,
    c_radius: int = 8,
) -> RingingResult:
    """Compute image-level RI+, RI-, EGR, and band statistics in % of local step."""
    maps = compute_ringing_maps(
        gt_img, pred_img, r=r, tau=tau, d=d, sigma=sigma, c_radius=c_radius
    )
    edge_mask = maps["edge_mask"]
    band_mask = maps["band_mask"]
    n_edge = int(np.sum(edge_mask))
    n_band = int(np.sum(band_mask))

    if n_edge == 0 or n_band == 0:
        return RingingResult(
            ri_plus_mean=0.0,
            ri_minus_mean=0.0,
            ri_total_mean=0.0,
            ri_plus_p95=0.0,
            ri_minus_p95=0.0,
            ri_total_p95=0.0,
            egr=1.0,
            n_edge_pixels=n_edge,
            n_band_pixels=n_band,
            mean_local_contrast=0.0,
        )

    vp = maps["v_plus"][band_mask]
    vm = maps["v_minus"][band_mask]
    vt = vp + vm

    denom = float(np.sum(maps["gx"][edge_mask]))
    egr = float(np.sum(maps["gy"][edge_mask]) / denom) if denom > 0 else 1.0

    return RingingResult(
        ri_plus_mean=float(np.mean(vp)),
        ri_minus_mean=float(np.mean(vm)),
        ri_total_mean=float(np.mean(vt)),
        ri_plus_p95=float(np.percentile(vp, 95)),
        ri_minus_p95=float(np.percentile(vm, 95)),
        ri_total_p95=float(np.percentile(vt, 95)),
        egr=egr,
        n_edge_pixels=n_edge,
        n_band_pixels=n_band,
        mean_local_contrast=float(np.mean(maps["c_map"][band_mask])),
    )


def inject_unsharp_halo(
    gt_img: np.ndarray,
    amplitude_pct: float,
    sigma_halo: float = 3.0,
) -> np.ndarray:
    """Inject a controlled unsharp-mask overshoot halo of known amplitude (% of step).

    On a step edge of height Δ, x - G_sigma * x has peak magnitude Δ/2 on each side,
    so y = x + 2 * (amplitude_pct / 100) * (x - G_sigma * x) injects a peak overshoot
    of `amplitude_pct` percent of the step.
    """
    x = to_luminance(gt_img)
    amp = amplitude_pct / 100.0
    if amp <= 0:
        return x.copy()
    blurred = gaussian_filter(x, sigma=sigma_halo, mode="reflect")
    hp = x - blurred
    return np.clip(x + 2.0 * amp * hp, 0.0, 1.0)


def ri_to_equivalent_halo(
    ri_values: np.ndarray,
    calib_ri: np.ndarray,
    calib_amplitudes: np.ndarray,
) -> np.ndarray:
    """Convert RI values (%) to equivalent injected halo amplitude (%) via calibration curve."""
    order = np.argsort(calib_ri)
    xp = np.asarray(calib_ri, dtype=np.float64)[order]
    fp = np.asarray(calib_amplitudes, dtype=np.float64)[order]
    vals = np.asarray(ri_values, dtype=np.float64)
    if xp[0] > 0:
        xp = np.concatenate([[0.0], xp])
        fp = np.concatenate([[0.0], fp])
    # Linear interpolation inside calibration range, linear extrapolation from top segment above
    out = np.interp(vals, xp, fp)
    if len(xp) >= 2:
        slope = (fp[-1] - fp[-2]) / max(xp[-1] - xp[-2], 1e-9)
        above = vals > xp[-1]
        out[above] = fp[-1] + slope * (vals[above] - xp[-1])
    return np.maximum(out, 0.0)
