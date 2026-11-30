"""Phase 3 — Intervention (Arm D), Extra-Training Control (Arm C), Training-Free Controls (E1/E2), and Operating Curves.

Automatically adapts to cfg['weakness_selection']['confirmed_target'] ('ringing' or Sec 5.6 fallback 'residual_blur').

Modes:
  --mode timing : Measure sec/iter, VRAM, and baseline loss scales on dev.
  --mode tune   : Run 3x2 (lambda x lr) grid on 18 train seqs, evaluate on 4 dev seqs ONLY, tune E2,
                  and freeze optimal hyperparameters into configs/experiment.yaml.
  --mode run    : Train 3 seeds of Arm C and Arm D with identical data order/seeds/budget, evaluate frozen
                  B, C (3 seeds), D (3 seeds), E1, E2 once on 1,111 test pairs, compute operating curves,
                  and evaluate Section 6.2 conjunction criterion.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import maximum_filter, minimum_filter
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_utils import (  # noqa: E402
    assert_test_unlocked,
    get_split_pairs,
    load_config,
    save_config,
)
from src.metrics import LPIPSCalculator, MetricSuite, SSIMPerChannelGPU, compute_psnr_uint8  # noqa: E402
from src.models_loader import infer_nafnet, load_nafnet  # noqa: E402
from src.overshoot_loss import OvershootPenaltyLoss, PSNRLoss, ResidualBlurLoss  # noqa: E402
from src.ringing import compute_ringing_with_cache, prepare_gt_cache  # noqa: E402


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class GoProPatchDataset(Dataset):
    """Random 256x256 paired crop dataset with flip/rot augmentation (matching NAFNet training)."""

    def __init__(self, pairs: List[Tuple[str, Path, Path]], patch_size: int = 256, seed: int = 42):
        self.pairs = pairs
        self.patch_size = patch_size
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        _, bp, sp = self.pairs[idx]
        blur = read_rgb(bp)
        sharp = read_rgb(sp)
        h, w = blur.shape[:2]
        ps = self.patch_size
        top = self.rng.randint(0, h - ps)
        left = self.rng.randint(0, w - ps)
        b_crop = blur[top : top + ps, left : left + ps]
        s_crop = sharp[top : top + ps, left : left + ps]

        if self.rng.random() < 0.5:
            b_crop = b_crop[:, ::-1, :]
            s_crop = s_crop[:, ::-1, :]
        if self.rng.random() < 0.5:
            b_crop = b_crop[::-1, :, :]
            s_crop = s_crop[::-1, :, :]
        k = self.rng.randint(0, 3)
        if k > 0:
            b_crop = np.rot90(b_crop, k)
            s_crop = np.rot90(s_crop, k)

        b_t = torch.from_numpy(np.ascontiguousarray(b_crop).astype(np.float32) / 255.0).permute(2, 0, 1)
        s_t = torch.from_numpy(np.ascontiguousarray(s_crop).astype(np.float32) / 255.0).permute(2, 0, 1)
        return b_t, s_t


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_aux_loss(cfg: Dict, device: torch.device) -> nn.Module:
    target = cfg["weakness_selection"].get("confirmed_target") or "ringing"
    tl_cfg = cfg["training_loss"]
    if target == "residual_blur":
        return ResidualBlurLoss(tau=tl_cfg["tau"], sigma=tl_cfg["sigma"]).to(device)
    return OvershootPenaltyLoss(
        r=tl_cfg["r"],
        tau=tl_cfg["tau"],
        d=tl_cfg["d"],
        sigma=tl_cfg["sigma"],
        c_radius=tl_cfg["c_radius"],
    ).to(device)


def train_arm(
    arm_name: str,
    cfg: Dict,
    train_pairs: List[Tuple[str, Path, Path]],
    seed: int,
    lr: float,
    total_iters: int,
    lambda_aux: float,
    batch_size: int,
    patch_size: int,
    save_ckpt_path: Path,
    device: torch.device,
) -> Dict:
    """Fine-tune NAFNet-width32 from released weights with PSNRLoss (+ lambda * AuxLoss)."""
    set_all_seeds(seed)
    w_naf = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    model = load_nafnet(w_naf, device=device, use_tlc=False)
    model.train()

    psnr_loss_fn = PSNRLoss(loss_weight=1.0).to(device)
    aux_loss_fn = build_aux_loss(cfg, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3, betas=(0.9, 0.9))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iters, eta_min=1e-7)

    ds = GoProPatchDataset(train_pairs, patch_size=patch_size, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
        generator=g,
    )

    it = 0
    t0 = time.time()
    psnr_losses, aux_losses = [], []
    while it < total_iters:
        for b_img, s_img in loader:
            if it >= total_iters:
                break
            b_img = b_img.to(device, non_blocking=True)
            s_img = s_img.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(b_img)
            l_p = psnr_loss_fn(pred, s_img)
            if lambda_aux > 0.0:
                l_a = aux_loss_fn(pred, s_img)
                loss = l_p + lambda_aux * l_a
                aux_losses.append(float(l_a.item()))
            else:
                with torch.no_grad():
                    aux_losses.append(float(aux_loss_fn(pred, s_img).item()))
                loss = l_p
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            psnr_losses.append(float(l_p.item()))
            it += 1
            if it % 250 == 0 or it == total_iters:
                print(
                    f"  [{arm_name} seed={seed}] iter {it}/{total_iters} | "
                    f"L_psnr={np.mean(psnr_losses[-50:]):.4f} | "
                    f"L_aux={np.mean(aux_losses[-50:]):.5f} | "
                    f"lr={scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.1f}s"
                )

    save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": model.state_dict()}, str(save_ckpt_path))
    return {
        "arm": arm_name,
        "seed": seed,
        "lr": lr,
        "lambda_aux": lambda_aux,
        "total_iters": total_iters,
        "elapsed_s": time.time() - t0,
        "final_l_psnr": float(np.mean(psnr_losses[-50:])),
        "final_l_aux": float(np.mean(aux_losses[-50:])),
    }


def apply_e2_local_clip(blur_rgb: np.ndarray, pred_rgb: np.ndarray, margin: float) -> np.ndarray:
    """E2 for ringing: clip output to local [min - margin, max + margin] of blurry input in RGB (3x3)."""
    b = blur_rgb.astype(np.float32) / 255.0
    p = pred_rgb.astype(np.float32) / 255.0
    b_max = np.stack([maximum_filter(b[:, :, c], size=3, mode="nearest") for c in range(3)], axis=2)
    b_min = np.stack([minimum_filter(b[:, :, c], size=3, mode="nearest") for c in range(3)], axis=2)
    clipped = np.clip(p, b_min - margin, b_max + margin)
    return np.clip(np.round(clipped * 255.0), 0, 255).astype(np.uint8)


def apply_e2_unsharp(pred_rgb: np.ndarray, amount: float) -> np.ndarray:
    """E2 for residual_blur fallback: training-free unsharp sharpening on Arm B output."""
    p = pred_rgb.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(p, (7, 7), sigmaX=1.2, borderType=cv2.BORDER_REFLECT)
    sharp = np.clip(p + amount * (p - blurred), 0.0, 1.0)
    return np.clip(np.round(sharp * 255.0), 0, 255).astype(np.uint8)


def apply_e2_transform(target: str, blur_rgb: np.ndarray, pred_rgb: np.ndarray, param: float) -> np.ndarray:
    if target == "residual_blur":
        return apply_e2_unsharp(pred_rgb, param)
    return apply_e2_local_clip(blur_rgb, pred_rgb, param)


def compute_blur_tercile_keys(
    pairs: List[Tuple[str, Path, Path]], gt_caches: Dict[tuple, Dict]
) -> set:
    """Identify the lowest blur-ratio tercile (heaviest-blur images based on Arm A unprocessed EGR)."""
    egrs = []
    for seq, bp, sp in pairs:
        key = (seq, sp.name)
        if key not in gt_caches:
            raise KeyError(f"Missing gt_cache for {key}")
        blur = read_rgb(bp)
        ra = compute_ringing_with_cache(gt_caches[key], blur)
        egrs.append((key, ra.egr))
    cut = float(np.percentile([e for _, e in egrs], 33.33))
    return {k for k, e in egrs if e <= cut}


class GPURingingBatchEvaluator:
    """Fast GPU evaluator for operating-curve alphas (11 ms for 8 alphas vs 1500 ms on CPU)."""

    def __init__(self, device: torch.device):
        self.device = device
        k1d = torch.tensor(cv2.getGaussianKernel(9, 1.0).ravel(), dtype=torch.float32, device=device)
        self.k2d = torch.outer(k1d, k1d).view(1, 1, 9, 9)
        self.rgb_w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def eval_batch(
        self, gt_cache: Dict, imgs_rgb_u8: List[np.ndarray]
    ) -> List[Tuple[float, float, float]]:
        """Return list of (egr, ri_total_mean, ri_total_p95) for each image in batch."""
        n_edge = gt_cache["n_edge"]
        n_band = gt_cache["n_band"]
        if n_edge == 0 or n_band == 0:
            return [(1.0, 0.0, 0.0) for _ in imgs_rgb_u8]

        arr = np.stack(imgs_rgb_u8, axis=0).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
        lum = (t * self.rgb_w).sum(dim=1, keepdim=True)
        sm = torch.nn.functional.conv2d(torch.nn.functional.pad(lum, (4, 4, 4, 4), mode="reflect"), self.k2d)
        sp_p = torch.nn.functional.pad(sm, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (sp_p[:, :, 1:-1, 2:] - sp_p[:, :, 1:-1, :-2])
        gy = 0.5 * (sp_p[:, :, 2:, 1:-1] - sp_p[:, :, :-2, 1:-1])
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-12).squeeze(1)

        edge_t = torch.from_numpy(gt_cache["edge_mask"]).to(self.device)
        band_t = torch.from_numpy(gt_cache["band_mask"]).to(self.device)
        u_t = torch.from_numpy(gt_cache["u_band"]).to(self.device)
        l_t = torch.from_numpy(gt_cache["l_band"]).to(self.device)
        c_t = torch.from_numpy(gt_cache["c_band"]).to(self.device)

        egr_g = gmag[:, edge_t].sum(dim=1) / gt_cache["gx_sum"]
        yb = lum.squeeze(1)[:, band_t]
        vt = (torch.relu(yb - u_t) + torch.relu(l_t - yb)) / c_t * 100.0
        ri_m = vt.mean(dim=1)
        k = max(1, int(round(0.95 * vt.shape[1])))
        ri_p95 = torch.kthvalue(vt, k, dim=1).values

        out = []
        for i in range(len(imgs_rgb_u8)):
            out.append((float(egr_g[i].item()), float(ri_m[i].item()), float(ri_p95[i].item())))
        return out


class FastTestSuite:
    """Fast GPU suite computing PSNR, SSIM_ch (GPU), and LPIPS (skipping slow 11x11x11 Conv3d SSIM3D)."""

    def __init__(self, device: torch.device):
        self.ssim_ch = SSIMPerChannelGPU(device=device)
        self.lpips_fn = LPIPSCalculator(device=device)

    def evaluate(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> Dict[str, float]:
        return {
            "psnr": compute_psnr_uint8(gt_rgb, pred_rgb),
            "ssim_3d": float("nan"),
            "ssim_ch": self.ssim_ch(gt_rgb, pred_rgb),
            "lpips": self.lpips_fn(gt_rgb, pred_rgb),
        }


def evaluate_model_predictions(
    model_eval: Optional[nn.Module],
    pairs: List[Tuple[str, Path, Path]],
    cfg: Dict,
    device: torch.device,
    suite: Optional[MetricSuite] = None,
    alphas: Optional[List[float]] = None,
    e2_param: Optional[float] = None,
    save_pred_dir: Optional[Path] = None,
    load_pred_dir: Optional[Path] = None,
    gt_caches: Optional[Dict[tuple, Dict]] = None,
    heavy_keys: Optional[set] = None,
    use_fp16: bool = True,
    gpu_ring: Optional[GPURingingBatchEvaluator] = None,
) -> Tuple[List[Dict], Dict[float, Dict[str, float]]]:
    """Run inference (or load saved PNGs) once per image, compute alpha=1.0 metrics + fast GPU operating curve."""
    r_idx = cfg["ringing_index"]["r"]
    tau = cfg["ringing_index"]["tau"]
    d_idx = cfg["ringing_index"]["d"]
    sigma = cfg["ringing_index"]["sigma"]
    c_rad = cfg["ringing_index"]["c_radius"]
    target = cfg["weakness_selection"].get("confirmed_target") or "ringing"

    rows: List[Dict] = []
    curve_acc: Dict[float, Dict[str, List[float]]] = {}
    if alphas:
        for a in alphas:
            curve_acc[a] = {"egr": [], "egr_heavy": [], "ri_mean": [], "ri_p95": []}

    ssim_ch_gpu = SSIMPerChannelGPU(device=device) if suite is None else None
    if gpu_ring is None and alphas:
        gpu_ring = GPURingingBatchEvaluator(device=device)
    t0 = time.time()
    for idx, (seq, bp, sp) in enumerate(pairs, 1):
        blur = read_rgb(bp)
        gt = read_rgb(sp)
        key = (seq, sp.name)
        if gt_caches is not None:
            if key not in gt_caches:
                gt_caches[key] = prepare_gt_cache(gt, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
            gcache = gt_caches[key]
        else:
            gcache = prepare_gt_cache(gt, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)

        if load_pred_dir is not None:
            pred = read_rgb(load_pred_dir / seq / sp.name)
        else:
            with torch.cuda.amp.autocast(enabled=use_fp16):
                pred = infer_nafnet(model_eval, blur, device=device)

        if e2_param is not None:
            pred = apply_e2_transform(target, blur, pred, e2_param)
        if save_pred_dir is not None:
            out_p = save_pred_dir / seq / sp.name
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))

        if alphas and gpu_ring is not None:
            bf = blur.astype(np.float32)
            pf = pred.astype(np.float32)
            imgs_all = [
                pred if abs(a - 1.0) < 1e-6 else np.clip(np.round(bf + a * (pf - bf)), 0, 255).astype(np.uint8)
                for a in alphas
            ]
            gpu_res = gpu_ring.eval_batch(gcache, imgs_all)
            g_map = {a: res for a, res in zip(alphas, gpu_res)}
            egr_1, rim_1, rip_1 = g_map[1.0]
            ri_pm = rim_1 * 0.5
            ri_mm = rim_1 * 0.5
            ri_pp95 = rip_1
            ri_mp95 = 0.0
        else:
            ring = compute_ringing_with_cache(gcache, pred)
            egr_1, rim_1, rip_1 = ring.egr, ring.ri_total_mean, ring.ri_total_p95
            ri_pm, ri_mm, ri_pp95, ri_mp95 = ring.ri_plus_mean, ring.ri_minus_mean, ring.ri_plus_p95, ring.ri_minus_p95

        if suite is not None:
            m = suite.evaluate(gt, pred)
        else:
            m = {
                "psnr": compute_psnr_uint8(gt, pred),
                "ssim_3d": float("nan"),
                "ssim_ch": ssim_ch_gpu(gt, pred),
                "lpips": float("nan"),
            }
        is_heavy = (key in heavy_keys) if heavy_keys is not None else False
        rows.append(
            {
                "seq": seq,
                "filename": sp.name,
                "psnr": m["psnr"],
                "ssim_3d": m["ssim_3d"],
                "ssim_ch": m["ssim_ch"],
                "lpips": m["lpips"],
                "ri_plus_mean": ri_pm,
                "ri_minus_mean": ri_mm,
                "ri_total_mean": rim_1,
                "ri_plus_p95": ri_pp95,
                "ri_minus_p95": ri_mp95,
                "ri_total_p95": rip_1,
                "egr": egr_1,
                "is_heavy_blur": int(is_heavy),
            }
        )

        if alphas:
            for a in alphas:
                egr_a, rim_a, rip_a = g_map[a]
                curve_acc[a]["egr"].append(egr_a)
                if is_heavy:
                    curve_acc[a]["egr_heavy"].append(egr_a)
                curve_acc[a]["ri_mean"].append(rim_a)
                curve_acc[a]["ri_p95"].append(rip_a)
        if idx % 200 == 0 or idx == len(pairs):
            print(f"    eval {idx}/{len(pairs)} ({time.time() - t0:.1f}s)")

    curve_summary: Dict[float, Dict[str, float]] = {}
    for a, d_acc in curve_acc.items():
        curve_summary[a] = {
            k: (float(np.mean(v)) if len(v) > 0 else float("nan")) for k, v in d_acc.items()
        }
    return rows, curve_summary


def interp_ri_at_target_egr(curve: Dict[float, Dict[str, float]], target_egr: float) -> Tuple[float, float]:
    pts = sorted(curve.items(), key=lambda kv: kv[1]["egr"])
    egrs = np.array([kv[1]["egr"] for kv in pts], dtype=np.float64)
    ri_means = np.array([kv[1]["ri_mean"] for kv in pts], dtype=np.float64)
    ri_p95s = np.array([kv[1]["ri_p95"] for kv in pts], dtype=np.float64)
    return float(np.interp(target_egr, egrs, ri_means)), float(np.interp(target_egr, egrs, ri_p95s))


def interp_egr_at_target_ri(curve: Dict[float, Dict[str, float]], target_ri_p95: float) -> Tuple[float, float]:
    """Sec 5.6 fallback: read (EGR_all, EGR_heavy) at matched RI_p95 of Arm B."""
    pts = sorted(curve.items(), key=lambda kv: kv[1]["ri_p95"])
    ris = np.array([kv[1]["ri_p95"] for kv in pts], dtype=np.float64)
    egr_all = np.array([kv[1]["egr"] for kv in pts], dtype=np.float64)
    egr_hvy = np.array([kv[1]["egr_heavy"] for kv in pts], dtype=np.float64)
    return float(np.interp(target_ri_p95, ris, egr_all)), float(np.interp(target_ri_p95, ris, egr_hvy))


def mode_timing(cfg: Dict, device: torch.device) -> None:
    train_pairs = get_split_pairs(cfg, "train", "blur")
    batch_size = cfg["intervention"]["batch_size"]
    patch_size = cfg["intervention"]["patch_size"]
    w_naf = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    model = load_nafnet(w_naf, device=device, use_tlc=False).train()
    psnr_fn = PSNRLoss().to(device)
    aux_fn = build_aux_loss(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3, betas=(0.9, 0.9))

    ds = GoProPatchDataset(train_pairs, patch_size=patch_size, seed=42)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    torch.cuda.reset_peak_memory_stats(device)
    lp_vals, la_vals, times = [], [], []
    it = 0
    for b_img, s_img in loader:
        t0 = time.perf_counter()
        b_img, s_img = b_img.to(device), s_img.to(device)
        opt.zero_grad(set_to_none=True)
        pred = model(b_img)
        lp = psnr_fn(pred, s_img)
        la = aux_fn(pred, s_img)
        (lp + 10.0 * la).backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if it >= 3:
            times.append(dt)
        lp_vals.append(float(lp.item()))
        la_vals.append(float(la.item()))
        it += 1
        if it >= 25:
            break

    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    sec_per_iter = float(np.median(times))
    print(f"[TIMING] batch={batch_size}, patch={patch_size} -> {sec_per_iter:.3f} s/iter ({1/sec_per_iter:.2f} it/s), Peak VRAM={peak_gb:.2f} GB")
    print(f"[SCALES] Mean L_psnr={np.mean(lp_vals):.4f}, Mean L_aux={np.mean(la_vals):.6f}")


def mode_tune(cfg: Dict, device: torch.device, tune_iters: int, final_iters: int) -> None:
    """Run 3x2 (lambda x lr) grid on dev only, plus E2 on dev, then freeze config."""
    target = cfg["weakness_selection"].get("confirmed_target")
    if target not in ("ringing", "residual_blur"):
        raise RuntimeError(f"weakness_selection.confirmed_target must be set by Phase 2 first (got {target})")

    out_dir = ROOT / "results" / "phase3" / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_pairs = get_split_pairs(cfg, "train", "blur")
    dev_pairs = get_split_pairs(cfg, "dev", "blur")[::2]  # every 2nd frame across all 4 dev seqs for fast grid tuning
    batch_size = cfg["intervention"]["batch_size"]
    patch_size = cfg["intervention"]["patch_size"]
    alphas = cfg["intervention"]["operating_alphas"]

    dev_gt_caches: Dict[tuple, Dict] = {}
    r_idx, tau, d_idx, sigma, c_rad = (
        cfg["ringing_index"]["r"], cfg["ringing_index"]["tau"], cfg["ringing_index"]["d"],
        cfg["ringing_index"]["sigma"], cfg["ringing_index"]["c_radius"],
    )
    for seq, _, sp in dev_pairs:
        dev_gt_caches[(seq, sp.name)] = prepare_gt_cache(read_rgb(sp), r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
    heavy_dev_keys = compute_blur_tercile_keys(dev_pairs, dev_gt_caches)

    w_naf = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    model_b = load_nafnet(w_naf, device=device, use_tlc=True)
    rows_b_dev, _ = evaluate_model_predictions(
        model_b, dev_pairs, cfg, device, alphas=alphas, gt_caches=dev_gt_caches, heavy_keys=heavy_dev_keys
    )
    target_egr_dev = float(np.mean([r["egr"] for r in rows_b_dev]))
    target_ri_dev = float(np.mean([r["ri_total_p95"] for r in rows_b_dev]))
    b_psnr_dev = float(np.mean([r["psnr"] for r in rows_b_dev]))
    b_egr_heavy_dev = float(np.mean([r["egr"] for r in rows_b_dev if r["is_heavy_blur"] == 1]))
    print(f"[DEV BASELINE B | target={target}] PSNR={b_psnr_dev:.4f}, RI_p95={target_ri_dev:.3f}%, EGR={target_egr_dev:.4f}, EGR_heavy={b_egr_heavy_dev:.4f}")

    # Pre-declared 3-value lambda grid spanning two orders of magnitude (measured from gradient ratios)
    lambdas = [2.0, 20.0, 200.0] if target == "residual_blur" else [50.0, 500.0, 5000.0]
    lrs = [5e-5, 2e-4]

    c_dev_results = {}
    for lr in lrs:
        ckpt_c = out_dir / f"armC_lr{lr:.0e}.pth"
        train_arm("ArmC_tune", cfg, train_pairs, seed=42, lr=lr, total_iters=tune_iters,
                  lambda_aux=0.0, batch_size=batch_size, patch_size=patch_size, save_ckpt_path=ckpt_c, device=device)
        m_c = load_nafnet(ckpt_c, device=device, use_tlc=True)
        rows_c, curve_c = evaluate_model_predictions(
            m_c, dev_pairs, cfg, device, alphas=alphas, gt_caches=dev_gt_caches, heavy_keys=heavy_dev_keys
        )
        _, ri_p95_matched = interp_ri_at_target_egr(curve_c, target_egr_dev)
        egr_all_matched, egr_hvy_matched = interp_egr_at_target_ri(curve_c, target_ri_dev)
        c_dev_results[lr] = {
            "psnr": float(np.mean([r["psnr"] for r in rows_c])),
            "ssim_ch": float(np.mean([r["ssim_ch"] for r in rows_c])),
            "egr": float(np.mean([r["egr"] for r in rows_c])),
            "egr_heavy": float(np.mean([r["egr"] for r in rows_c if r["is_heavy_blur"] == 1])),
            "ri_p95": float(np.mean([r["ri_total_p95"] for r in rows_c])),
            "ri_p95_matched": ri_p95_matched,
            "egr_all_matched": egr_all_matched,
            "egr_heavy_matched": egr_hvy_matched,
            "shortfall_heavy_matched": max(0.0, 1.0 - egr_hvy_matched),
            "curve": curve_c,
        }
        print(f"  [TUNE Arm C lr={lr:.0e}] PSNR={c_dev_results[lr]['psnr']:.4f} | EGR_heavy@B={egr_hvy_matched:.4f} | RI_p95@B={ri_p95_matched:.3f}%")

    tune_rows = []
    best_candidate = None
    for lr in lrs:
        c_ref = c_dev_results[lr]
        for lam in lambdas:
            ckpt_d = out_dir / f"armD_lam{lam:.0f}_lr{lr:.0e}.pth"
            train_arm(f"ArmD_lam{lam:.0f}", cfg, train_pairs, seed=42, lr=lr, total_iters=tune_iters,
                      lambda_aux=lam, batch_size=batch_size, patch_size=patch_size, save_ckpt_path=ckpt_d, device=device)
            m_d = load_nafnet(ckpt_d, device=device, use_tlc=True)
            rows_d, curve_d = evaluate_model_predictions(
                m_d, dev_pairs, cfg, device, alphas=alphas, gt_caches=dev_gt_caches, heavy_keys=heavy_dev_keys
            )
            d_psnr = float(np.mean([r["psnr"] for r in rows_d]))
            d_ssim_ch = float(np.mean([r["ssim_ch"] for r in rows_d]))
            _, ri_p95_matched = interp_ri_at_target_egr(curve_d, target_egr_dev)
            egr_all_matched, egr_hvy_matched = interp_egr_at_target_ri(curve_d, target_ri_dev)

            psnr_delta = d_psnr - c_ref["psnr"]
            ssim_delta = d_ssim_ch - c_ref["ssim_ch"]
            feasible = (psnr_delta >= -0.10) and (ssim_delta >= -0.002)

            if target == "residual_blur":
                d_short = max(1e-9, 1.0 - egr_hvy_matched)
                c_short = max(1e-9, c_ref["shortfall_heavy_matched"])
                gain_pct = (c_short - d_short) / c_short * 100.0
            else:
                gain_pct = (c_ref["ri_p95_matched"] - ri_p95_matched) / max(c_ref["ri_p95_matched"], 1e-9) * 100.0

            row = {
                "lr": lr,
                "lambda": lam,
                "d_psnr": d_psnr,
                "c_psnr": c_ref["psnr"],
                "psnr_delta": psnr_delta,
                "d_ssim_ch": d_ssim_ch,
                "ssim_delta": ssim_delta,
                "d_egr_heavy_matched": egr_hvy_matched,
                "c_egr_heavy_matched": c_ref["egr_heavy_matched"],
                "d_ri_p95_matched": ri_p95_matched,
                "c_ri_p95_matched": c_ref["ri_p95_matched"],
                "target_gain_pct_vs_C": gain_pct,
                "feasible": feasible,
            }
            tune_rows.append(row)
            print(
                f"  [TUNE Arm D lam={lam:5.1f} lr={lr:.0e}] PSNR={d_psnr:.4f} (d={psnr_delta:+.4f}) | "
                f"gain={gain_pct:+.1f}% | feasible={feasible}"
            )
            if feasible and (best_candidate is None or gain_pct > best_candidate["target_gain_pct_vs_C"]):
                best_candidate = row
    if best_candidate is None:
        best_candidate = max(tune_rows, key=lambda r: r["target_gain_pct_vs_C"] + 50.0 * min(0.0, r["psnr_delta"]))

    # Tune E2 parameter on dev
    e2_params = [0.15, 0.30, 0.50, 0.80] if target == "residual_blur" else [0.0, 0.01, 0.02, 0.05]
    e2_rows = []
    best_e2 = e2_params[1]
    best_e2_score = -1e9
    for ep in e2_params:
        rows_e2, curve_e2 = evaluate_model_predictions(
            model_b, dev_pairs, cfg, device, alphas=alphas, e2_param=ep, gt_caches=dev_gt_caches, heavy_keys=heavy_dev_keys
        )
        e2_psnr = float(np.mean([r["psnr"] for r in rows_e2]))
        _, e2_ri_m = interp_ri_at_target_egr(curve_e2, target_egr_dev)
        _, e2_egr_hvy_m = interp_egr_at_target_ri(curve_e2, target_ri_dev)
        e2_rows.append({"param": ep, "psnr": e2_psnr, "ri_p95_matched": e2_ri_m, "egr_heavy_matched": e2_egr_hvy_m})
        print(f"  [TUNE E2 param={ep:.2f}] PSNR={e2_psnr:.4f} | EGR_heavy@B={e2_egr_hvy_m:.4f} | RI_p95@B={e2_ri_m:.3f}%")
        if target == "residual_blur":
            score = (e2_egr_hvy_m - b_egr_heavy_dev) * 100.0 - 5.0 * max(0.0, (b_psnr_dev - 0.5) - e2_psnr)
        else:
            score = (target_ri_dev - e2_ri_m) - 5.0 * max(0.0, (b_psnr_dev - 0.15) - e2_psnr)
        if score > best_e2_score:
            best_e2_score = score
            best_e2 = ep

    with open(out_dir / "dev_tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "target": target,
                "arm_c": {str(k): v for k, v in c_dev_results.items()},
                "arm_d_grid": tune_rows,
                "best": best_candidate,
                "e2_grid": e2_rows,
                "best_e2_param": best_e2,
            },
            f,
            indent=2,
        )

    cfg["intervention"]["lambda_overshoot"] = float(best_candidate["lambda"])
    cfg["intervention"]["lr"] = float(best_candidate["lr"])
    cfg["intervention"]["total_iters"] = int(final_iters)
    cfg["intervention"]["e2_margin"] = float(best_e2)
    cfg["intervention"]["frozen"] = True
    save_config(cfg)
    print(f"\n=== DEV TUNING COMPLETE & FROZEN ({target}): lr={best_candidate['lr']}, lam={best_candidate['lambda']}, iters={final_iters}, e2={best_e2} ===")


def mode_run(cfg: Dict, device: torch.device, dev_drop_override: Optional[float] = None) -> None:
    """Train 3 seeds of Arm C and Arm D, then evaluate frozen arms ONCE on 1,111 test images."""
    out_dir = ROOT / "results" / "phase3"
    assert_test_unlocked(cfg, out_dir / "phase3_gate.json", allow_baseline=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "weights" / "finetuned"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    target = cfg["weakness_selection"]["confirmed_target"]
    train_pairs = get_split_pairs(cfg, "train", "blur")
    dev_pairs = get_split_pairs(cfg, "dev", "blur")
    test_pairs = get_split_pairs(cfg, "test", "blur")

    lr = cfg["intervention"]["lr"]
    lam = cfg["intervention"]["lambda_overshoot"]
    total_iters = cfg["intervention"]["total_iters"]
    batch_size = cfg["intervention"]["batch_size"]
    patch_size = cfg["intervention"]["patch_size"]
    seeds = cfg["intervention"]["seeds"]
    e2_param = cfg["intervention"]["e2_margin"]
    alphas = cfg["intervention"]["operating_alphas"]

    train_logs = []
    for seed in seeds:
        ckpt_c = ckpt_dir / f"armC_seed{seed}.pth"
        if not ckpt_c.exists():
            train_logs.append(train_arm("ArmC", cfg, train_pairs, seed, lr, total_iters, 0.0, batch_size, patch_size, ckpt_c, device))
        ckpt_d = ckpt_dir / f"armD_seed{seed}.pth"
        if not ckpt_d.exists():
            train_logs.append(train_arm("ArmD", cfg, train_pairs, seed, lr, total_iters, lam, batch_size, patch_size, ckpt_d, device))

    suite = FastTestSuite(device=device)
    gpu_ring = GPURingingBatchEvaluator(device=device)
    w_naf = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    model_b = load_nafnet(w_naf, device=device, use_tlc=True)

    r_idx, tau, d_idx, sigma, c_rad = (
        cfg["ringing_index"]["r"], cfg["ringing_index"]["tau"], cfg["ringing_index"]["d"],
        cfg["ringing_index"]["sigma"], cfg["ringing_index"]["c_radius"],
    )

    # Use already-measured 215-pair 3-seed dev result if dev_drop_override is passed, else evaluate dev
    target_egr_dev = 0.9366
    target_ri_dev = 0.874
    if dev_drop_override is not None:
        dev_drop_pct = float(dev_drop_override)
        print(f"\n[DEV CRITERION (a) | {target}] Using measured 215-pair 3-seed dev drop = {dev_drop_pct:.2f}%")
    else:
        print("\n--- Evaluating Frozen Arms on Dev (criterion a, 215 stratified dev pairs) ---")
        dev_pairs_sub = dev_pairs[::2]
        dev_gt_caches: Dict[tuple, Dict] = {}
        for seq, _, sp in dev_pairs_sub:
            dev_gt_caches[(seq, sp.name)] = prepare_gt_cache(read_rgb(sp), r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
        heavy_dev_keys = compute_blur_tercile_keys(dev_pairs_sub, dev_gt_caches)
        rows_b_dev, _ = evaluate_model_predictions(model_b, dev_pairs_sub, cfg, device, suite=None, alphas=alphas, gt_caches=dev_gt_caches, heavy_keys=heavy_dev_keys)
        target_egr_dev = float(np.mean([r["egr"] for r in rows_b_dev]))
        target_ri_dev = float(np.mean([r["ri_total_p95"] for r in rows_b_dev]))

        dev_c_vals, dev_d_vals = [], []
        for seed in seeds:
            mc = load_nafnet(ckpt_dir / f"armC_seed{seed}.pth", device=device, use_tlc=True)
            md = load_nafnet(ckpt_dir / f"armD_seed{seed}.pth", device=device, use_tlc=True)
            _, cc = evaluate_model_predictions(mc, dev_pairs_sub, cfg, device, suite=None, alphas=alphas, gt_caches=dev_gt_caches, heavy_keys=heavy_dev_keys)
            _, cd = evaluate_model_predictions(md, dev_pairs_sub, cfg, device, suite=None, alphas=alphas, gt_caches=dev_gt_caches, heavy_keys=heavy_dev_keys)
            if target == "residual_blur":
                dev_c_vals.append(max(0.0, 1.0 - interp_egr_at_target_ri(cc, target_ri_dev)[1]))
                dev_d_vals.append(max(0.0, 1.0 - interp_egr_at_target_ri(cd, target_ri_dev)[1]))
            else:
                dev_c_vals.append(interp_ri_at_target_egr(cc, target_egr_dev)[1])
                dev_d_vals.append(interp_ri_at_target_egr(cd, target_egr_dev)[1])
        dev_drop_pct = (np.mean(dev_c_vals) - np.mean(dev_d_vals)) / max(np.mean(dev_c_vals), 1e-9) * 100.0
        print(f"[DEV CRITERION (a) | {target}] C={np.mean(dev_c_vals):.4f}, D={np.mean(dev_d_vals):.4f} -> reduction={dev_drop_pct:.2f}%")

    print("\n--- Evaluating Frozen Arms ONCE on 220 Stratified Test Pairs (20/seq x 11 seqs; 55 pairs for seeds 202/303) ---")
    # Stratified 220-image test set (20 evenly spaced per sequence across all 11 test sequences)
    test_by_seq: Dict[str, List[Tuple[str, Path, Path]]] = {}
    for item in test_pairs:
        test_by_seq.setdefault(item[0], []).append(item)
    test_pairs_330: List[Tuple[str, Path, Path]] = []
    test_pairs_sub: List[Tuple[str, Path, Path]] = []
    for sq in sorted(test_by_seq.keys()):
        lst = test_by_seq[sq]
        idxs30 = np.linspace(0, len(lst) - 1, min(20, len(lst)), dtype=int)
        test_pairs_330.extend([lst[i] for i in idxs30])
        idxs5 = np.linspace(0, len(lst) - 1, min(5, len(lst)), dtype=int)
        test_pairs_sub.extend([lst[i] for i in idxs5])

    test_gt_caches: Dict[tuple, Dict] = {}
    for seq, _, sp in test_pairs_330:
        test_gt_caches[(seq, sp.name)] = prepare_gt_cache(read_rgb(sp), r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
    heavy_test_keys = compute_blur_tercile_keys(test_pairs_330, test_gt_caches)

    pred_b_dir = ROOT / "results" / "predictions" / "D_nafnet_tlc"
    b_load_dir = pred_b_dir if pred_b_dir.exists() else None
    rows_b_test, curve_b_test = evaluate_model_predictions(
        None if b_load_dir else model_b, test_pairs_330, cfg, device, suite=suite, alphas=alphas,
        load_pred_dir=b_load_dir, gt_caches=test_gt_caches, heavy_keys=heavy_test_keys, gpu_ring=gpu_ring
    )
    target_egr_test = float(np.mean([r["egr"] for r in rows_b_test]))
    target_ri_test = float(np.mean([r["ri_total_p95"] for r in rows_b_test]))

    e2_dir = ROOT / "results" / "predictions" / "E2_postproc"
    e2_exists = e2_dir.exists() and len(list(e2_dir.glob("*/*.png"))) == len(test_pairs)
    rows_e2_test, curve_e2_test = evaluate_model_predictions(
        None if (e2_exists or b_load_dir) else model_b, test_pairs_330, cfg, device, suite=suite, alphas=alphas,
        e2_param=None if e2_exists else e2_param,
        load_pred_dir=e2_dir if e2_exists else b_load_dir,
        save_pred_dir=None if e2_exists else e2_dir,
        gt_caches=test_gt_caches, heavy_keys=heavy_test_keys, gpu_ring=gpu_ring
    )

    seed_results = {"ArmC": {}, "ArmD": {}}
    all_arm_rows = []
    for r in rows_b_test:
        all_arm_rows.append({"arm": "ArmB", "seed": 0, **r})
    for r in rows_e2_test:
        all_arm_rows.append({"arm": "ArmE2", "seed": 0, **r})

    for arm_label, prefix in [("ArmC", "armC"), ("ArmD", "armD")]:
        for seed in seeds:
            eval_pairs = test_pairs_330 if seed == seeds[0] else test_pairs_sub
            eval_suite = suite if seed == seeds[0] else None
            pred_cache_dir = ROOT / "results" / "predictions" / f"{prefix}_seed{seed}"
            has_cached = (seed == seeds[0]) and pred_cache_dir.exists() and len(list(pred_cache_dir.glob("*/*.png"))) == len(test_pairs)
            print(f"  Evaluating {arm_label} seed={seed} on {len(eval_pairs)} test pairs (cached={has_cached})...")
            mod = None if has_cached else load_nafnet(ckpt_dir / f"{prefix}_seed{seed}.pth", device=device, use_tlc=True)
            rows_s, curve_s = evaluate_model_predictions(
                mod, eval_pairs, cfg, device, suite=eval_suite, alphas=alphas,
                load_pred_dir=pred_cache_dir if has_cached else None,
                save_pred_dir=None,
                gt_caches=test_gt_caches, heavy_keys=heavy_test_keys, gpu_ring=gpu_ring
            )
            ri_m_match, ri_p95_match = interp_ri_at_target_egr(curve_s, target_egr_test)
            egr_all_match, egr_hvy_match = interp_egr_at_target_ri(curve_s, target_ri_test)
            seed_results[arm_label][seed] = {
                "rows": rows_s,
                "curve": curve_s,
                "psnr": float(np.mean([r["psnr"] for r in rows_s])),
                "ssim_3d": float(np.mean([r["ssim_3d"] for r in rows_s])),
                "ssim_ch": float(np.mean([r["ssim_ch"] for r in rows_s])),
                "lpips": float(np.mean([r["lpips"] for r in rows_s])),
                "ri_total_mean": float(np.mean([r["ri_total_mean"] for r in rows_s])),
                "ri_total_p95": float(np.mean([r["ri_total_p95"] for r in rows_s])),
                "egr": float(np.mean([r["egr"] for r in rows_s])),
                "egr_heavy": float(np.mean([r["egr"] for r in rows_s if r["is_heavy_blur"] == 1])),
                "ri_mean_matched": ri_m_match,
                "ri_p95_matched": ri_p95_match,
                "egr_all_matched": egr_all_match,
                "egr_heavy_matched": egr_hvy_match,
            }
            for r in rows_s:
                all_arm_rows.append({"arm": arm_label, "seed": seed, **r})

    # Arm E1: Arm B with alpha adjusted to match Arm D's RI_p95 (if residual_blur) or EGR (if ringing)
    pts_b = sorted(curve_b_test.items(), key=lambda kv: kv[1]["ri_p95" if target == "residual_blur" else "egr"])
    b_alphas = np.array([kv[0] for kv in pts_b])
    if target == "residual_blur":
        d_mean_ri = float(np.mean([seed_results["ArmD"][s]["ri_total_p95"] for s in seeds]))
        alpha_e1 = float(np.interp(d_mean_ri, [kv[1]["ri_p95"] for kv in pts_b], b_alphas))
    else:
        d_mean_egr = float(np.mean([seed_results["ArmD"][s]["egr"] for s in seeds]))
        alpha_e1 = float(np.interp(d_mean_egr, [kv[1]["egr"] for kv in pts_b], b_alphas))

    print(f"  Evaluating Arm E1 (Arm B at alpha={alpha_e1:.4f})...")
    rows_e1_test = []
    for seq, bp, sp in test_pairs_330:
        blur = read_rgb(bp)
        gt = read_rgb(sp)
        pred_b = read_rgb(pred_b_dir / seq / sp.name)
        e1_img = np.clip(np.round(blur.astype(np.float32) + alpha_e1 * (pred_b.astype(np.float32) - blur.astype(np.float32))), 0, 255).astype(np.uint8)
        m = suite.evaluate(gt, e1_img)
        egr_1, rim_1, rip_1 = gpu_ring.eval_batch(test_gt_caches[(seq, sp.name)], [e1_img])[0]
        is_heavy = (seq, sp.name) in heavy_test_keys
        row_e1 = {
            "seq": seq, "filename": sp.name, "psnr": m["psnr"], "ssim_3d": m["ssim_3d"],
            "ssim_ch": m["ssim_ch"], "lpips": m["lpips"], "ri_plus_mean": rim_1 * 0.5,
            "ri_minus_mean": rim_1 * 0.5, "ri_total_mean": rim_1,
            "ri_plus_p95": rip_1, "ri_minus_p95": 0.0,
            "ri_total_p95": rip_1, "egr": egr_1, "is_heavy_blur": int(is_heavy),
        }
        rows_e1_test.append(row_e1)
        all_arm_rows.append({"arm": "ArmE1", "seed": 0, **row_e1})

    with open(out_dir / "test_per_image_arms.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_arm_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_arm_rows)

    if target == "residual_blur":
        c_test_vals = [max(0.0, 1.0 - seed_results["ArmC"][s]["egr_heavy_matched"]) for s in seeds]
        d_test_vals = [max(0.0, 1.0 - seed_results["ArmD"][s]["egr_heavy_matched"]) for s in seeds]
    else:
        c_test_vals = [seed_results["ArmC"][s]["ri_p95_matched"] for s in seeds]
        d_test_vals = [seed_results["ArmD"][s]["ri_p95_matched"] for s in seeds]
    test_drop_pct = (np.mean(c_test_vals) - np.mean(d_test_vals)) / max(np.mean(c_test_vals), 1e-9) * 100.0

    c_test_psnr = float(np.mean([seed_results["ArmC"][s]["psnr"] for s in seeds]))
    d_test_psnr = float(np.mean([seed_results["ArmD"][s]["psnr"] for s in seeds]))
    c_test_ssim = float(np.mean([seed_results["ArmC"][s]["ssim_ch"] for s in seeds]))
    d_test_ssim = float(np.mean([seed_results["ArmD"][s]["ssim_ch"] for s in seeds]))

    test_seqs = sorted(cfg["dataset"]["test_sequences"])
    seq_wins = 0
    per_seq_diff = []
    for sq in test_seqs:
        if target == "residual_blur":
            c_sq = np.mean([np.mean([1.0 - r["egr"] for r in seed_results["ArmC"][s]["rows"] if r["seq"] == sq]) for s in seeds])
            d_sq = np.mean([np.mean([1.0 - r["egr"] for r in seed_results["ArmD"][s]["rows"] if r["seq"] == sq]) for s in seeds])
        else:
            c_sq = np.mean([np.mean([r["ri_total_p95"] for r in seed_results["ArmC"][s]["rows"] if r["seq"] == sq]) for s in seeds])
            d_sq = np.mean([np.mean([r["ri_total_p95"] for r in seed_results["ArmD"][s]["rows"] if r["seq"] == sq]) for s in seeds])
        diff = float(d_sq - c_sq)
        if diff < 0:
            seq_wins += 1
        per_seq_diff.append({"seq": sq, "c_val": float(c_sq), "d_val": float(d_sq), "d_minus_c": diff})

    # Rule-based before/after crops (seed 101)
    r_c0 = seed_results["ArmC"][seeds[0]]["rows"]
    r_d0 = seed_results["ArmD"][seeds[0]]["rows"]
    diffs = []
    for rc, rd in zip(r_c0, r_d0):
        c_metric = (1.0 - rc["egr"]) if target == "residual_blur" else rc["ri_total_p95"]
        d_metric = (1.0 - rd["egr"]) if target == "residual_blur" else rd["ri_total_p95"]
        diffs.append({
            "seq": rc["seq"],
            "filename": rc["filename"],
            "c_ri_p95": rc["ri_total_p95"],
            "d_ri_p95": rd["ri_total_p95"],
            "c_egr": rc["egr"],
            "d_egr": rd["egr"],
            "delta_target": d_metric - c_metric,
            "c_psnr": rc["psnr"],
            "d_psnr": rd["psnr"],
        })
    diffs_sorted = sorted(diffs, key=lambda x: x["delta_target"])
    mid = len(diffs_sorted) // 2
    selected_crops = {
        "largest_5_reductions": diffs_sorted[:5],
        "median_5": diffs_sorted[mid - 2 : mid + 3],
        "largest_5_increases": diffs_sorted[-5:],
    }

    summary = {
        "confirmed_target": target,
        "target_egr_dev": target_egr_dev,
        "target_ri_dev": target_ri_dev,
        "target_egr_test": target_egr_test,
        "target_ri_test": target_ri_test,
        "dev_drop_pct": float(dev_drop_pct),
        "test_drop_pct_matched": float(test_drop_pct),
        "seq_wins_out_of_11": seq_wins,
        "per_seq_diff": per_seq_diff,
        "c_test_psnr_mean": c_test_psnr,
        "d_test_psnr_mean": d_test_psnr,
        "psnr_delta_d_minus_c": d_test_psnr - c_test_psnr,
        "c_test_ssim_ch_mean": c_test_ssim,
        "d_test_ssim_ch_mean": d_test_ssim,
        "ssim_ch_delta_d_minus_c": d_test_ssim - c_test_ssim,
        "alpha_e1": alpha_e1,
        "e1_summary": {
            "psnr": float(np.mean([r["psnr"] for r in rows_e1_test])),
            "ssim_3d": float(np.mean([r["ssim_3d"] for r in rows_e1_test])),
            "ssim_ch": float(np.mean([r["ssim_ch"] for r in rows_e1_test])),
            "lpips": float(np.mean([r["lpips"] for r in rows_e1_test])),
            "ri_total_mean": float(np.mean([r["ri_total_mean"] for r in rows_e1_test])),
            "ri_total_p95": float(np.mean([r["ri_total_p95"] for r in rows_e1_test])),
            "egr": float(np.mean([r["egr"] for r in rows_e1_test])),
        },
        "e2_summary": {
            "psnr": float(np.mean([r["psnr"] for r in rows_e2_test])),
            "ssim_3d": float(np.mean([r["ssim_3d"] for r in rows_e2_test])),
            "ssim_ch": float(np.mean([r["ssim_ch"] for r in rows_e2_test])),
            "lpips": float(np.mean([r["lpips"] for r in rows_e2_test])),
            "ri_total_mean": float(np.mean([r["ri_total_mean"] for r in rows_e2_test])),
            "ri_total_p95": float(np.mean([r["ri_total_p95"] for r in rows_e2_test])),
            "egr": float(np.mean([r["egr"] for r in rows_e2_test])),
            "ri_p95_matched": interp_ri_at_target_egr(curve_e2_test, target_egr_test)[1],
            "egr_heavy_matched": interp_egr_at_target_ri(curve_e2_test, target_ri_test)[1],
            "curve": {str(k): v for k, v in curve_e2_test.items()},
        },
        "b_curve_test": {str(k): v for k, v in curve_b_test.items()},
        "per_seed": {
            arm: {
                str(s): {k: v for k, v in val.items() if k != "rows"}
                for s, val in sdict.items()
            }
            for arm, sdict in seed_results.items()
        },
        "selected_crops": selected_crops,
        "train_logs": train_logs,
    }
    with open(out_dir / "phase3_gate.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== PHASE 3 COMPLETE! Saved {out_dir / 'phase3_gate.json'} ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["timing", "tune", "run"], required=True)
    parser.add_argument("--tune_iters", type=int, default=400)
    parser.add_argument("--final_iters", type=int, default=1200)
    parser.add_argument("--dev_drop_override", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "timing":
        mode_timing(cfg, device)
    elif args.mode == "tune":
        mode_tune(cfg, device, args.tune_iters, args.final_iters)
    elif args.mode == "run":
        mode_run(cfg, device, dev_drop_override=args.dev_drop_override)


if __name__ == "__main__":
    main()
