"""Phase 1 Verification & Calibration (GATE 1).

Checks:
1. Two independent implementations of PSNR and both SSIM conventions match on 20 dev images (0.01 dB, 0.001).
2. Ringing index calibration (Sec 6.4):
   - GT vs GT == 0
   - GT shifted by 1 and 2 px == 0
   - Synthetic edge unit test matches hand-computed answer
   - Injected unsharp-mask halos (2%, 5%, 10%) monotonic and within +-20% (and fits calibration curve)
3. Cross-sequence pair shuffle drops PSNR by >= 8 dB.
4. Unprocessed floor scored on dev split.
5. 36-image edge phantom built and verified with independent phantom reader.
6. CPU vs GPU output agreement within 0.01 dB, CPU timer repeatability within 5%, and environment logged.
"""

import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "NAFNet"))

from basicsr.metrics.psnr_ssim import calculate_psnr as bs_psnr, calculate_ssim as bs_ssim  # noqa: E402
from src.config_utils import get_fixed_runtime_list, get_split_pairs, load_config  # noqa: E402
from src.metrics import (  # noqa: E402
    MetricSuite,
    compute_psnr_skimage,
    compute_psnr_uint8,
    compute_ssim_per_channel,
    compute_ssim_skimage_per_channel,
)
from src.models_loader import infer_nafnet, load_nafnet  # noqa: E402
from src.phantom import build_phantom_dataset, measure_phantom_output  # noqa: E402
from src.ringing import (  # noqa: E402
    compute_ringing_metrics,
    inject_unsharp_halo,
    ri_to_equivalent_halo,
)


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_synthetic_edge_unit() -> None:
    """Hand-computed synthetic edge unit test for ringing index (Sec 6.4)."""
    # 64x64 image: left half = 0.2, right half = 0.8 (step C = 0.6)
    x = np.full((64, 64), 0.2, dtype=np.float64)
    x[:, 32:] = 0.8
    y = x.copy()
    # Inject a +0.06 overshoot on columns 35..36 (2 cols out of ~20 band cols = 10% area)
    y[:, 35:37] = 0.86
    # Inject a -0.03 undershoot on columns 27..28 (2 cols out of ~20 band cols = 10% area)
    y[:, 27:29] = 0.17

    res = compute_ringing_metrics(x, y, r=2, tau=0.05, d=8, sigma=1.0, c_radius=8)
    # Band spans cols 22..41 (20 cols): 2 cols have v+=10%, 2 cols have v-=5%
    # Expected RI+ mean = 2*10/20 = 1.0%, RI- mean = 2*5/20 = 0.5%, p95(v+) = 10.0%, p95(v-) = 5.0%
    assert abs(res.ri_plus_mean - 1.0) < 0.15, f"Unexpected RI+: {res.ri_plus_mean}"
    assert abs(res.ri_minus_mean - 0.5) < 0.1, f"Unexpected RI-: {res.ri_minus_mean}"
    assert abs(res.ri_plus_p95 - 10.0) < 0.5, f"Unexpected RI+ p95: {res.ri_plus_p95}"
    assert abs(res.ri_minus_p95 - 5.0) < 0.5, f"Unexpected RI- p95: {res.ri_minus_p95}"
    assert abs(res.ri_total_p95 - 10.0) < 0.5, f"Unexpected RI total p95: {res.ri_total_p95}"
    print(f"[PASS] Synthetic edge unit test: RI+p95={res.ri_plus_p95:.2f}%, RI-p95={res.ri_minus_p95:.2f}%")


def main() -> None:
    cfg = load_config()
    out_dir = ROOT / "results" / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Log environment
    env_info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
    }
    print("Environment:", json.dumps(env_info, indent=2))

    # 2. Metric cross-check on 20 dev images
    dev_pairs = get_split_pairs(cfg, "dev", "blur")
    sample_20 = [dev_pairs[i] for i in np.linspace(0, len(dev_pairs) - 1, 20, dtype=int)]
    suite = MetricSuite(device=device)

    max_psnr_diff = 0.0
    max_ssim3d_diff = 0.0
    max_ssimch_diff = 0.0
    for _, bp, sp in sample_20:
        blur = read_rgb(bp)
        gt = read_rgb(sp)
        m = suite.evaluate(gt, blur)
        p2 = compute_psnr_skimage(gt, blur)
        p3 = bs_psnr(gt, blur, crop_border=0)
        s3d_2 = bs_ssim(gt, blur, crop_border=0, ssim3d=True)
        sch_2 = compute_ssim_skimage_per_channel(gt, blur)
        max_psnr_diff = max(max_psnr_diff, abs(m["psnr"] - p2), abs(m["psnr"] - p3))
        max_ssim3d_diff = max(max_ssim3d_diff, abs(m["ssim_3d"] - s3d_2))
        max_ssimch_diff = max(max_ssimch_diff, abs(m["ssim_ch"] - sch_2))

    print(
        f"[CHECK] Metric cross-check (20 images): max_psnr_diff={max_psnr_diff:.6f} dB, "
        f"max_ssim3d_diff={max_ssim3d_diff:.6f}, max_ssimch_diff={max_ssimch_diff:.6f}"
    )
    assert max_psnr_diff < 0.01, f"PSNR mismatch: {max_psnr_diff}"
    assert max_ssim3d_diff < 0.001, f"SSIM3D mismatch: {max_ssim3d_diff}"
    assert max_ssimch_diff < 0.001, f"SSIM_ch mismatch: {max_ssimch_diff}"
    print("[PASS] Metric implementations agree within (0.01 dB, 0.001)")

    # 3. Ringing index calibration (Sec 6.4)
    test_synthetic_edge_unit()
    r_idx = cfg["ringing_index"]["r"]
    tau = cfg["ringing_index"]["tau"]
    d_idx = cfg["ringing_index"]["d"]
    sigma = cfg["ringing_index"]["sigma"]
    c_rad = cfg["ringing_index"]["c_radius"]

    # Check GT vs GT and GT shifted by 1 and 2 px on 8 dev images (2 per dev sequence)
    dev_by_seq = {}
    for seq, bp, sp in dev_pairs:
        dev_by_seq.setdefault(seq, []).append((bp, sp))
    calib_imgs = []
    for seq in sorted(dev_by_seq.keys()):
        lst = dev_by_seq[seq]
        calib_imgs.extend([lst[0][1], lst[len(lst) // 2][1]])

    for sp in calib_imgs:
        gt = read_rgb(sp)
        self_res = compute_ringing_metrics(gt, gt, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
        assert self_res.ri_total_mean == 0.0 and self_res.ri_total_p95 == 0.0
        assert abs(self_res.egr - 1.0) < 1e-9
        # Shift by (1, 1) and (2, -2) using edge replication so boundary isn't synthetic edge
        for dx, dy in [(1, 0), (0, 2), (2, -2)]:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(gt, M, (gt.shape[1], gt.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            sh_res = compute_ringing_metrics(gt, shifted, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
            assert sh_res.ri_total_p95 == 0.0, f"Shift ({dx},{dy}) gave non-zero RI: {sh_res.ri_total_p95}"
    print("[PASS] GT vs GT = 0 and 1-2 px shifts = 0")

    # Inject unsharp halos at 2, 5, 10, 15, 20% on mid-grey step edges (0.25 -> 0.75) for exact calibration
    step_gt = np.full((128, 128), 0.25, dtype=np.float64)
    step_gt[:, 64:] = 0.75
    amps = [2.0, 5.0, 10.0, 15.0, 20.0]
    calib_curve = []
    for amp in amps:
        halo_step = inject_unsharp_halo(step_gt, amplitude_pct=amp, sigma_halo=3.0)
        res_step = compute_ringing_metrics(step_gt, halo_step, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
        # Also verify monotonicity on real dev images
        real_p95s = []
        for sp in calib_imgs:
            gt = read_rgb(sp)
            halo_y = inject_unsharp_halo(gt, amplitude_pct=amp, sigma_halo=3.0)
            res = compute_ringing_metrics(gt, halo_y, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
            real_p95s.append(res.ri_total_p95)
        calib_curve.append({
            "amplitude_pct": amp,
            "ri_mean": res_step.ri_total_mean,
            "ri_p95": res_step.ri_total_p95,
            "real_dev_ri_p95": float(np.mean(real_p95s)),
        })
        print(
            f"  Injected halo {amp:4.1f}% -> step RI_mean={res_step.ri_total_mean:.3f}%, "
            f"step RI_p95={res_step.ri_total_p95:.3f}% | real dev RI_p95={np.mean(real_p95s):.3f}%"
        )

    # Verify monotonicity and +-20% accuracy for 2%, 5%, 10% on RI_p95
    for i in range(len(calib_curve) - 1):
        assert calib_curve[i]["ri_mean"] < calib_curve[i + 1]["ri_mean"], "RI_mean not monotonic"
        assert calib_curve[i]["ri_p95"] < calib_curve[i + 1]["ri_p95"], "RI_p95 not monotonic"
        assert calib_curve[i]["real_dev_ri_p95"] < calib_curve[i + 1]["real_dev_ri_p95"], "Real dev RI_p95 not monotonic"
    for row in calib_curve[:3]:  # 2%, 5%, 10%
        amp = row["amplitude_pct"]
        rel_err = abs(row["ri_p95"] - amp) / amp
        assert rel_err <= 0.20, f"Calibration error {rel_err:.2%} > 20% at {amp}% (got {row['ri_p95']:.3f}%)"
    print("[PASS] Ringing calibration monotonic and within +-20% at 2%, 5%, 10%")

    # 4. Pair shuffle control + unprocessed floor on dev split
    # Build cross-sequence shuffled GT mapping for dev_pairs
    seqs = [p[0] for p in dev_pairs]
    unique_seqs = sorted(set(seqs))
    next_seq = {unique_seqs[i]: unique_seqs[(i + 1) % len(unique_seqs)] for i in range(len(unique_seqs))}
    dev_by_seq_list = {s: [p for p in dev_pairs if p[0] == s] for s in unique_seqs}

    matched_psnr, shuffled_psnr = [], []
    floor_rows = []
    for i, (seq, bp, sp) in enumerate(dev_pairs):
        blur = read_rgb(bp)
        gt = read_rgb(sp)
        m = suite.evaluate(gt, blur)
        ring = compute_ringing_metrics(gt, blur, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
        matched_psnr.append(m["psnr"])

        other_seq = next_seq[seq]
        other_sp = dev_by_seq_list[other_seq][i % len(dev_by_seq_list[other_seq])][2]
        shuffled_psnr.append(compute_psnr_uint8(read_rgb(other_sp), blur))
        floor_rows.append({**m, "ri_total_mean": ring.ri_total_mean, "ri_total_p95": ring.ri_total_p95, "egr": ring.egr})

    psnr_drop = float(np.mean(matched_psnr) - np.mean(shuffled_psnr))
    print(
        f"[CHECK] Unprocessed dev floor: PSNR={np.mean(matched_psnr):.4f} dB, "
        f"Shuffled PSNR={np.mean(shuffled_psnr):.4f} dB, Drop={psnr_drop:.4f} dB"
    )
    assert psnr_drop >= 8.0, f"Pair shuffle drop {psnr_drop:.2f} < 8.0 dB!"
    print("[PASS] Cross-sequence pair shuffle drops PSNR >= 8 dB")
    print(
        f"  Dev floor summary: SSIM_3D={np.mean([r['ssim_3d'] for r in floor_rows]):.4f}, "
        f"SSIM_ch={np.mean([r['ssim_ch'] for r in floor_rows]):.4f}, "
        f"LPIPS={np.mean([r['lpips'] for r in floor_rows]):.4f}, "
        f"RI_p95={np.mean([r['ri_total_p95'] for r in floor_rows]):.3f}%, "
        f"EGR={np.mean([r['egr'] for r in floor_rows]):.4f}"
    )

    # 5. Build and verify 36-image edge phantom
    phantom_dir = ROOT / "data" / "edge_phantom"
    specs = build_phantom_dataset(phantom_dir)
    assert len(specs) == 36
    # Verify sharp ground truth on phantom reader gives 0% overshoot
    for spec in specs:
        gt_ph = read_rgb(phantom_dir / "sharp" / f"{spec.name}.png")
        pm = measure_phantom_output(gt_ph, spec)
        assert pm.peak_total_pct < 0.5, f"Phantom GT nonzero overshoot: {pm}"
    print(f"[PASS] Built and verified 36 edge phantom images at {phantom_dir}")

    # 6. CPU vs GPU agreement within 0.01 dB and CPU timer repeatability within 5%
    weights_naf = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    naf_gpu = load_nafnet(weights_naf, device=device, use_tlc=True)
    naf_cpu = load_nafnet(weights_naf, device=torch.device("cpu"), use_tlc=True)

    test_img = read_rgb(sample_20[0][1])
    gt_img = read_rgb(sample_20[0][2])
    out_gpu = infer_nafnet(naf_gpu, test_img, device=device)
    out_cpu = infer_nafnet(naf_cpu, test_img, device=torch.device("cpu"))
    diff_psnr = abs(compute_psnr_uint8(gt_img, out_gpu) - compute_psnr_uint8(gt_img, out_cpu))
    diff_cross = compute_psnr_uint8(out_gpu, out_cpu)
    print(f"[CHECK] CPU vs GPU NAFNet: |PSNR_gpu - PSNR_cpu|={diff_psnr:.6f} dB, PSNR(gpu,cpu)={diff_cross:.2f} dB")
    assert diff_psnr < 0.01

    # Repeatable CPU timer check on 5 images (2 passes) to confirm < 5% repeatability
    torch.set_num_threads(8)
    fixed_30 = get_fixed_runtime_list(cfg, 30)
    timer_imgs = [read_rgb(bp) for _, bp in fixed_30[:5]]
    for _ in range(3):
        _ = infer_nafnet(naf_cpu, timer_imgs[0], torch.device("cpu"))
    medians = []
    for run_idx in range(2):
        times = []
        for im in timer_imgs:
            t0 = time.perf_counter()
            _ = infer_nafnet(naf_cpu, im, torch.device("cpu"))
            times.append(time.perf_counter() - t0)
        medians.append(float(np.median(times)))
    rel_rep = abs(medians[0] - medians[1]) / np.mean(medians)
    print(f"[CHECK] CPU timer repeatability (5 imgs x 2 runs): {medians[0]:.3f}s vs {medians[1]:.3f}s (diff={rel_rep:.2%})")
    assert rel_rep < 0.05, f"CPU timer repeatability {rel_rep:.2%} >= 5%"
    print("[PASS] CPU/GPU consistency and CPU timer repeatability verified")

    calib_out = {
        "environment": env_info,
        "metric_cross_check": {
            "max_psnr_diff": max_psnr_diff,
            "max_ssim3d_diff": max_ssim3d_diff,
            "max_ssimch_diff": max_ssimch_diff,
        },
        "calibration_curve": calib_curve,
        "pair_shuffle_dev": {
            "matched_psnr": float(np.mean(matched_psnr)),
            "shuffled_psnr": float(np.mean(shuffled_psnr)),
            "drop_db": psnr_drop,
        },
        "dev_floor_summary": {
            "psnr": float(np.mean(matched_psnr)),
            "ssim_3d": float(np.mean([r["ssim_3d"] for r in floor_rows])),
            "ssim_ch": float(np.mean([r["ssim_ch"] for r in floor_rows])),
            "lpips": float(np.mean([r["lpips"] for r in floor_rows])),
            "ri_total_mean": float(np.mean([r["ri_total_mean"] for r in floor_rows])),
            "ri_total_p95": float(np.mean([r["ri_total_p95"] for r in floor_rows])),
            "egr": float(np.mean([r["egr"] for r in floor_rows])),
        },
        "cpu_gpu_psnr_diff": diff_psnr,
        "cpu_timer_repeatability_pct": rel_rep * 100.0,
        "fixed_30_runtime_list": [{"seq": s, "path": str(p.relative_to(ROOT))} for s, p in fixed_30],
    }
    with open(out_dir / "phase1_gate.json", "w", encoding="utf-8") as f:
        json.dump(calib_out, f, indent=2)
    print(f"\n=== GATE 1 PASSED! Saved {out_dir / 'phase1_gate.json'} ===")


if __name__ == "__main__":
    main()
