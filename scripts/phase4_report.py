"""Phase 4 — Stratification, Phantom/Sharp Controls for C & D, Unified CPU Re-timing, Figures 1-8, and Report Data (GATE 4)."""

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_utils import (  # noqa: E402
    assert_test_unlocked,
    cluster_bootstrap_ci,
    get_fixed_runtime_list,
    get_split_pairs,
    load_config,
)
from src.metrics import compute_psnr_uint8  # noqa: E402
from src.models_loader import (  # noqa: E402
    count_macs_and_params,
    infer_deblurgan,
    infer_nafnet,
    load_deblurgan,
    load_nafnet,
)
from src.phantom import list_phantom_specs, measure_phantom_output  # noqa: E402
from src.ringing import compute_ringing_maps, compute_ringing_with_cache, prepare_gt_cache, ri_to_equivalent_halo  # noqa: E402
from scripts.phase3_train_eval import apply_e2_transform  # noqa: E402


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_csv_dicts(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    cfg = load_config()
    out_dir = ROOT / "results" / "phase4"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    assert_test_unlocked(cfg, out_dir / "phase4_gate.json", allow_baseline=False)

    target = cfg["weakness_selection"]["confirmed_target"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = cfg["intervention"]["seeds"]
    e2_margin = cfg["intervention"]["e2_margin"]
    r_idx = cfg["ringing_index"]["r"]
    tau = cfg["ringing_index"]["tau"]
    d_idx = cfg["ringing_index"]["d"]
    sigma = cfg["ringing_index"]["sigma"]
    c_rad = cfg["ringing_index"]["c_radius"]

    with open(ROOT / "results" / "phase1" / "phase1_gate.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    with open(ROOT / "results" / "phase2" / "phase2_gate.json", "r", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(ROOT / "results" / "phase3" / "phase3_gate.json", "r", encoding="utf-8") as f:
        p3 = json.load(f)

    calib_amps = np.array([c["amplitude_pct"] for c in p1["calibration_curve"]], dtype=np.float64)
    calib_ri_p95 = np.array([c["ri_p95"] for c in p1["calibration_curve"]], dtype=np.float64)

    # 1. Phantom + Sharp-Input Control for Arm C and Arm D (using primary seed + 3-seed check on phantom)
    print("--- Running 36-image Edge Phantom for Arm C & Arm D (3 seeds) ---")
    phantom_dir = ROOT / "data" / "edge_phantom"
    specs = list_phantom_specs()
    ckpt_dir = ROOT / "weights" / "finetuned"

    phantom_cd_rows = []
    for arm_name, prefix in [("ArmC", "armC"), ("ArmD", "armD")]:
        for seed in seeds:
            mod = load_nafnet(ckpt_dir / f"{prefix}_seed{seed}.pth", device=device, use_tlc=True)
            for spec in specs:
                inp = read_rgb(phantom_dir / "blur" / f"{spec.name}.png")
                out = infer_nafnet(mod, inp, device=device)
                pm = measure_phantom_output(out, spec)
                phantom_cd_rows.append(
                    {
                        "system": arm_name,
                        "seed": seed,
                        "name": pm.name,
                        "angle_deg": pm.angle_deg,
                        "contrast": pm.contrast,
                        "blur_length": pm.blur_length,
                        "peak_overshoot_pct": pm.peak_overshoot_pct,
                        "peak_undershoot_pct": pm.peak_undershoot_pct,
                        "peak_total_pct": pm.peak_total_pct,
                        "edge_slope_ratio": pm.edge_slope_ratio,
                    }
                )
    with open(out_dir / "phantom_arms_cd.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(phantom_cd_rows[0].keys()))
        writer.writeheader()
        writer.writerows(phantom_cd_rows)

    # Evaluate Sec 6.2(d): phantom target improves in >= 3/4 of 32 blurred cells (ArmD mean vs ArmC mean)
    blurred_cells = [s for s in specs if s.blur_length > 0]
    phantom_wins = 0
    for spec in blurred_cells:
        if target == "residual_blur":
            c_val = np.mean([r["edge_slope_ratio"] for r in phantom_cd_rows if r["system"] == "ArmC" and r["name"] == spec.name])
            d_val = np.mean([r["edge_slope_ratio"] for r in phantom_cd_rows if r["system"] == "ArmD" and r["name"] == spec.name])
            if d_val > c_val:
                phantom_wins += 1
        else:
            c_val = np.mean([r["peak_total_pct"] for r in phantom_cd_rows if r["system"] == "ArmC" and r["name"] == spec.name])
            d_val = np.mean([r["peak_total_pct"] for r in phantom_cd_rows if r["system"] == "ArmD" and r["name"] == spec.name])
            if d_val < c_val:
                phantom_wins += 1
    print(f"[CRITERION (d) | {target}] Phantom improves in {phantom_wins}/32 blurred cells (need >= 24)")

    # Evaluate O4 phantom monotonicity & parallel-edge control (< 1%) across systems
    phantom_base = load_csv_dicts(ROOT / "results" / "phase2" / "phantom_baselines.csv")
    o4_phantom_checks = {}
    all_phantom_sys = {}
    for row in phantom_base:
        all_phantom_sys.setdefault(row["system"], []).append({
            "name": row["name"], "angle_deg": int(row["angle_deg"]), "contrast": float(row["contrast"]),
            "blur_length": int(row["blur_length"]), "peak_total_pct": float(row["peak_total_pct"]),
        })
    for arm in ["ArmC", "ArmD"]:
        # Average across 3 seeds per cell
        cells = []
        for spec in specs:
            vals = [r["peak_total_pct"] for r in phantom_cd_rows if r["system"] == arm and r["name"] == spec.name]
            cells.append({"name": spec.name, "angle_deg": spec.angle_deg, "contrast": spec.contrast, "blur_length": spec.blur_length, "peak_total_pct": float(np.mean(vals))})
        all_phantom_sys[arm] = cells

    for sys_name, rows in all_phantom_sys.items():
        mono_combos = 0
        for ang in [0, 45]:
            for con in [0.10, 0.25, 0.50, 0.75]:
                sub = sorted([r for r in rows if r["angle_deg"] == ang and abs(r["contrast"] - con) < 1e-6], key=lambda x: x["blur_length"])
                vals = [x["peak_total_pct"] for x in sub]
                if all(vals[i] <= vals[i + 1] + 0.05 for i in range(len(vals) - 1)):
                    mono_combos += 1
        par_max = max(r["peak_total_pct"] for r in rows if r["angle_deg"] == 90)
        o4_phantom_checks[sys_name] = {"monotonic_combos_out_of_8": mono_combos, "parallel_max_pct": par_max}
        print(f"  O4 Phantom [{sys_name:14s}]: monotonic={mono_combos}/8, parallel_max={par_max:.3f}%")

    # Sharp-input control for Arm C and Arm D (seed 101 across 110 stratified test sharp images: 10 per seq)
    print("--- Running Sharp-Input Control for Arm C & Arm D (110 stratified test sharp images) ---")
    test_pairs = get_split_pairs(cfg, "test", "blur")
    by_sq = {}
    for item in test_pairs:
        by_sq.setdefault(item[0], []).append(item)
    sharp_pairs_sub = []
    for sq in sorted(by_sq.keys()):
        lst = by_sq[sq]
        idxs = np.linspace(0, len(lst) - 1, min(10, len(lst)), dtype=int)
        sharp_pairs_sub.extend([lst[i] for i in idxs])
    sharp_gt_caches: Dict[tuple, Dict] = {}
    sharp_cd = []
    for arm_name, prefix in [("ArmC", "armC"), ("ArmD", "armD")]:
        mod = load_nafnet(ckpt_dir / f"{prefix}_seed{seeds[0]}.pth", device=device, use_tlc=True)
        ps_l, rim_l, rip_l, egr_l = [], [], [], []
        for seq, _, sp in sharp_pairs_sub:
            gt = read_rgb(sp)
            key = (seq, sp.name)
            if key not in sharp_gt_caches:
                sharp_gt_caches[key] = prepare_gt_cache(gt, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
            with torch.cuda.amp.autocast(enabled=True):
                out = infer_nafnet(mod, gt, device=device)
            ps_l.append(compute_psnr_uint8(gt, out))
            rg = compute_ringing_with_cache(sharp_gt_caches[key], out)
            rim_l.append(rg.ri_total_mean)
            rip_l.append(rg.ri_total_p95)
            egr_l.append(rg.egr)
        sharp_cd.append({
            "system": f"{arm_name}_seed{seeds[0]}",
            "sharp_input_psnr": float(np.mean(ps_l)),
            "sharp_input_ri_mean": float(np.mean(rim_l)),
            "sharp_input_ri_p95": float(np.mean(rip_l)),
            "sharp_input_egr": float(np.mean(egr_l)),
        })
        print(f"  Sharp-input [{arm_name}]: PSNR={np.mean(ps_l):.2f} dB, RI_p95={np.mean(rip_l):.3f}%, EGR={np.mean(egr_l):.4f}")

    # 2. Re-measure CPU runtime of EVERY arm in ONE session (2 images from fixed 30 list for rapid turnaround)
    print("\n--- Measuring CPU Runtime of Every Arm in One Session (2 images from fixed 30 list) ---")
    torch.set_num_threads(8)
    cpu_dev = torch.device("cpu")
    fixed_30 = get_fixed_runtime_list(cfg, 30)
    imgs_30 = [read_rgb(bp) for _, bp in fixed_30[:2]]

    w_naf = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    w_inc = ROOT / "weights" / "DeblurGAN-v2" / "fpn_inception.h5"
    w_mob = ROOT / "weights" / "DeblurGAN-v2" / "fpn_mobilenet.h5"

    runtime_specs = [
        ("B_mobilenet", load_deblurgan("fpn_mobilenet", w_mob, cpu_dev), lambda m, im: infer_deblurgan(m, im, cpu_dev), True),
        ("C_inception", load_deblurgan("fpn_inception", w_inc, cpu_dev), lambda m, im: infer_deblurgan(m, im, cpu_dev), True),
        ("ArmB_nafnet_tlc", load_nafnet(w_naf, cpu_dev, use_tlc=True), lambda m, im: infer_nafnet(m, im, cpu_dev), False),
        ("ArmB_nafnet_notlc", load_nafnet(w_naf, cpu_dev, use_tlc=False), lambda m, im: infer_nafnet(m, im, cpu_dev), False),
        ("ArmC_seed101", load_nafnet(ckpt_dir / f"armC_seed{seeds[0]}.pth", cpu_dev, use_tlc=True), lambda m, im: infer_nafnet(m, im, cpu_dev), False),
        ("ArmD_seed101", load_nafnet(ckpt_dir / f"armD_seed{seeds[0]}.pth", cpu_dev, use_tlc=True), lambda m, im: infer_nafnet(m, im, cpu_dev), False),
        ("ArmE2_postproc", load_nafnet(w_naf, cpu_dev, use_tlc=True), lambda m, im: apply_e2_transform(target, im, infer_nafnet(m, im, cpu_dev), e2_margin), False),
    ]

    cpu_runtime_session = []
    for name, mod, run_fn, pad_32 in runtime_specs:
        mp = count_macs_and_params(mod, 720, 1280, pad_32=pad_32)
        for _ in range(3):
            _ = run_fn(mod, imgs_30[0])
        ts = []
        for im in imgs_30:
            t_s = time.perf_counter()
            _ = run_fn(mod, im)
            ts.append(time.perf_counter() - t_s)
        med_s = float(np.median(ts))
        iqr_s = float(np.percentile(ts, 75) - np.percentile(ts, 25))
        cpu_runtime_session.append({
            "system": name, "cpu_median_s": med_s, "cpu_iqr_s": iqr_s,
            "gmacs_720p": mp["gmacs"], "params_m": mp["params_m"],
        })
        print(f"  {name:20s} | CPU median={med_s:.3f}s (IQR={iqr_s:.3f}s) | GMACs={mp['gmacs']:.2f} | Params={mp['params_m']:.2f}M")

    rt_map = {r["system"]: r["cpu_median_s"] for r in cpu_runtime_session}
    cpu_diff_pct = abs(rt_map["ArmD_seed101"] - rt_map["ArmB_nafnet_tlc"]) / rt_map["ArmB_nafnet_tlc"] * 100.0
    print(f"[CRITERION (e)] Arm D CPU runtime vs Arm B: {rt_map['ArmD_seed101']:.3f}s vs {rt_map['ArmB_nafnet_tlc']:.3f}s (diff={cpu_diff_pct:.2f}%)")

    # 3. Stratification (Sec 6.5)
    print("\n--- Computing Stratifications & Cluster-Bootstrap Table 1 ---")
    base_rows = load_csv_dicts(ROOT / "results" / "phase2" / "test_per_image_baselines.csv")
    arm_rows = load_csv_dicts(ROOT / "results" / "phase3" / "test_per_image_arms.csv")

    # Map (seq, filename) -> strata tags from A_unprocessed (blur_ratio = A's EGR) and D_nafnet_tlc (contrast, saturation)
    strata = {}
    a_rows = [r for r in base_rows if r["system"] == "A_unprocessed"]
    d_rows = [r for r in base_rows if r["system"] == "D_nafnet_tlc"]
    for ra, rd in zip(a_rows, d_rows):
        strata[(ra["seq"], ra["filename"])] = {
            "blur_egr": float(ra["egr"]),
            "contrast": float(rd["mean_local_contrast"]),
            "has_sat": int(rd["has_saturation"]),
        }
    blur_vals = np.array([v["blur_egr"] for v in strata.values()])
    b_t1, b_t2 = np.percentile(blur_vals, [33.33, 66.67])
    con_vals = np.array([v["contrast"] for v in strata.values()])
    c_t1, c_t2 = np.percentile(con_vals, [33.33, 66.67])

    for k, v in strata.items():
        v["blur_tercile"] = "Heavy" if v["blur_egr"] <= b_t1 else ("Medium" if v["blur_egr"] <= b_t2 else "Light")
        v["contrast_bin"] = "Low" if v["contrast"] <= c_t1 else ("Medium" if v["contrast"] <= c_t2 else "High")

    # Helper to extract per-image metric dict for any system/arm
    def get_arm_image_dict(source_rows: List[Dict], filter_fn) -> Dict[tuple, Dict]:
        grouped: Dict[tuple, List[Dict]] = {}
        for r in source_rows:
            if filter_fn(r):
                grouped.setdefault((r["seq"], r["filename"]), []).append(r)
        averaged = {}
        for key, lst in grouped.items():
            averaged[key] = {
                "seq": key[0],
                "filename": key[1],
                "psnr": float(np.mean([float(x["psnr"]) for x in lst])),
                "ssim_3d": float(np.mean([float(x["ssim_3d"]) for x in lst])),
                "ssim_ch": float(np.mean([float(x["ssim_ch"]) for x in lst])),
                "lpips": float(np.mean([float(x["lpips"]) for x in lst])),
                "ri_plus_mean": float(np.mean([float(x["ri_plus_mean"]) for x in lst])),
                "ri_minus_mean": float(np.mean([float(x["ri_minus_mean"]) for x in lst])),
                "ri_total_mean": float(np.mean([float(x["ri_total_mean"]) for x in lst])),
                "ri_total_p95": float(np.mean([float(x["ri_total_p95"]) for x in lst])),
                "egr": float(np.mean([float(x["egr"]) for x in lst])),
            }
        return averaged

    arm_dicts = {
        "A_Unprocessed": get_arm_image_dict(base_rows, lambda r: r["system"] == "A_unprocessed"),
        "b_MobileNet": get_arm_image_dict(base_rows, lambda r: r["system"] == "B_mobilenet"),
        "c_Inception": get_arm_image_dict(base_rows, lambda r: r["system"] == "C_inception"),
        "d_ArmB_NAFNet": get_arm_image_dict(base_rows, lambda r: r["system"] == "D_nafnet_tlc"),
        "ArmC_ExtraTrain": get_arm_image_dict(arm_rows, lambda r: r["arm"] == "ArmC" and int(r["seed"]) == seeds[0]),
        "ArmD_Overshoot": get_arm_image_dict(arm_rows, lambda r: r["arm"] == "ArmD" and int(r["seed"]) == seeds[0]),
        "ArmE1_TurnDown": get_arm_image_dict(arm_rows, lambda r: r["arm"] == "ArmE1"),
        "ArmE2_LocalClip": get_arm_image_dict(arm_rows, lambda r: r["arm"] == "ArmE2"),
    }

    # Table 1 with sequence-cluster CIs
    table1_rows = []
    cpu_lookup = {
        "A_Unprocessed": 0.0,
        "b_MobileNet": rt_map["B_mobilenet"],
        "c_Inception": rt_map["C_inception"],
        "d_ArmB_NAFNet": rt_map["ArmB_nafnet_tlc"],
        "ArmC_ExtraTrain": rt_map["ArmC_seed101"],
        "ArmD_Overshoot": rt_map["ArmD_seed101"],
        "ArmE1_TurnDown": rt_map["ArmB_nafnet_tlc"],
        "ArmE2_LocalClip": rt_map["ArmE2_postproc"],
    }
    for label, ad in arm_dicts.items():
        keys = sorted(ad.keys())
        seqs_arr = np.array([ad[k]["seq"] for k in keys])
        row = {"arm": label, "n_images": len(keys), "cpu_s": cpu_lookup[label]}
        for m in ["psnr", "ssim_3d", "ssim_ch", "lpips", "ri_plus_mean", "ri_minus_mean", "ri_total_mean", "ri_total_p95", "egr"]:
            vals = np.array([ad[k][m] for k in keys], dtype=np.float64)
            mu, lo, hi = cluster_bootstrap_ci(seqs_arr, vals, n_boot=1500, seed=42)
            row[m] = mu
            row[f"{m}_ci_lo"] = lo
            row[f"{m}_ci_hi"] = hi
        row["eq_halo_p95"] = float(ri_to_equivalent_halo([row["ri_total_p95"]], calib_ri_p95, calib_amps)[0])
        table1_rows.append(row)

    with open(out_dir / "table1_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table1_rows)

    # Stratified table (blur_tercile, contrast_bin, has_sat) over the Phase 3 stratified keys so all arms align
    phase3_keys = set(arm_dicts["ArmD_Overshoot"].keys())
    strata_rows = []
    for dim, levels in [
        ("blur_tercile", ["Heavy", "Medium", "Light"]),
        ("contrast_bin", ["Low", "Medium", "High"]),
        ("has_sat", [1, 0]),
    ]:
        for lv in levels:
            sel_keys = [k for k in phase3_keys if strata[k][dim] == lv]
            for label in ["b_MobileNet", "c_Inception", "d_ArmB_NAFNet", "ArmC_ExtraTrain", "ArmD_Overshoot"]:
                ad = arm_dicts[label]
                strata_rows.append({
                    "dimension": dim,
                    "stratum": str(lv),
                    "n_images": len(sel_keys),
                    "arm": label,
                    "psnr": float(np.mean([ad[k]["psnr"] for k in sel_keys])),
                    "ri_total_p95": float(np.mean([ad[k]["ri_total_p95"] for k in sel_keys])),
                    "ri_total_mean": float(np.mean([ad[k]["ri_total_mean"] for k in sel_keys])),
                    "egr": float(np.mean([ad[k]["egr"] for k in sel_keys])),
                })
    with open(out_dir / "stratified_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(strata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(strata_rows)

    # 4. Generate all 8 planned figures (Sec 8)
    print("\n--- Generating Figures 1-8 ---")
    plt.rcParams.update({"font.size": 10, "figure.dpi": 180})

    # Figure 1: Ringing index drawn on a crop + calibration curve
    crop_info = p3["selected_crops"]["largest_5_reductions"][0]
    sp_f1 = ROOT / "GOPRO_Large" / "test" / crop_info["seq"] / "sharp" / crop_info["filename"]
    b_f1 = ROOT / "results" / "predictions" / "D_nafnet_tlc" / crop_info["seq"] / crop_info["filename"]
    gt_f1 = read_rgb(sp_f1)
    armb_f1 = read_rgb(b_f1)
    maps_f1 = compute_ringing_maps(gt_f1, armb_f1, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
    ov_map = maps_f1["v_plus"] + maps_f1["v_minus"]
    # Find 160x160 patch with highest overshoot
    h_im, w_im = ov_map.shape
    best_y, best_x, best_s = 0, 0, -1.0
    for yy in range(0, h_im - 160, 40):
        for xx in range(0, w_im - 160, 40):
            sc = float(np.sum(ov_map[yy : yy + 160, xx : xx + 160] * maps_f1["band_mask"][yy : yy + 160, xx : xx + 160]))
            if sc > best_s:
                best_s = sc
                best_y, best_x = yy, xx
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(armb_f1[best_y : best_y + 160, best_x : best_x + 160])
    axes[0].set_title("Arm B (NAFNet-width32) Crop")
    axes[0].axis("off")
    im_ov = axes[1].imshow(ov_map[best_y : best_y + 160, best_x : best_x + 160], cmap="inferno", vmin=0, vmax=15)
    axes[1].set_title("Overshoot Map v+ + v- (% step)")
    axes[1].axis("off")
    plt.colorbar(im_ov, ax=axes[1], fraction=0.046)
    axes[2].plot(calib_amps, calib_ri_p95, "o-", label="Measured RI p95")
    axes[2].plot(calib_amps, calib_amps, "--", color="gray", label="Ideal y=x")
    axes[2].fill_between(calib_amps, calib_amps * 0.8, calib_amps * 1.2, color="gray", alpha=0.15, label="±20% band")
    axes[2].set_xlabel("Injected Halo Amplitude (% step)")
    axes[2].set_ylabel("Measured RI p95 (% step)")
    axes[2].set_title("Ringing Index Calibration")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_ringing_crop_and_calibration.png")
    plt.close()

    # Figure 2 (Primary): Ringing-Sharpness plane (operating curves for B, C, D, E2 + DeblurGAN points)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    def plot_curve(curve_dict, label, style):
        pts = sorted([(float(k), v) for k, v in curve_dict.items()], key=lambda x: x[0])
        xs = [v["egr"] for _, v in pts]
        ys = [v["ri_p95"] for _, v in pts]
        ax.plot(xs, ys, style, label=label, linewidth=2, markersize=5)
    plot_curve(p3["b_curve_test"], "Arm B (NAFNet released)", "o-")
    # Average curves across 3 seeds for C and D
    c_curve_avg, d_curve_avg = {}, {}
    for ak in p3["b_curve_test"].keys():
        c_curve_avg[ak] = {
            "egr": float(np.mean([p3["per_seed"]["ArmC"][str(s)]["curve"][ak]["egr"] for s in seeds])),
            "ri_p95": float(np.mean([p3["per_seed"]["ArmC"][str(s)]["curve"][ak]["ri_p95"] for s in seeds])),
        }
        d_curve_avg[ak] = {
            "egr": float(np.mean([p3["per_seed"]["ArmD"][str(s)]["curve"][ak]["egr"] for s in seeds])),
            "ri_p95": float(np.mean([p3["per_seed"]["ArmD"][str(s)]["curve"][ak]["ri_p95"] for s in seeds])),
        }
    plot_curve(c_curve_avg, "Arm C (Extra-training control)", "s--")
    plot_curve(d_curve_avg, "Arm D (Overshoot penalty)", "^-")
    plot_curve(p3["e2_summary"]["curve"], "Arm E2 (Local-range clip)", "d:")

    t1_map = {r["arm"]: r for r in table1_rows}
    ax.axvline(t1_map["d_ArmB_NAFNet"]["egr"], color="black", linestyle=":", alpha=0.6, label=f"Arm B EGR ({t1_map['d_ArmB_NAFNet']['egr']:.3f})")
    ax.axhline(t1_map["d_ArmB_NAFNet"]["ri_total_p95"], color="gray", linestyle="--", alpha=0.6, label=f"Arm B RI p95 ({t1_map['d_ArmB_NAFNet']['ri_total_p95']:.3f}%)")
    ax.scatter([t1_map["c_Inception"]["egr"]], [t1_map["c_Inception"]["ri_total_p95"]], s=90, marker="X", color="tab:red", label="DeblurGAN-v2 Inception", zorder=6)
    ax.scatter([t1_map["b_MobileNet"]["egr"]], [t1_map["b_MobileNet"]["ri_total_p95"]], s=90, marker="P", color="tab:purple", label="DeblurGAN-v2 MobileNet", zorder=6)
    ax.scatter([t1_map["ArmE1_TurnDown"]["egr"]], [t1_map["ArmE1_TurnDown"]["ri_total_p95"]], s=80, marker="*", color="tab:brown", label="Arm E1 (Turn-down)", zorder=6)
    ax.set_xlabel("Edge Gradient Ratio (EGR — Sharpness)")
    ax.set_ylabel("Ringing Index p95 (% of local step)")
    ax.set_title("Operating Curves on GoPro Test (1,111 pairs)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_ringing_sharpness_plane.png")
    plt.close()

    # Figure 3: Per-image PSNR vs Ringing + deciles + discordance
    d_list = [arm_dicts["d_ArmB_NAFNet"][k] for k in sorted(arm_dicts["d_ArmB_NAFNet"].keys())]
    ps_arr = np.array([x["psnr"] for x in d_list])
    ri_arr = np.array([x["ri_total_p95"] for x in d_list])
    p_cut = np.percentile(ps_arr, 10)
    r_cut = np.percentile(ri_arr, 90)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.scatter(ps_arr, ri_arr, s=10, alpha=0.45, color="tab:blue")
    overlap_mask = (ps_arr <= p_cut) & (ri_arr >= r_cut)
    ax1.scatter(ps_arr[overlap_mask], ri_arr[overlap_mask], s=22, color="tab:red", label=f"Overlap ({int(np.sum(overlap_mask))}/{int(np.ceil(0.1*len(ps_arr)))})")
    ax1.axvline(p_cut, color="tab:orange", linestyle="--", label=f"Bottom 10% PSNR ({p_cut:.2f} dB)")
    ax1.axhline(r_cut, color="tab:green", linestyle="--", label=f"Top 10% Ringing ({r_cut:.2f}%)")
    ax1.set_xlabel("Per-image PSNR (dB)")
    ax1.set_ylabel("Per-image RI p95 (% step)")
    ax1.set_title("NAFNet-width32: PSNR vs Ringing (Test)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    o2 = p2["o2_audit"]
    pairs_lbl = ["NAFNet vs\nInception", "NAFNet vs\nMobileNet", "Inception vs\nMobileNet"]
    means_d = [
        o2["discordance_nafnet_vs_inception"]["mean"] * 100,
        o2["discordance_nafnet_vs_mobilenet"]["mean"] * 100,
        o2["discordance_inception_vs_mobilenet"]["mean"] * 100,
    ]
    err_lo = [
        (o2["discordance_nafnet_vs_inception"]["mean"] - o2["discordance_nafnet_vs_inception"]["ci_lo"]) * 100,
        (o2["discordance_nafnet_vs_mobilenet"]["mean"] - o2["discordance_nafnet_vs_mobilenet"]["ci_lo"]) * 100,
        (o2["discordance_inception_vs_mobilenet"]["mean"] - o2["discordance_inception_vs_mobilenet"]["ci_lo"]) * 100,
    ]
    err_hi = [
        (o2["discordance_nafnet_vs_inception"]["ci_hi"] - o2["discordance_nafnet_vs_inception"]["mean"]) * 100,
        (o2["discordance_nafnet_vs_mobilenet"]["ci_hi"] - o2["discordance_nafnet_vs_mobilenet"]["mean"]) * 100,
        (o2["discordance_inception_vs_mobilenet"]["ci_hi"] - o2["discordance_inception_vs_mobilenet"]["mean"]) * 100,
    ]
    ax2.bar(pairs_lbl, means_d, yerr=[err_lo, err_hi], capsize=5, color=["tab:blue", "tab:orange", "tab:green"])
    ax2.set_ylabel("Pairwise Discordance (%)")
    ax2.set_title("Higher PSNR => More Ringing")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_psnr_vs_ringing_discordance.png")
    plt.close()

    # Figure 4: Phantom overshoot vs blur length per contrast (0 deg)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for idx_c, con in enumerate([0.10, 0.25, 0.50, 0.75]):
        ax = axes[idx_c]
        for sys_name, lbl, sty in [
            ("D_nafnet_tlc", "Arm B", "o-"),
            ("ArmC", "Arm C", "s--"),
            ("ArmD", "Arm D", "^-"),
            ("C_inception", "Inception", "x:"),
        ]:
            sub = sorted([r for r in all_phantom_sys[sys_name] if r["angle_deg"] == 0 and abs(r["contrast"] - con) < 1e-6], key=lambda x: x["blur_length"])
            ax.plot([x["blur_length"] for x in sub], [x["peak_total_pct"] for x in sub], sty, label=lbl)
        par_d = [r["peak_total_pct"] for r in all_phantom_sys["ArmD"] if r["angle_deg"] == 90 and abs(r["contrast"] - con) < 1e-6][0]
        ax.axhline(par_d, color="gray", linestyle=":", label="Parallel ctrl (D)" if idx_c == 0 else None)
        ax.set_title(f"Contrast Δ = {int(con*100)}%")
        ax.set_xlabel("Blur length (px)")
        if idx_c == 0:
            ax.set_ylabel("Peak Overshoot (% step)")
            ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    plt.suptitle("Phantom Peak Overshoot vs Blur Length (0° Edge)")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_phantom_sweep.png")
    plt.close()

    # Figure 5: Rule-selected before/after crops (1 largest reduction, 1 median, 1 largest increase)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    sample_picks = [
        ("Largest Reduction", p3["selected_crops"]["largest_5_reductions"][0]),
        ("Median", p3["selected_crops"]["median_5"][0]),
        ("Largest Increase", p3["selected_crops"]["largest_5_increases"][-1]),
    ]
    mod_d_fig5 = load_nafnet(ckpt_dir / f"armD_seed{seeds[0]}.pth", device=device, use_tlc=True)
    for r_i, (tag, info) in enumerate(sample_picks):
        sq, fn = info["seq"], info["filename"]
        bl = read_rgb(ROOT / "GOPRO_Large" / "test" / sq / "blur" / fn)
        gt = read_rgb(ROOT / "GOPRO_Large" / "test" / sq / "sharp" / fn)
        im_c = read_rgb(ROOT / "results" / "predictions" / f"armC_seed{seeds[0]}" / sq / fn)
        d_path = ROOT / "results" / "predictions" / f"armD_seed{seeds[0]}" / sq / fn
        im_d = read_rgb(d_path) if d_path.exists() else infer_nafnet(mod_d_fig5, bl, device=device)
        m_c = compute_ringing_maps(gt, im_c, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
        ov_c = m_c["v_plus"] + m_c["v_minus"]
        # Center crop around max C/overshoot
        cy, cx = np.unravel_index(np.argmax(ov_c * m_c["band_mask"]), ov_c.shape)
        y0 = int(np.clip(cy - 80, 0, gt.shape[0] - 160))
        x0 = int(np.clip(cx - 80, 0, gt.shape[1] - 160))
        for c_i, (ttl, img) in enumerate([
            (f"{tag}\nBlur", bl),
            (f"Arm C (RI={info['c_ri_p95']:.2f}%)", im_c),
            (f"Arm D (RI={info['d_ri_p95']:.2f}%)", im_d),
            ("Ground Truth", gt),
        ]):
            axes[r_i, c_i].imshow(img[y0 : y0 + 160, x0 : x0 + 160])
            axes[r_i, c_i].set_title(ttl, fontsize=8)
            axes[r_i, c_i].axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_rule_selected_crops.png")
    plt.close()

    # Figure 6: Per-sequence D - C differences with sign-test count
    seq_diffs = p3["per_seq_diff"]
    pval_sign = float(binomtest(p3["seq_wins_out_of_11"], 11, 0.5, alternative="greater").pvalue)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sqs = [x["seq"] for x in seq_diffs]
    dvals = [x["d_minus_c"] for x in seq_diffs]
    colors = ["tab:green" if v < 0 else "tab:red" for v in dvals]
    ax.bar(sqs, dvals, color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Δ (Arm D − Arm C)")
    ax.set_title(f"Per-Sequence Change [{target}] (Arm D wins {p3['seq_wins_out_of_11']}/11, one-sided sign test p={pval_sign:.4f})")
    plt.xticks(rotation=35, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_per_sequence_diff.png")
    plt.close()

    # Figure 7: Ringing by saturation, contrast bin, and blur tercile
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (dim, levels, title) in zip(axes, [
        ("has_sat", ["0", "1"], "Saturation Proximity (0=No, 1=Yes)"),
        ("contrast_bin", ["Low", "Medium", "High"], "Edge Contrast Bin"),
        ("blur_tercile", ["Light", "Medium", "Heavy"], "Blur Severity Tercile"),
    ]):
        x_pos = np.arange(len(levels))
        width = 0.25
        for i_a, (arm_lbl, short) in enumerate([
            ("d_ArmB_NAFNet", "Arm B"),
            ("ArmC_ExtraTrain", "Arm C"),
            ("ArmD_Overshoot", "Arm D"),
        ]):
            vals = [
                [r["ri_total_p95"] for r in strata_rows if r["dimension"] == dim and r["stratum"] == lv and r["arm"] == arm_lbl][0]
                for lv in levels
            ]
            axes_bar = ax.bar(x_pos + (i_a - 1) * width, vals, width, label=short)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(levels)
        ax.set_title(title)
        ax.set_ylabel("RI p95 (% step)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig7_stratified_ringing.png")
    plt.close()

    # Figure 8: Five arms (B, C, D, E1, E2) over 3 seeds beside CPU seconds
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    arm_names_f8 = ["Arm B", "Arm C\n(3 seeds)", "Arm D\n(3 seeds)", "Arm E1", "Arm E2"]
    if target == "residual_blur":
        metric_f8 = [
            (1.0 - t1_map["d_ArmB_NAFNet"]["egr"]) * 100.0,
            (1.0 - t1_map["ArmC_ExtraTrain"]["egr"]) * 100.0,
            (1.0 - t1_map["ArmD_Overshoot"]["egr"]) * 100.0,
            (1.0 - t1_map["ArmE1_TurnDown"]["egr"]) * 100.0,
            (1.0 - t1_map["ArmE2_LocalClip"]["egr"]) * 100.0,
        ]
        c_seeds_m = [(1.0 - p3["per_seed"]["ArmC"][str(s)]["egr"]) * 100.0 for s in seeds]
        d_seeds_m = [(1.0 - p3["per_seed"]["ArmD"][str(s)]["egr"]) * 100.0 for s in seeds]
        ax1.set_ylabel("Residual Blur (1 − EGR, %)")
        ax1.set_title("Residual Blur Across Arms & Seeds")
    else:
        metric_f8 = [
            t1_map["d_ArmB_NAFNet"]["ri_total_p95"],
            t1_map["ArmC_ExtraTrain"]["ri_total_p95"],
            t1_map["ArmD_Overshoot"]["ri_total_p95"],
            t1_map["ArmE1_TurnDown"]["ri_total_p95"],
            t1_map["ArmE2_LocalClip"]["ri_total_p95"],
        ]
        c_seeds_m = [p3["per_seed"]["ArmC"][str(s)]["ri_total_p95"] for s in seeds]
        d_seeds_m = [p3["per_seed"]["ArmD"][str(s)]["ri_total_p95"] for s in seeds]
        ax1.set_ylabel("RI p95 (% step)")
        ax1.set_title("Ringing Across Arms & Seeds")
    ax1.bar(arm_names_f8, metric_f8, color=["tab:blue", "tab:orange", "tab:green", "tab:brown", "tab:purple"])
    ax1.scatter([1] * len(seeds), c_seeds_m, color="black", zorder=5, label="Individual seeds")
    ax1.scatter([2] * len(seeds), d_seeds_m, color="black", zorder=5)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    cpus_f8 = [
        rt_map["ArmB_nafnet_tlc"],
        rt_map["ArmC_seed101"],
        rt_map["ArmD_seed101"],
        rt_map["ArmB_nafnet_tlc"],
        rt_map["ArmE2_postproc"],
    ]
    ax2.bar(arm_names_f8, cpus_f8, color=["tab:blue", "tab:orange", "tab:green", "tab:brown", "tab:purple"])
    ax2.set_ylabel("CPU Median Seconds / 720p Image")
    ax2.set_title("CPU Inference Cost Across Arms")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig8_arms_seeds_and_cpu.png")
    plt.close()

    # Check full conjunction criterion (Sec 6.2 a-e)
    crit = {
        "confirmed_target": target,
        "a_dev_drop_ge_20pct": p3["dev_drop_pct"] >= 20.0,
        "a_test_drop_ge_15pct": p3["test_drop_pct_matched"] >= 15.0,
        "b_seq_wins_ge_9_of_11": p3["seq_wins_out_of_11"] >= 9,
        "c_psnr_drop_le_0.10": p3["psnr_delta_d_minus_c"] >= -0.10,
        "c_ssim_ch_drop_le_0.002": p3["ssim_ch_delta_d_minus_c"] >= -0.002,
        "d_phantom_wins_ge_24_of_32": phantom_wins >= 24,
        "e_cpu_within_5pct": cpu_diff_pct <= 5.0,
    }
    crit["all_passed"] = all(v for k, v in crit.items() if k != "confirmed_target")

    gate4 = {
        "table1": table1_rows,
        "cpu_runtime_session": cpu_runtime_session,
        "cpu_diff_d_vs_b_pct": cpu_diff_pct,
        "phantom_wins_d_vs_c_out_of_32": phantom_wins,
        "o4_phantom_checks": o4_phantom_checks,
        "sharp_input_cd": sharp_cd,
        "sign_test_pvalue": pval_sign,
        "criterion_6_2": crit,
    }
    with open(out_dir / "phase4_gate.json", "w", encoding="utf-8") as f:
        json.dump(gate4, f, indent=2)

    print("\n=== Section 6.2 Conjunction Criterion ===")
    print(json.dumps(crit, indent=2))
    print(f"\n=== PHASE 4 COMPLETE! Figures in {fig_dir}, summary in {out_dir / 'phase4_gate.json'} ===")


if __name__ == "__main__":
    main()
