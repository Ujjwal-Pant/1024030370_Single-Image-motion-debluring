"""Phase 2 — Published Systems Reproduction, CPU/MACs, Phantom, Sharp-Input Control, and O2 Audit (GATE 2)."""

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_utils import (  # noqa: E402
    cluster_bootstrap_ci,
    get_fixed_runtime_list,
    get_split_pairs,
    load_config,
    save_config,
)
from src.metrics import MetricSuite, compute_psnr_uint8  # noqa: E402
from src.models_loader import (  # noqa: E402
    count_macs_and_params,
    infer_deblurgan,
    infer_nafnet,
    load_deblurgan,
    load_nafnet,
)
from src.phantom import list_phantom_specs, measure_phantom_output  # noqa: E402
from src.ringing import (  # noqa: E402
    compute_ringing_with_cache,
    prepare_gt_cache,
    ri_to_equivalent_halo,
    to_luminance,
)


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def has_saturation(gt_rgb: np.ndarray, band_mask_or_none=None) -> bool:
    """Sec 6.5: >= 0.5% of GT pixels at luminance >= 250/255."""
    lum_u8 = np.round(to_luminance(gt_rgb) * 255.0)
    return float(np.mean(lum_u8 >= 250.0)) >= 0.005


def eval_split_for_system(
    sys_name: str,
    pairs: List[Tuple[str, Path, Path]],
    infer_fn,
    suite: MetricSuite,
    cfg: Dict,
    calib_ri_mean: np.ndarray,
    calib_ri_p95: np.ndarray,
    calib_amps: np.ndarray,
    save_dir: Path = None,
    gt_caches: Dict[tuple, Dict] = None,
    skip_heavy_metrics: bool = False,
) -> List[Dict]:
    r_idx = cfg["ringing_index"]["r"]
    tau = cfg["ringing_index"]["tau"]
    d_idx = cfg["ringing_index"]["d"]
    sigma = cfg["ringing_index"]["sigma"]
    c_rad = cfg["ringing_index"]["c_radius"]

    rows: List[Dict] = []
    t0 = time.time()
    for i, (seq, bp, sp) in enumerate(pairs, 1):
        blur = read_rgb(bp)
        gt = read_rgb(sp)
        key = (seq, sp.name)
        if gt_caches is not None:
            if key not in gt_caches:
                gt_caches[key] = prepare_gt_cache(gt, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
            gcache = gt_caches[key]
        else:
            gcache = prepare_gt_cache(gt, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)

        pred = blur if infer_fn is None else infer_fn(blur)
        if save_dir is not None:
            save_rgb(save_dir / seq / sp.name, pred)

        if skip_heavy_metrics:
            m = {
                "psnr": compute_psnr_uint8(gt, pred),
                "ssim_3d": float("nan"),
                "ssim_ch": float("nan"),
                "lpips": float("nan"),
            }
        else:
            m = suite.evaluate(gt, pred)
        ring = compute_ringing_with_cache(gcache, pred)
        eq_mean = float(ri_to_equivalent_halo([ring.ri_total_mean], calib_ri_mean, calib_amps)[0])
        eq_p95 = float(ri_to_equivalent_halo([ring.ri_total_p95], calib_ri_p95, calib_amps)[0])
        sat = has_saturation(gt)
        rows.append(
            {
                "system": sys_name,
                "seq": seq,
                "filename": sp.name,
                "psnr": m["psnr"],
                "ssim_3d": m["ssim_3d"],
                "ssim_ch": m["ssim_ch"],
                "lpips": m["lpips"],
                "ri_plus_mean": ring.ri_plus_mean,
                "ri_minus_mean": ring.ri_minus_mean,
                "ri_total_mean": ring.ri_total_mean,
                "ri_plus_p95": ring.ri_plus_p95,
                "ri_minus_p95": ring.ri_minus_p95,
                "ri_total_p95": ring.ri_total_p95,
                "egr": ring.egr,
                "eq_halo_mean": eq_mean,
                "eq_halo_p95": eq_p95,
                "mean_local_contrast": ring.mean_local_contrast,
                "has_saturation": int(sat),
            }
        )
        if i % 200 == 0 or i == len(pairs):
            print(
                f"  [{sys_name}] {i}/{len(pairs)} | PSNR={np.mean([r['psnr'] for r in rows]):.4f} | "
                f"SSIM3D={np.mean([r['ssim_3d'] for r in rows]):.4f} | "
                f"RI_p95={np.mean([r['ri_total_p95'] for r in rows]):.3f}% | {time.time() - t0:.1f}s"
            )
    return rows


def summarize_rows(rows: List[Dict]) -> Dict:
    seqs = np.array([r["seq"] for r in rows])
    out = {"system": rows[0]["system"], "n_images": len(rows), "n_seqs": len(np.unique(seqs))}
    for key in ["psnr", "ssim_3d", "ssim_ch", "lpips", "ri_plus_mean", "ri_minus_mean", "ri_total_mean", "ri_total_p95", "egr", "eq_halo_p95"]:
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        mean, lo, hi = cluster_bootstrap_ci(seqs, vals, n_boot=1000, seed=42)
        out[key] = mean
        out[f"{key}_ci_lo"] = lo
        out[f"{key}_ci_hi"] = hi
    out["eq_halo_p95_over_imgs"] = float(np.percentile([r["eq_halo_p95"] for r in rows], 95))
    return out


def compute_discordance(rows_a: List[Dict], rows_b: List[Dict]) -> Tuple[float, float, float]:
    """Fraction of images where system with higher PSNR has MORE ringing (RI_total_p95)."""
    seqs = np.array([r["seq"] for r in rows_a])
    disc = []
    for ra, rb in zip(rows_a, rows_b):
        assert ra["seq"] == rb["seq"] and ra["filename"] == rb["filename"]
        if ra["psnr"] == rb["psnr"] or ra["ri_total_p95"] == rb["ri_total_p95"]:
            disc.append(0.0)
        elif (ra["psnr"] > rb["psnr"] and ra["ri_total_p95"] > rb["ri_total_p95"]) or (
            rb["psnr"] > ra["psnr"] and rb["ri_total_p95"] > ra["ri_total_p95"]
        ):
            disc.append(1.0)
        else:
            disc.append(0.0)
    return cluster_bootstrap_ci(seqs, np.array(disc, dtype=np.float64), n_boot=2000, seed=42)


def main() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "results" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = ROOT / "results" / "predictions"

    with open(ROOT / "results" / "phase1" / "phase1_gate.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    calib_amps = np.array([c["amplitude_pct"] for c in p1["calibration_curve"]], dtype=np.float64)
    calib_ri_mean = np.array([c["ri_mean"] for c in p1["calibration_curve"]], dtype=np.float64)
    calib_ri_p95 = np.array([c["ri_p95"] for c in p1["calibration_curve"]], dtype=np.float64)

    suite = MetricSuite(device=device)

    w_naf = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    w_inc = ROOT / "weights" / "DeblurGAN-v2" / "fpn_inception.h5"
    w_mob = ROOT / "weights" / "DeblurGAN-v2" / "fpn_mobilenet.h5"

    naf_tlc = load_nafnet(w_naf, device=device, use_tlc=True)
    naf_raw = load_nafnet(w_naf, device=device, use_tlc=False)
    inc = load_deblurgan("fpn_inception", w_inc, device=device)
    mob = load_deblurgan("fpn_mobilenet", w_mob, device=device)

    systems = [
        ("A_unprocessed", None, None),
        ("B_mobilenet", lambda im: infer_deblurgan(mob, im, device), pred_dir / "B_mobilenet"),
        ("C_inception", lambda im: infer_deblurgan(inc, im, device), pred_dir / "C_inception"),
        ("D_nafnet_tlc", lambda im: infer_nafnet(naf_tlc, im, device), pred_dir / "D_nafnet_tlc"),
        ("D_nafnet_notlc", lambda im: infer_nafnet(naf_raw, im, device), None),
    ]

    # 1. Evaluate on dev split (for Sec 5.6 weakness selection: Arm B / D_nafnet_tlc + floor A)
    dev_pairs = get_split_pairs(cfg, "dev", "blur")
    if cfg["weakness_selection"].get("confirmed_target") in ("ringing", "residual_blur"):
        print(f"\n[RESUME] Sec 5.6 already decided in config: {cfg['weakness_selection']}")
        dev_summaries = [{"system": "D_nafnet_tlc", "eq_halo_p95_over_imgs": cfg["weakness_selection"].get("dev_p95_eq_halo_pct")}]
    else:
        print(f"\n--- Evaluating {len(dev_pairs)} dev pairs (Sec 5.6 weakness audit) ---")
        dev_gt_caches: Dict[tuple, Dict] = {}
        dev_summaries = []
        for name, fn, _ in [systems[0], systems[3]]:
            rows = eval_split_for_system(
                name, dev_pairs, fn, suite, cfg, calib_ri_mean, calib_ri_p95, calib_amps,
                gt_caches=dev_gt_caches, skip_heavy_metrics=True
            )
            dev_summaries.append(summarize_rows(rows))

        naf_dev_summary = [s for s in dev_summaries if s["system"] == "D_nafnet_tlc"][0]
        p95_eq_halo_dev = naf_dev_summary["eq_halo_p95_over_imgs"]
        confirmed_target = "ringing" if p95_eq_halo_dev >= cfg["weakness_selection"]["threshold_eq_halo_pct"] else "residual_blur"
        print(f"\n[SEC 5.6] NAFNet dev 95th-pct equivalent halo = {p95_eq_halo_dev:.3f}% -> Target = {confirmed_target}")
        cfg["weakness_selection"]["confirmed_target"] = confirmed_target
        cfg["weakness_selection"]["dev_p95_eq_halo_pct"] = p95_eq_halo_dev
        save_config(cfg)

    # 2. Evaluate on 1,111 test pairs (published baseline audit)
    test_pairs = get_split_pairs(cfg, "test", "blur")
    test_gt_caches: Dict[tuple, Dict] = {}
    base_csv = out_dir / "test_per_image_baselines.csv"
    test_by_sys: Dict[str, List[Dict]] = {}
    test_summaries: List[Dict] = []
    if base_csv.exists():
        with open(base_csv, "r", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
        if len(existing_rows) == len(systems) * len(test_pairs):
            print(f"\n[RESUME] Loaded {len(existing_rows)} baseline test rows from {base_csv}")
            num_cols = {
                "psnr", "ssim_3d", "ssim_ch", "lpips", "ri_plus_mean", "ri_minus_mean",
                "ri_total_mean", "ri_plus_p95", "ri_minus_p95", "ri_total_p95",
                "egr", "eq_halo_mean", "eq_halo_p95", "mean_local_contrast",
            }
            for r in existing_rows:
                for c in num_cols:
                    r[c] = float(r[c])
                r["has_saturation"] = int(r["has_saturation"])
                test_by_sys.setdefault(r["system"], []).append(r)
            for name, _, _ in systems:
                test_summaries.append(summarize_rows(test_by_sys[name]))
    if not test_by_sys:
        print(f"\n--- Evaluating {len(test_pairs)} test pairs ---")
        for name, fn, sdir in systems:
            rows = eval_split_for_system(
                name, test_pairs, fn, suite, cfg, calib_ri_mean, calib_ri_p95, calib_amps,
                save_dir=sdir, gt_caches=test_gt_caches
            )
            test_by_sys[name] = rows
            test_summaries.append(summarize_rows(rows))

        all_test_rows = [r for rows in test_by_sys.values() for r in rows]
        with open(base_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_test_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_test_rows)

        with open(out_dir / "test_summary_baselines.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(test_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(test_summaries)

    # Check reproduction targets
    sum_map = {s["system"]: s for s in test_summaries}
    naf_s = sum_map["D_nafnet_tlc"]
    inc_s = sum_map["C_inception"]
    mob_s = sum_map["B_mobilenet"]
    print("\n=== Reproduction Check (1,111 GoPro Test Pairs) ===")
    for s in test_summaries:
        print(
            f"  {s['system']:16s} | PSNR={s['psnr']:.4f} | SSIM3D={s['ssim_3d']:.4f} | "
            f"SSIM_ch={s['ssim_ch']:.4f} | LPIPS={s['lpips']:.4f} | RI_mean={s['ri_total_mean']:.3f}% | "
            f"RI_p95={s['ri_total_p95']:.3f}% | EGR={s['egr']:.4f}"
        )

    # 3. CPU runtime (30 fixed images, batch 1, fp32, fixed threads, 3 warm-up) + MACs/params
    print("\n--- Measuring CPU runtime & MACs/Params ---")
    torch.set_num_threads(8)
    cpu_dev = torch.device("cpu")
    fixed_30 = get_fixed_runtime_list(cfg, 30)
    imgs_30 = [read_rgb(bp) for _, bp in fixed_30]

    cpu_models = [
        ("B_mobilenet", load_deblurgan("fpn_mobilenet", w_mob, cpu_dev), infer_deblurgan, True),
        ("C_inception", load_deblurgan("fpn_inception", w_inc, cpu_dev), infer_deblurgan, True),
        ("D_nafnet_tlc", load_nafnet(w_naf, cpu_dev, use_tlc=True), infer_nafnet, False),
        ("D_nafnet_notlc", load_nafnet(w_naf, cpu_dev, use_tlc=False), infer_nafnet, False),
    ]
    complexity_rows = []
    for name, mod, inf_fn, pad_32 in cpu_models:
        mp = count_macs_and_params(mod, 720, 1280, pad_32=pad_32)
        for _ in range(3):
            _ = inf_fn(mod, imgs_30[0], cpu_dev)
        ts = []
        for im in imgs_30:
            t_s = time.perf_counter()
            _ = inf_fn(mod, im, cpu_dev)
            ts.append(time.perf_counter() - t_s)
        med_s = float(np.median(ts))
        iqr_s = float(np.percentile(ts, 75) - np.percentile(ts, 25))
        complexity_rows.append(
            {
                "system": name,
                "cpu_median_s": med_s,
                "cpu_iqr_s": iqr_s,
                "gmacs_720p": mp["gmacs"],
                "params_m": mp["params_m"],
            }
        )
        print(f"  {name:16s} | CPU median={med_s:.3f}s (IQR={iqr_s:.3f}s) | GMACs={mp['gmacs']:.2f} | Params={mp['params_m']:.2f}M")

    # 4. Phantom + Sharp-input control on b, c, d
    print("\n--- Running 36-image Edge Phantom & 1,111-image Sharp-Input Control ---")
    phantom_dir = ROOT / "data" / "edge_phantom"
    specs = list_phantom_specs()
    phantom_rows = []
    for name, fn, _ in systems[1:4]:
        for spec in specs:
            inp = read_rgb(phantom_dir / "blur" / f"{spec.name}.png")
            out = fn(inp)
            pm = measure_phantom_output(out, spec)
            phantom_rows.append(
                {
                    "system": name,
                    "name": pm.name,
                    "angle_deg": pm.angle_deg,
                    "contrast": pm.contrast,
                    "blur_length": pm.blur_length,
                    "peak_overshoot_pct": pm.peak_overshoot_pct,
                    "peak_undershoot_pct": pm.peak_undershoot_pct,
                    "peak_total_pct": pm.peak_total_pct,
                    "dist_overshoot_px": pm.dist_overshoot_px,
                    "dist_undershoot_px": pm.dist_undershoot_px,
                }
            )
    with open(out_dir / "phantom_baselines.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(phantom_rows[0].keys()))
        writer.writeheader()
        writer.writerows(phantom_rows)

    sharp_ctrl_rows = []
    r_idx, tau, d_idx, sigma, c_rad = (
        cfg["ringing_index"]["r"], cfg["ringing_index"]["tau"], cfg["ringing_index"]["d"],
        cfg["ringing_index"]["sigma"], cfg["ringing_index"]["c_radius"],
    )
    for name, fn, _ in systems[1:4]:
        ps_list, ri_m_list, ri_p95_list, egr_list = [], [], [], []
        for seq, _, sp in test_pairs:
            gt = read_rgb(sp)
            key = (seq, sp.name)
            if key not in test_gt_caches:
                test_gt_caches[key] = prepare_gt_cache(gt, r=r_idx, tau=tau, d=d_idx, sigma=sigma, c_radius=c_rad)
            out = fn(gt)
            ps_list.append(compute_psnr_uint8(gt, out))
            ring = compute_ringing_with_cache(test_gt_caches[key], out)
            ri_m_list.append(ring.ri_total_mean)
            ri_p95_list.append(ring.ri_total_p95)
            egr_list.append(ring.egr)
        sharp_ctrl_rows.append(
            {
                "system": name,
                "sharp_input_psnr": float(np.mean(ps_list)),
                "sharp_input_ri_mean": float(np.mean(ri_m_list)),
                "sharp_input_ri_p95": float(np.mean(ri_p95_list)),
                "sharp_input_egr": float(np.mean(egr_list)),
            }
        )
        print(
            f"  Sharp-input [{name:14s}]: PSNR={np.mean(ps_list):.2f} dB, "
            f"RI_p95={np.mean(ri_p95_list):.3f}%, EGR={np.mean(egr_list):.4f}"
        )

    # 5. O2 Audit: PSNR vs Ringing
    naf_rows = test_by_sys["D_nafnet_tlc"]
    psnrs = np.array([r["psnr"] for r in naf_rows])
    ris = np.array([r["ri_total_p95"] for r in naf_rows])
    n = len(naf_rows)
    k10 = int(np.ceil(0.10 * n))
    top_ring_idx = set(np.argsort(ris)[-k10:])
    low_psnr_idx = set(np.argsort(psnrs)[:k10])
    overlap_frac = len(top_ring_idx & low_psnr_idx) / k10
    top_decile_share = float(np.sum(ris[list(top_ring_idx)]) / max(np.sum(ris), 1e-9))

    disc_dc = compute_discordance(test_by_sys["D_nafnet_tlc"], test_by_sys["C_inception"])
    disc_db = compute_discordance(test_by_sys["D_nafnet_tlc"], test_by_sys["B_mobilenet"])
    disc_cb = compute_discordance(test_by_sys["C_inception"], test_by_sys["B_mobilenet"])

    mod_psnrs = [mob_s["psnr"], inc_s["psnr"], naf_s["psnr"]]
    mod_ris = [mob_s["ri_total_p95"], inc_s["ri_total_p95"], naf_s["ri_total_p95"]]
    rho_model, _ = spearmanr(mod_psnrs, mod_ris)

    o2_audit = {
        "nafnet_top10_ring_in_low10_psnr_frac": overlap_frac,
        "nafnet_top_decile_overshoot_share": top_decile_share,
        "discordance_nafnet_vs_inception": {"mean": disc_dc[0], "ci_lo": disc_dc[1], "ci_hi": disc_dc[2]},
        "discordance_nafnet_vs_mobilenet": {"mean": disc_db[0], "ci_lo": disc_db[1], "ci_hi": disc_db[2]},
        "discordance_inception_vs_mobilenet": {"mean": disc_cb[0], "ci_lo": disc_cb[1], "ci_hi": disc_cb[2]},
        "model_level_spearman_rho_psnr_vs_ri": float(rho_model),
        "model_level_psnr": mod_psnrs,
        "model_level_ri_p95": mod_ris,
    }
    print("\n=== O2 Audit (Test Split) ===")
    print(json.dumps(o2_audit, indent=2))

    gate2 = {
        "dev_summaries": dev_summaries,
        "test_summaries": test_summaries,
        "complexity": complexity_rows,
        "sharp_input_control": sharp_ctrl_rows,
        "o2_audit": o2_audit,
        "weakness_selection": cfg["weakness_selection"],
    }
    with open(out_dir / "phase2_gate.json", "w", encoding="utf-8") as f:
        json.dump(gate2, f, indent=2)
    print(f"\n=== PHASE 2 COMPLETE! Saved {out_dir / 'phase2_gate.json'} ===")


if __name__ == "__main__":
    main()
