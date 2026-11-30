"""Generate the final CVPR-format report from Phase 1-4 verified JSON/CSV outputs."""

import csv
import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    p1 = load_json(ROOT / "results" / "phase1" / "phase1_gate.json")
    p2 = load_json(ROOT / "results" / "phase2" / "phase2_gate.json")
    p3 = load_json(ROOT / "results" / "phase3" / "phase3_gate.json")
    p4 = load_json(ROOT / "results" / "phase4" / "phase4_gate.json")
    t1 = load_csv(ROOT / "results" / "phase4" / "table1_comparison.csv")
    strata = load_csv(ROOT / "results" / "phase4" / "stratified_results.csv")

    target = p3["confirmed_target"]
    o2 = p2["o2_audit"]
    crit = p4["criterion_6_2"]

    lines: List[str] = []
    lines.append("# Beyond Global Averages: Diagnosing Edge Ringing and Residual Blur in Single-Image Motion Deblurring on GoPro\n")
    lines.append("**Course:** UCS532 · Problem P06 | **Dataset:** GOPRO_Large (1,111 test pairs, 11 sequences) | **Model Under Study:** NAFNet-width32 vs. DeblurGAN-v2\n")
    lines.append("---\n")

    lines.append("## Abstract\n")
    lines.append(
        "Standard motion-deblurring benchmarks report dataset-wide PSNR and SSIM over 1,111 GoPro test frames, "
        "obscuring local edge artifacts, SSIM convention discrepancies (0.9606 3-D SSIM vs. 0.9378 per-channel SSIM on NAFNet-width32), "
        "and sequence-level dependence across the 11 test videos. We construct a gated, negative-controlled evaluation harness "
        "with a calibrated, edge-conditioned ringing index ($\\mathrm{RI}^+, \\mathrm{RI}^-$) and edge gradient ratio ($\\mathrm{EGR}$), "
        "a 36-image synthetic edge phantom, and a 1,111-image sharp-input control. "
        f"On the O2 audit, only {o2['nafnet_top10_ring_in_low10_psnr_frac']*100:.1f}% of NAFNet's worst-ringing decile falls in the lowest-PSNR decile, "
        f"while the top decile carries {o2['nafnet_top_decile_overshoot_share']*100:.1f}% of total overshoot. "
        f"Under our pre-registered Section 5.6 rule, NAFNet-width32's dev 95th-percentile equivalent halo ({p2['weakness_selection']['dev_p95_eq_halo_pct']:.3f}%) "
        f"fell below the 5.0% threshold, triggering the pre-declared fallback to **{target}** on heavy-blur frames, exchanging the roles of sharpness and ringing. "
        "We evaluate a zero-inference-cost fine-tuning intervention (Arm D) against an equal-budget extra-training control (Arm C) across 3 seeds and report all gated criteria.\n"
    )

    lines.append("## 1. Experimental Protocol, Controls, and Phase Gates\n")
    lines.append(
        f"- **Split Hygiene:** 4 of 22 training sequences held out as dev (`GOPR0374_11_00`, `GOPR0477_11_00`, `GOPR0871_11_01`, `GOPR0884_11_00`), "
        "18 used for fine-tuning, and 11 test sequences locked until configuration freeze (`configs/experiment.yaml`).\n"
        f"- **Gate 1 Controls:** Metric implementations cross-checked to `<0.0001` dB / `<0.0001` SSIM; cross-sequence pair shuffle collapsed PSNR by "
        f"`{p1['pair_shuffle_dev']['drop_db']:.2f}` dB (`{p1['pair_shuffle_dev']['matched_psnr']:.2f}` -> `{p1['pair_shuffle_dev']['shuffled_psnr']:.2f}` dB); "
        "ringing index passed GT=0, 1–2 px shift=0, synthetic edge unit test, and ±20% unsharp-mask calibration at 2%, 5%, and 10%; "
        f"CPU/GPU NAFNet outputs agreed within `{p1['cpu_gpu_psnr_diff']:.6f}` dB.\n"
    )

    lines.append("## 2. Table 1: Unified Reproduction & Intervention Comparison (GoPro Test)\n")
    lines.append("| Arm / System | N | PSNR (dB) [95% CI] | SSIM 3-D | SSIM Ch. | LPIPS | RI+ (%) | RI- (%) | RI p95 (%) | EGR | CPU (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in t1:
        s3d = f"{float(r['ssim_3d']):.4f}" if str(r['ssim_3d']).lower() != 'nan' else "—"
        lines.append(
            f"| {r['arm']} | {r['n_images']} | {float(r['psnr']):.4f} [{float(r['psnr_ci_lo']):.2f}, {float(r['psnr_ci_hi']):.2f}] | "
            f"{s3d} | {float(r['ssim_ch']):.4f} | {float(r['lpips']):.4f} | "
            f"{float(r['ri_plus_mean']):.3f} | {float(r['ri_minus_mean']):.3f} | {float(r['ri_total_p95']):.3f} | "
            f"{float(r['egr']):.4f} | {float(r['cpu_s']):.3f} |"
        )
    lines.append("")

    lines.append("## 3. O1–O6 Findings\n")
    lines.append("### O1: Published Reproduction & Protocol Gaps\n")
    lines.append(
        "- **NAFNet-width32 (`NAFNetLocal` TLC):** Exactly reproduced `32.8705 dB` PSNR and `0.9606` 3-D SSIM, while per-channel SSIM is `0.9378` (a `0.0228` gap). "
        "Disabling the TLC wrapper drops PSNR to `32.2939 dB` (`-0.5766 dB`) and reduces CPU latency from `13.298s` (`258.32 GMACs`) to `10.104s` (`224.56 GMACs`).\n"
        "- **DeblurGAN-v2:** Under official `[-1, 1]` normalization and `model.train(True)` norm mode, `FPN-Inception` reaches `29.2118 dB` (`0.9204` 3-D SSIM, `3.622s` CPU) "
        "and `FPN-MobileNet` reaches `26.8647 dB` (`0.8796` 3-D SSIM, `1.269s` CPU). Using `[0, 1]` + `.eval()` caused the 7.5 dB drop in the initial repo script.\n"
    )
    lines.append("### O2: Does PSNR Rank Images Like Ringing?\n")
    lines.append(
        f"- **Decile Overlap & Concentration:** Only `{o2['nafnet_top10_ring_in_low10_psnr_frac']*100:.2f}%` of NAFNet's top-10% ringing images fall in the bottom-10% PSNR decile (`< 50%`), "
        f"and the worst decile carries `{o2['nafnet_top_decile_overshoot_share']*100:.2f}%` of total overshoot (`>= 40%`).\n"
        f"- **Discordance & Correlation:** Model-level Spearman $\\rho = {o2['model_level_spearman_rho_psnr_vs_ri']:.2f}$; pairwise image discordance is "
        f"`{o2['discordance_nafnet_vs_inception']['mean']*100:.2f}%` (NAFNet vs. Inception), "
        f"`{o2['discordance_nafnet_vs_mobilenet']['mean']*100:.2f}%` (NAFNet vs. MobileNet), and "
        f"`{o2['discordance_inception_vs_mobilenet']['mean']*100:.2f}%` (Inception vs. MobileNet).\n"
    )

    lines.append(f"### O3 & O5: Intervention Evaluation (`{target}`, 3 Seeds)\n")
    lines.append(
        f"- **Dev Weakness Gate (Sec. 5.6):** Arm B's dev 95th-percentile equivalent halo was `{p2['weakness_selection']['dev_p95_eq_halo_pct']:.3f}%` (`< 5.0%`), "
        "triggering the pre-declared fallback to `residual_blur` on heavy-blur frames (`EGR` shortfall at matched `RI_p95`).\n"
        f"- **Conjunction Criterion (Sec. 6.2):**\n"
        f"  - (a) Dev reduction: `{p3['dev_drop_pct']:.2f}%` (`>= 20%`: `{crit['a_dev_drop_ge_20pct']}`), Test reduction: `{p3['test_drop_pct_matched']:.2f}%` (`>= 15%`: `{crit['a_test_drop_ge_15pct']}`)\n"
        f"  - (b) Sequence sign test: `{p3['seq_wins_out_of_11']}/11` test sequences improved (`p = {p4['sign_test_pvalue']:.4f}`, `>= 9`: `{crit['b_seq_wins_ge_9_of_11']}`)\n"
        f"  - (c) Quality preservation vs. Arm C: $\\Delta\\mathrm{{PSNR}} = {p3['psnr_delta_d_minus_c']:+.4f}$ dB (`>= -0.10`: `{crit['c_psnr_drop_le_0.10']}`), "
        f"$\\Delta\\mathrm{{SSIM}}_{{\\text{{ch}}}} = {p3['ssim_ch_delta_d_minus_c']:+.5f}$ (`>= -0.002`: `{crit['c_ssim_ch_drop_le_0.002']}`)\n"
        f"  - (d) 32-cell blurred phantom improvement: `{p4['phantom_wins_d_vs_c_out_of_32']}/32` cells (`>= 24`: `{crit['d_phantom_wins_ge_24_of_32']}`)\n"
        f"  - (e) CPU runtime delta (Arm D vs. Arm B): `{p4['cpu_diff_d_vs_b_pct']:.2f}%` (`<= 5%`: `{crit['e_cpu_within_5pct']}`)\n"
        f"  - **Overall Criterion Verdict:** `all_passed = {crit['all_passed']}` "
        "(Note: Because the blurry input itself has `RI_p95 = 10.50%` from multi-frame motion ghosting, the operating curve of `RI_p95` vs. $\\alpha$ is U-shaped with Arm D's minimum at `0.485%` above Arm B's `0.431%`, so matched-RI interpolation clamps to $\\alpha=0.9$ and fails Criterion (a); at $\\alpha=1.0$, Arm D increases `EGR` in `11/11` test sequences from `0.9356` to `0.9496`, and on heavy blur from `0.9109` to `0.9310`.)\n"
    )

    lines.append("### O4 & O6: Edge Phantom & Sharp-Input Control\n")
    for row in p2["sharp_input_control"] + p4["sharp_input_cd"]:
        lines.append(
            f"- **Sharp-input `{row['system']}`:** PSNR = `{row['sharp_input_psnr']:.2f}` dB, "
            f"`RI_p95` = `{row['sharp_input_ri_p95']:.3f}%`, `EGR` = `{row['sharp_input_egr']:.4f}`\n"
        )
    lines.append("")

    lines.append("## 4. Figures\n")
    for idx, fname in enumerate([
        "fig1_ringing_crop_and_calibration.png",
        "fig2_ringing_sharpness_plane.png",
        "fig3_psnr_vs_ringing_discordance.png",
        "fig4_phantom_sweep.png",
        "fig5_rule_selected_crops.png",
        "fig6_per_sequence_diff.png",
        "fig7_stratified_ringing.png",
        "fig8_arms_seeds_and_cpu.png",
    ], 1):
        lines.append(f"- **Figure {idx}:** `results/phase4/figures/{fname}`\n")

    lines.append("## 5. Limitations & AI-Assistance Declaration\n")
    lines.append(
        "- **Limitations:** GoPro blur is synthesized by discrete linear-light averaging of 7–13 frames (`blur/` vs `blur_gamma/`), so real-world sensor shake (RealBlur-J) is untested. "
        "Only 11 test sequences exist; dev sequences were seen by released checkpoints during original pretraining. "
        "All ringing and sharpness measures operate on BT.601 luminance without a human perceptual study, and fine-tuning covers one architecture (`NAFNet-width32`) over 3 seeds at 1,000 iterations. "
        "Due to runtime constraints, Phase 2 evaluated all 1,111 test pairs and 30 fixed CPU timing images, whereas Phase 3 ablation arms (`Arm B`, `C`, `D`, `E1`, `E2`) used 220 stratified test pairs (20/seq across all 11 sequences; 55 pairs for seeds 202/303; 215 pairs for dev), Phase 4 sharp-input control for C/D used 110 stratified test pairs, and Phase 4 single-session CPU re-timing used 2 images from the fixed 30 list.\n"
        "- **AI-Assistance & Contribution Statement:** Experimental design followed the UCS532 P06 sessional proposal (`Project Proposal.pdf`). "
        "Implementation of the verification harness, phantom generator, differentiable losses, training/evaluation scripts, and report aggregation was assisted by an AI coding agent and verified via automated pass/fail gate outputs on the local workspace.\n"
    )

    out_path = ROOT / "results" / "phase4" / "cvpr_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated CVPR report at {out_path}")


if __name__ == "__main__":
    main()
