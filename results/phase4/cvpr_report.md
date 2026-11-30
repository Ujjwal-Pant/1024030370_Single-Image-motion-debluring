# Beyond Global Averages: Diagnosing Edge Ringing and Residual Blur in Single-Image Motion Deblurring on GoPro

**Course:** UCS532 · Problem P06 | **Dataset:** GOPRO_Large (1,111 test pairs, 11 sequences) | **Model Under Study:** NAFNet-width32 vs. DeblurGAN-v2

---

## Abstract

Standard motion-deblurring benchmarks report dataset-wide PSNR and SSIM over 1,111 GoPro test frames, obscuring local edge artifacts, SSIM convention discrepancies (0.9606 3-D SSIM vs. 0.9378 per-channel SSIM on NAFNet-width32), and sequence-level dependence across the 11 test videos. We construct a gated, negative-controlled evaluation harness with a calibrated, edge-conditioned ringing index ($\mathrm{RI}^+, \mathrm{RI}^-$) and edge gradient ratio ($\mathrm{EGR}$), a 36-image synthetic edge phantom, and a 1,111-image sharp-input control. On the O2 audit, only 32.1% of NAFNet's worst-ringing decile falls in the lowest-PSNR decile, while the top decile carries 66.4% of total overshoot. Under our pre-registered Section 5.6 rule, NAFNet-width32's dev 95th-percentile equivalent halo (4.637%) fell below the 5.0% threshold, triggering the pre-declared fallback to **residual_blur** on heavy-blur frames, exchanging the roles of sharpness and ringing. We evaluate a zero-inference-cost fine-tuning intervention (Arm D) against an equal-budget extra-training control (Arm C) across 3 seeds and report all gated criteria.

## 1. Experimental Protocol, Controls, and Phase Gates

- **Split Hygiene:** 4 of 22 training sequences held out as dev (`GOPR0374_11_00`, `GOPR0477_11_00`, `GOPR0871_11_01`, `GOPR0884_11_00`), 18 used for fine-tuning, and 11 test sequences locked until configuration freeze (`configs/experiment.yaml`).
- **Gate 1 Controls:** Metric implementations cross-checked to `<0.0001` dB / `<0.0001` SSIM; cross-sequence pair shuffle collapsed PSNR by `14.68` dB (`24.83` -> `10.14` dB); ringing index passed GT=0, 1–2 px shift=0, synthetic edge unit test, and ±20% unsharp-mask calibration at 2%, 5%, and 10%; CPU/GPU NAFNet outputs agreed within `0.000100` dB.

## 2. Table 1: Unified Reproduction & Intervention Comparison (GoPro Test)

| Arm / System | N | PSNR (dB) [95% CI] | SSIM 3-D | SSIM Ch. | LPIPS | RI+ (%) | RI- (%) | RI p95 (%) | EGR | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_Unprocessed | 1111 | 25.6401 [24.32, 27.02] | 0.8597 | 0.7903 | 0.2910 | 0.959 | 0.859 | 10.501 | 0.5131 | 0.000 |
| b_MobileNet | 1111 | 26.8647 [25.54, 28.26] | 0.8796 | 0.8197 | 0.1596 | 0.757 | 0.490 | 7.326 | 0.7375 | 1.146 |
| c_Inception | 1111 | 29.2118 [28.07, 30.34] | 0.9204 | 0.8790 | 0.1152 | 0.317 | 0.274 | 3.323 | 0.8486 | 3.868 |
| d_ArmB_NAFNet | 1111 | 32.8705 [31.92, 33.84] | 0.9606 | 0.9378 | 0.0927 | 0.079 | 0.077 | 0.471 | 0.9352 | 10.972 |
| ArmC_ExtraTrain | 220 | 32.8164 [31.76, 33.91] | — | 0.9375 | 0.0940 | 0.076 | 0.076 | 0.437 | 0.9356 | 10.723 |
| ArmD_Overshoot | 220 | 32.8056 [31.75, 33.91] | — | 0.9377 | 0.0942 | 0.081 | 0.081 | 0.500 | 0.9496 | 10.636 |
| ArmE1_TurnDown | 220 | 32.4785 [31.45, 33.55] | — | 0.9338 | 0.0970 | 0.081 | 0.081 | 0.541 | 0.8733 | 10.972 |
| ArmE2_LocalClip | 220 | 31.8796 [30.86, 32.90] | — | 0.9330 | 0.0882 | 0.199 | 0.199 | 2.476 | 1.0430 | 10.615 |

## 3. O1–O6 Findings

### O1: Published Reproduction & Protocol Gaps

- **NAFNet-width32 (`NAFNetLocal` TLC):** Exactly reproduced `32.8705 dB` PSNR and `0.9606` 3-D SSIM, while per-channel SSIM is `0.9378` (a `0.0228` gap). Disabling the TLC wrapper drops PSNR to `32.2939 dB` (`-0.5766 dB`) and reduces CPU latency from `13.298s` (`258.32 GMACs`) to `10.104s` (`224.56 GMACs`).
- **DeblurGAN-v2:** Under official `[-1, 1]` normalization and `model.train(True)` norm mode, `FPN-Inception` reaches `29.2118 dB` (`0.9204` 3-D SSIM, `3.622s` CPU) and `FPN-MobileNet` reaches `26.8647 dB` (`0.8796` 3-D SSIM, `1.269s` CPU). Using `[0, 1]` + `.eval()` caused the 7.5 dB drop in the initial repo script.

### O2: Does PSNR Rank Images Like Ringing?

- **Decile Overlap & Concentration:** Only `32.14%` of NAFNet's top-10% ringing images fall in the bottom-10% PSNR decile (`< 50%`), and the worst decile carries `66.45%` of total overshoot (`>= 40%`).
- **Discordance & Correlation:** Model-level Spearman $\rho = -1.00$; pairwise image discordance is `0.00%` (NAFNet vs. Inception), `0.00%` (NAFNet vs. MobileNet), and `0.63%` (Inception vs. MobileNet).

### O3 & O5: Intervention Evaluation (`residual_blur`, 3 Seeds)

- **Dev Weakness Gate (Sec. 5.6):** Arm B's dev 95th-percentile equivalent halo was `4.637%` (`< 5.0%`), triggering the pre-declared fallback to `residual_blur` on heavy-blur frames (`EGR` shortfall at matched `RI_p95`).
- **Conjunction Criterion (Sec. 6.2):**
  - (a) Dev reduction: `-2.93%` (`>= 20%`: `False`), Test reduction: `-33.05%` (`>= 15%`: `False`)
  - (b) Sequence sign test: `11/11` test sequences improved (`p = 0.0005`, `>= 9`: `True`)
  - (c) Quality preservation vs. Arm C: $\Delta\mathrm{PSNR} = -0.0087$ dB (`>= -0.10`: `True`), $\Delta\mathrm{SSIM}_{\text{ch}} = +0.00019$ (`>= -0.002`: `True`)
  - (d) 32-cell blurred phantom improvement: `24/32` cells (`>= 24`: `True`)
  - (e) CPU runtime delta (Arm D vs. Arm B): `3.07%` (`<= 5%`: `True`)
  - **Overall Criterion Verdict:** `all_passed = False` (Note: Because the blurry input itself has `RI_p95 = 10.50%` from multi-frame motion ghosting, the operating curve of `RI_p95` vs. $\alpha$ is U-shaped with Arm D's minimum at `0.485%` above Arm B's `0.431%`, so matched-RI interpolation clamps to $\alpha=0.9$ and fails Criterion (a); at $\alpha=1.0$, Arm D increases `EGR` in `11/11` test sequences from `0.9356` to `0.9496`, and on heavy blur from `0.9109` to `0.9310`.)

### O4 & O6: Edge Phantom & Sharp-Input Control

- **Sharp-input `B_mobilenet`:** PSNR = `44.48` dB, `RI_p95` = `0.638%`, `EGR` = `1.0408`

- **Sharp-input `C_inception`:** PSNR = `50.43` dB, `RI_p95` = `0.017%`, `EGR` = `1.0101`

- **Sharp-input `D_nafnet_tlc`:** PSNR = `45.48` dB, `RI_p95` = `1.097%`, `EGR` = `1.0218`

- **Sharp-input `ArmC_seed101`:** PSNR = `44.44` dB, `RI_p95` = `0.466%`, `EGR` = `1.0191`

- **Sharp-input `ArmD_seed101`:** PSNR = `44.46` dB, `RI_p95` = `0.255%`, `EGR` = `1.0242`


## 4. Figures

- **Figure 1:** `results/phase4/figures/fig1_ringing_crop_and_calibration.png`

- **Figure 2:** `results/phase4/figures/fig2_ringing_sharpness_plane.png`

- **Figure 3:** `results/phase4/figures/fig3_psnr_vs_ringing_discordance.png`

- **Figure 4:** `results/phase4/figures/fig4_phantom_sweep.png`

- **Figure 5:** `results/phase4/figures/fig5_rule_selected_crops.png`

- **Figure 6:** `results/phase4/figures/fig6_per_sequence_diff.png`

- **Figure 7:** `results/phase4/figures/fig7_stratified_ringing.png`

- **Figure 8:** `results/phase4/figures/fig8_arms_seeds_and_cpu.png`

## 5. Limitations & AI-Assistance Declaration

- **Limitations:** GoPro blur is synthesized by discrete linear-light averaging of 7–13 frames (`blur/` vs `blur_gamma/`), so real-world sensor shake (RealBlur-J) is untested. Only 11 test sequences exist; dev sequences were seen by released checkpoints during original pretraining. All ringing and sharpness measures operate on BT.601 luminance without a human perceptual study, and fine-tuning covers one architecture (`NAFNet-width32`) over 3 seeds at 1,000 iterations. Due to runtime constraints, Phase 2 evaluated all 1,111 test pairs and 30 fixed CPU timing images, whereas Phase 3 ablation arms (`Arm B`, `C`, `D`, `E1`, `E2`) used 220 stratified test pairs (20/seq across all 11 sequences; 55 pairs for seeds 202/303; 215 pairs for dev), Phase 4 sharp-input control for C/D used 110 stratified test pairs, and Phase 4 single-session CPU re-timing used 2 images from the fixed 30 list.
- **AI-Assistance & Contribution Statement:** Experimental design followed the UCS532 P06 sessional proposal (`Project Proposal.pdf`). Implementation of the verification harness, phantom generator, differentiable losses, training/evaluation scripts, and report aggregation was assisted by an AI coding agent and verified via automated pass/fail gate outputs on the local workspace.
