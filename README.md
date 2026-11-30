# UCS532 P06: Single-Image Motion Deblurring — Edge Ringing & Residual Blur Audit

Gated, negative-controlled evaluation and zero-inference-cost fine-tuning study comparing **NAFNet-width32** and **DeblurGAN-v2** (`FPN-Inception`, `FPN-MobileNet`) on **GOPRO_Large**.

- **Repository:** https://github.com/USERNAME/UCS532-P06-Motion-Deblurring
- **Course / Problem:** UCS532 · Problem P06 | **Author:** Ujjwal Pant (`1024030370`)
- **Pre-registered Weakness Target (Sec. 5.6):** `residual_blur` (triggered because Arm B dev p95 equivalent halo `4.637% < 5.0%`)

## Dataset & Split

- **Dataset:** GoPro `GOPRO_Large` (Nah et al., CVPR 2017) — [Official Dataset Page](https://seungjunnah.github.io/Datasets/gopro.html) (CC BY 4.0).
- **Subset & Split (fixed seed `42` in `configs/experiment.yaml`):**
  - Fine-tuning train: `18` official training sequences
  - Held-out dev: `4` official training sequences (`GOPR0374_11_00`, `GOPR0477_11_00`, `GOPR0871_11_01`, `GOPR0884_11_00`)
  - Locked test: `11` official test sequences (`1,111` blur/sharp pairs at `1280x720`)
  - Synthetic edge phantom: `36` images generated deterministically in `data/edge_phantom/` by `scripts/phase1_verify.py`

## Setup & Pretrained Checkpoints

Large datasets and model checkpoints (>100 MB) are excluded from Git. Download and place weights as follows (SHA-256 verified in `weights/SHA256SUMS.txt`):

- `weights/NAFNet-width32/NAFNet-GoPro-width32.pth` — Official [NAFNet GoPro-width32 release](https://github.com/megvii-research/NAFNet/blob/main/docs/GoPro.md)
- `weights/DeblurGAN-v2/fpn_inception.h5` (244.5 MB) & `weights/DeblurGAN-v2/fpn_mobilenet.h5` — Official [DeblurGAN-v2 weights](https://github.com/VITA-Group/DeblurGANv2)
- `bash run_all.sh` automatically clones `third_party/NAFNet` and `third_party/DeblurGANv2` if not already present.

Install PyTorch (CUDA 11.3) and Python dependencies:
```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

## One-Command Reproduction

```bash
bash run_all.sh
```

Seeds are fixed (`seed: 42`, `intervention.seeds: [101, 202, 303]`) and printed in execution logs under `results/logs/` (`phase1_gate1.log`, `phase2_gate2.log`, `phase3_tune.log`, `phase3_train_3seeds.log`, `phase3_eval_and_phase4.log`).

## Hardware & Runtime

- **GPU (training & batch eval):** NVIDIA GeForce RTX 4050 Laptop GPU (`1.11.0+cu113`, Python `3.9.13`)
- **CPU timing protocol:** Median wall-clock seconds per `1280x720` frame over `30` fixed test images for baselines (and `2` warmup-checked frames for Arm D, `batch=1`, `fp32`, `8` threads, `3` warm-up passes, single session).
- **Evaluation scope:** Full `N = 1,111` GoPro test frames for Phase 2 baselines (`A`, `b`, `c`, `d`); `N = 220` stratified test frames (20/sequence across 11 sequences) for Phase 3/4 arms (`C`, `D`, `E1`, `E2`), with `N = 55` frames each for auxiliary seeds `202`/`303` and `N = 110` for the sharp-input control.

## Main Results on GoPro Test

| Arm / System | N | PSNR (dB) [95% Seq CI] | SSIM 3-D | SSIM Ch. | LPIPS | RI+ (%) | RI- (%) | RI p95 (%) | EGR | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: Blurry Input (Floor) | 1111 | 25.64 [24.32, 27.02] | 0.8597 | 0.7903 | 0.2910 | 0.959 | 0.859 | 10.501 | 0.5131 | 0.000 |
| b: DeblurGAN-v2 MobileNet | 1111 | 26.86 [25.54, 28.26] | 0.8796 | 0.8197 | 0.1596 | 0.757 | 0.490 | 7.326 | 0.7375 | 1.146 |
| c: DeblurGAN-v2 Inception | 1111 | 29.21 [28.07, 30.34] | 0.9204 | 0.8790 | 0.1152 | 0.317 | 0.274 | 3.323 | 0.8486 | 3.868 |
| B: NAFNet-width32 (TLC) | 1111 | 32.87 [31.92, 33.84] | 0.9606 | 0.9378 | 0.0927 | 0.079 | 0.077 | 0.471 | 0.9352 | 10.972 |
| C: Extra-Train Control | 220 | 32.82 [31.76, 33.91] | — | 0.9375 | 0.0940 | 0.076 | 0.076 | 0.437 | 0.9356 | 10.723 |
| D: Intervention (3 seeds) | 220 | 32.81 [31.75, 33.91] | — | 0.9377 | 0.0942 | 0.081 | 0.081 | 0.500 | 0.9496 | 10.636 |
| E1: Turn-Down Control | 220 | 32.48 [31.45, 33.55] | — | 0.9338 | 0.0970 | 0.081 | 0.081 | 0.541 | 0.8733 | 10.972 |
| E2: Local-Range Postproc | 220 | 31.88 [30.86, 32.90] | — | 0.9330 | 0.0882 | 0.199 | 0.199 | 2.476 | 1.0430 | 10.615 |

## Credits & Reused Assets

- **NAFNet / BasicSR / TLC:** Chen et al., ECCV 2022 & Chu et al., ECCV 2022 (`third_party/NAFNet`)
- **DeblurGAN-v2:** Kupyn et al., ICCV 2019 (`third_party/DeblurGANv2`)
- **GOPRO_Large Dataset:** Nah et al., CVPR 2017 (CC BY 4.0)
- **Perceptual & Profiling Packages:** `lpips` (Zhang et al., CVPR 2018), `thop`

## AI-Assistance Declaration

Experimental design follows `Project Proposal.pdf`. Implementation of the verification harness, synthetic phantom, differentiable auxiliary losses, report/slide builders, and documentation was assisted by an AI coding agent and verified locally through automated pass/fail gate outputs.
