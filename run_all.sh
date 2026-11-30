#!/usr/bin/env bash
set -euo pipefail

# End-to-end gated pipeline for UCS532 P06: Single-Image Motion Deblurring
# Regenerates all calibrations, baselines, fine-tuning arms, controls, tables, figures, and logs.

PYTHON="${PYTHON:-.venv/Scripts/python.exe}"
if [ ! -f "$PYTHON" ]; then
  PYTHON="python"
fi

mkdir -p third_party results/logs

# Ensure third-party baseline repositories exist on a fresh clone
if [ ! -d "third_party/NAFNet" ]; then
  git clone https://github.com/megvii-research/NAFNet.git third_party/NAFNet
fi
if [ ! -d "third_party/DeblurGANv2" ]; then
  git clone https://github.com/VITA-Group/DeblurGANv2.git third_party/DeblurGANv2
fi

echo "=== Phase 1: Harness, Negative Controls, Calibration (Gate 1) ==="
"$PYTHON" -u scripts/phase1_verify.py | tee results/logs/phase1_gate1.log

echo "=== Phase 2: Published Baselines, Phantom, Sharp Control & O2 Audit (Gate 2) ==="
"$PYTHON" -u scripts/phase2_audit.py | tee results/logs/phase2_gate2.log

echo "=== Phase 3: Dev Tuning & Frozen 3-Seed Intervention (Gate 3) ==="
"$PYTHON" -u scripts/phase3_train_eval.py --mode tune --tune_iters 400 --final_iters 1000 | tee results/logs/phase3_tune.log
"$PYTHON" -u scripts/phase3_train_eval.py --mode run | tee results/logs/phase3_run.log

echo "=== Phase 4: Stratification, Phantom/Sharp Controls, CPU Re-timing & Figures (Gate 4) ==="
"$PYTHON" -u scripts/phase4_report.py | tee results/logs/phase4_gate4.log
"$PYTHON" -u scripts/generate_cvpr_report.py

echo "=== All phases complete. Outputs in results/phase1..phase4 and results/logs ==="
