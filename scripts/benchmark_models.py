import sys
from pathlib import Path
import csv
import time

import cv2
import numpy as np
import torch
import yaml
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
NAFNET_DIR = ROOT / "third_party" / "NAFNet"
DEBLURGAN_DIR = ROOT / "third_party" / "DeblurGANv2"

sys.path.insert(0, str(NAFNET_DIR))
sys.path.insert(0, str(DEBLURGAN_DIR))

from basicsr.models.archs.NAFNet_arch import NAFNetLocal
from models.networks import get_generator


DATASET = ROOT / "GOPRO_Large" / "test"
RESULTS = ROOT / "results" / "benchmark"
RESULTS.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


def load_nafnet():
    model = NAFNetLocal(
        img_channel=3,
        width=32,
        enc_blk_nums=[1, 1, 1, 28],
        middle_blk_num=1,
        dec_blk_nums=[1, 1, 1, 1],
    )

    weights = ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"
    ckpt = torch.load(weights, map_location=device)
    model.load_state_dict(ckpt["params"], strict=True)

    return model.to(device).eval()


def load_deblurgan(g_name, weight_name):
    config = {
        "g_name": g_name,
        "norm_layer": "instance",
    }

    model = get_generator(config)

    weights = ROOT / "weights" / "DeblurGAN-v2" / weight_name
    ckpt = torch.load(weights, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)

    return model.to(device).eval()


def prepare_image(path, pad=False):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if img is None:
        raise FileNotFoundError(path)

    h, w = img.shape[:2]

    if pad:
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32

        img = cv2.copyMakeBorder(
            img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT
        )

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device), h, w


def infer(model, tensor, h, w):
    with torch.no_grad():
        output = model(tensor)

    output = output.clamp(0, 1)
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()

    return output[:h, :w]


def evaluate_model(name, model, pad):
    blur_paths = sorted(DATASET.glob("*/blur/*.png"))

    psnr_values = []
    ssim_values = []

    start = time.time()

    for i, blur_path in enumerate(blur_paths, 1):
        gt_path = blur_path.parent.parent / "sharp" / blur_path.name

        tensor, h, w = prepare_image(blur_path, pad=pad)
        output = infer(model, tensor, h, w)

        gt = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        gt = gt.astype(np.float32) / 255.0

        psnr = peak_signal_noise_ratio(gt, output, data_range=1.0)
        ssim = structural_similarity(
            gt, output, channel_axis=2, data_range=1.0
        )

        psnr_values.append(psnr)
        ssim_values.append(ssim)

        if i % 50 == 0 or i == 1:
            elapsed = time.time() - start
            print(
                f"{name}: {i}/{len(blur_paths)} | "
                f"PSNR={np.mean(psnr_values):.4f} | "
                f"SSIM={np.mean(ssim_values):.6f} | "
                f"{elapsed:.1f}s"
            )

    return float(np.mean(psnr_values)), float(np.mean(ssim_values))


print("\nLoading NAFNet...")
nafnet = load_nafnet()

print("\nLoading DeblurGAN-v2 Inception...")
inception = load_deblurgan(
    "fpn_inception",
    "fpn_inception.h5"
)

print("\nLoading DeblurGAN-v2 MobileNet...")
mobilenet = load_deblurgan(
    "fpn_mobilenet",
    "fpn_mobilenet.h5"
)

results = []

for name, model, pad in [
    ("NAFNet-width32", nafnet, False),
    ("DeblurGAN-v2-Inception", inception, True),
    ("DeblurGAN-v2-MobileNet", mobilenet, True),
]:
    print(f"\n===== {name} =====")

    psnr, ssim = evaluate_model(name, model, pad)

    results.append({
        "model": name,
        "PSNR_dB": psnr,
        "SSIM": ssim,
    })

    print(f"{name} FINAL PSNR: {psnr:.4f} dB")
    print(f"{name} FINAL SSIM: {ssim:.6f}")


csv_path = RESULTS / "benchmark_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["model", "PSNR_dB", "SSIM"]
    )
    writer.writeheader()
    writer.writerows(results)

print("\n===== FINAL RESULTS =====")

for r in results:
    print(
        f"{r['model']}: "
        f"PSNR={r['PSNR_dB']:.4f} dB, "
        f"SSIM={r['SSIM']:.6f}"
    )

print(f"\nSaved results to: {csv_path}")
