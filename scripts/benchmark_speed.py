import sys
from pathlib import Path
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
NAFNET_DIR = ROOT / "third_party" / "NAFNet"
DEBLURGAN_DIR = ROOT / "third_party" / "DeblurGANv2"

sys.path.insert(0, str(NAFNET_DIR))
sys.path.insert(0, str(DEBLURGAN_DIR))

from basicsr.models.archs.NAFNet_arch import NAFNetLocal
from models.networks import get_generator

INPUT = ROOT / "GOPRO_Large" / "test" / "GOPR0384_11_00" / "blur" / "000001.png"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")


def load_nafnet():
    model = NAFNetLocal(
        img_channel=3,
        width=32,
        enc_blk_nums=[1, 1, 1, 28],
        middle_blk_num=1,
        dec_blk_nums=[1, 1, 1, 1],
    )

    ckpt = torch.load(
        ROOT / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth",
        map_location=device
    )

    model.load_state_dict(ckpt["params"], strict=True)
    return model.to(device).eval()


def load_deblurgan(g_name, weight_name):
    config = {
        "g_name": g_name,
        "norm_layer": "instance"
    }

    model = get_generator(config)

    ckpt = torch.load(
        ROOT / "weights" / "DeblurGAN-v2" / weight_name,
        map_location=device
    )

    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval()


def prepare(path, pad=False):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]

    if pad:
        ph = (32 - h % 32) % 32
        pw = (32 - w % 32) % 32
        img = cv2.copyMakeBorder(
            img, 0, ph, 0, pw, cv2.BORDER_REFLECT
        )

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)


def benchmark(name, model, tensor, runs=50):
    print(f"\n{name}")

    with torch.no_grad():
        # Warm-up
        for _ in range(10):
            model(tensor)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        for _ in range(runs):
            model(tensor)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

    avg_ms = (elapsed / runs) * 1000
    fps = 1000 / avg_ms

    print(f"Runs: {runs}")
    print(f"Average: {avg_ms:.2f} ms/image")
    print(f"FPS: {fps:.2f}")

    return avg_ms, fps


image_nafnet = prepare(INPUT, pad=False)
image_deblurgan = prepare(INPUT, pad=True)

nafnet = load_nafnet()

inception = load_deblurgan(
    "fpn_inception",
    "fpn_inception.h5"
)

mobilenet = load_deblurgan(
    "fpn_mobilenet",
    "fpn_mobilenet.h5"
)

results = {}

results["NAFNet-width32"] = benchmark(
    "NAFNet-width32",
    nafnet,
    image_nafnet
)

results["DeblurGAN-v2-Inception"] = benchmark(
    "DeblurGAN-v2-Inception",
    inception,
    image_deblurgan
)

results["DeblurGAN-v2-MobileNet"] = benchmark(
    "DeblurGAN-v2-MobileNet",
    mobilenet,
    image_deblurgan
)

print("\n===== RUNTIME RESULTS =====")

for name, (ms, fps) in results.items():
    print(f"{name}: {ms:.2f} ms/image | {fps:.2f} FPS")
