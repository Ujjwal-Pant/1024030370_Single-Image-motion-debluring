import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEBLURGAN_DIR = ROOT / "third_party" / "DeblurGANv2"
sys.path.insert(0, str(DEBLURGAN_DIR))

from models.networks import get_generator

INPUT = ROOT / "GOPRO_Large" / "test" / "GOPR0384_11_00" / "blur" / "000001.png"
OUTPUT = ROOT / "results" / "comparison" / "deblurgan_inception_000001.png"
WEIGHTS = ROOT / "weights" / "DeblurGAN-v2" / "fpn_inception.h5"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

config = yaml.safe_load(
    open(DEBLURGAN_DIR / "config" / "config.yaml", encoding="utf-8")
)

model = get_generator(config["model"])

checkpoint = torch.load(WEIGHTS, map_location=device)
model.load_state_dict(checkpoint["model"], strict=True)

model = model.to(device)
model.eval()

img = cv2.imread(str(INPUT), cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(INPUT)

original_h, original_w = img.shape[:2]

# Pad to multiples of 32.
pad_h = (32 - original_h % 32) % 32
pad_w = (32 - original_w % 32) % 32

img_padded = cv2.copyMakeBorder(
    img,
    0, pad_h,
    0, pad_w,
    cv2.BORDER_REFLECT
)

img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
img_rgb = img_rgb.astype(np.float32) / 255.0

tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(tensor)

output = output.clamp(0, 1)
output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
output = (output * 255.0).round().astype(np.uint8)

# Remove padding.
output = output[:original_h, :original_w]

output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUTPUT), output)

print(f"Original size: {original_w}x{original_h}")
print(f"Padded size: {original_w + pad_w}x{original_h + pad_h}")
print(f"DeblurGAN-v2 Inception inference complete: {OUTPUT}")
