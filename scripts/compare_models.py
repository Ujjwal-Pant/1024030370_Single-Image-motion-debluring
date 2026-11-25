import sys
from pathlib import Path

import cv2
import numpy as np
import torch

NAFNET_DIR = Path(__file__).resolve().parents[1] / "third_party" / "NAFNet"
sys.path.insert(0, str(NAFNET_DIR))

from basicsr.models.archs.NAFNet_arch import NAFNetLocal

INPUT = Path(__file__).resolve().parents[1] / "GOPRO_Large" / "test" / "GOPR0384_11_00" / "blur" / "000001.png"
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "comparison" / "nafnet_000001.png"
WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "NAFNet-width32" / "NAFNet-GoPro-width32.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = NAFNetLocal(
    img_channel=3,
    width=32,
    enc_blk_nums=[1, 1, 1, 28],
    middle_blk_num=1,
    dec_blk_nums=[1, 1, 1, 1],
)

checkpoint = torch.load(WEIGHTS, map_location=device)
model.load_state_dict(checkpoint["params"], strict=True)
model = model.to(device)
model.eval()

img = cv2.imread(str(INPUT), cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(INPUT)

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img.astype(np.float32) / 255.0

tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(tensor)

output = output.clamp(0, 1)
output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
output = (output * 255.0).round().astype(np.uint8)
output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUTPUT), output)

print(f"NAFNet inference complete: {OUTPUT}")
