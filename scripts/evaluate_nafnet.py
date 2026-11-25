from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import cv2

ROOT = Path(__file__).resolve().parents[1]

RESULT = ROOT / "results" / "comparison" / "nafnet_000001.png"
GT = ROOT / "GOPRO_Large" / "test" / "GOPR0384_11_00" / "sharp" / "000001.png"

result = cv2.cvtColor(cv2.imread(str(RESULT)), cv2.COLOR_BGR2RGB)
gt = cv2.cvtColor(cv2.imread(str(GT)), cv2.COLOR_BGR2RGB)

psnr = peak_signal_noise_ratio(gt, result, data_range=255)
ssim = structural_similarity(gt, result, channel_axis=2, data_range=255)

print(f"NAFNet PSNR: {psnr:.4f} dB")
print(f"NAFNet SSIM: {ssim:.6f}")
