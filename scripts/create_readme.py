from pathlib import Path

text = """# Image Deblurring Model Comparison

Comparative evaluation of NAFNet and DeblurGAN-v2 on the GOPRO_Large dataset.

## Models

- NAFNet-width32
- DeblurGAN-v2 Inception
- DeblurGAN-v2 MobileNet

## Dataset

- GOPRO_Large
- Test pairs: 1,111
- Resolution: 1280 x 720

## Benchmark Results

| Model | PSNR (dB) | SSIM | FPS |
|---|---:|---:|---:|
| NAFNet-width32 | 32.8820 | 0.938568 | 2.26 |
| DeblurGAN-v2 Inception | 21.7586 | 0.759875 | 7.13 |
| DeblurGAN-v2 MobileNet | 24.6310 | 0.773303 | 26.17 |

## Conclusion

NAFNet-width32 achieved the best restoration quality.

DeblurGAN-v2 MobileNet achieved the highest inference speed at 26.17 FPS.

Compared with DeblurGAN-v2 MobileNet, NAFNet-width32 improved:

- PSNR by 8.2510 dB
- SSIM by 0.165265

However, MobileNet was approximately 11.58x faster than NAFNet.

## Project Structure

- GOPRO_Large/
- scripts/
- third_party/
- weights/
- results/

## Results

The final benchmark results and visualizations are available in:

results/final/

Files include:

- benchmark_results.csv
- benchmark_summary.csv
- benchmark_report.md
- psnr_comparison.png
- ssim_comparison.png
- fps_comparison.png
- visual_comparison.png
"""

Path("README.md").write_text(text, encoding="utf-8")
print("README created successfully")
