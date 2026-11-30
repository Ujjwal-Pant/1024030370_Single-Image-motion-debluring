# Image Deblurring Benchmark Report

## Dataset

Dataset: GOPRO_Large  
Test images: 1,111  
Resolution: 1280 x 720  
Task: Single-image motion deblurring

## Models

- NAFNet-width32
- DeblurGAN-v2 Inception
- DeblurGAN-v2 MobileNet

## Benchmark Results

| Model | PSNR (dB) | SSIM | FPS |
|---|---:|---:|---:|
| NAFNet-width32 | 32.8820 | 0.938568 | 2.26 |
| DeblurGAN-v2 Inception | 21.7586 | 0.759875 | 7.13 |
| DeblurGAN-v2 MobileNet | 24.6310 | 0.773303 | 26.17 |

## Quality Comparison

NAFNet-width32 achieved the highest image restoration quality on the GOPRO test set.

Compared with DeblurGAN-v2 MobileNet:

- PSNR improvement: +8.2510 dB
- SSIM improvement: +0.165265

Compared with DeblurGAN-v2 Inception:

- PSNR improvement: +11.1234 dB
- SSIM improvement: +0.178693

## Speed Comparison

DeblurGAN-v2 MobileNet was the fastest model at 26.17 FPS.

Relative to NAFNet-width32:

- MobileNet was approximately 11.58x faster.
- Inception was approximately 3.15x faster.

## Conclusion

NAFNet-width32 provides the best reconstruction quality among the three evaluated models, but has the lowest inference speed.

DeblurGAN-v2 MobileNet provides substantially higher inference speed at the cost of lower restoration quality.

Therefore:

- Best quality: NAFNet-width32
- Best speed: DeblurGAN-v2 MobileNet
- Best middle ground: DeblurGAN-v2 Inception

The benchmark demonstrates the expected quality-speed tradeoff between the models.

## Generated Results

- benchmark_summary.csv
- psnr_comparison.png
- ssim_comparison.png
- fps_comparison.png
- benchmark_results.csv

