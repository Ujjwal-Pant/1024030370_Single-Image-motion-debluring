from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "report"
OUT.mkdir(parents=True, exist_ok=True)

models = [
    "NAFNet-width32",
    "DeblurGAN-v2 Inception",
    "DeblurGAN-v2 MobileNet"
]

psnr = [32.8820, 21.7586, 24.6310]
ssim = [0.938568, 0.759875, 0.773303]
fps = [2.26, 7.13, 26.17]


def make_chart(values, ylabel, title, filename, fmt):
    plt.figure(figsize=(9, 6))
    bars = plt.bar(models, values)

    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            format(value, fmt),
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200)
    plt.close()


make_chart(
    psnr,
    "PSNR (dB)",
    "GoPro Test Set - PSNR Comparison",
    "psnr_comparison.png",
    ".4f"
)

make_chart(
    ssim,
    "SSIM",
    "GoPro Test Set - SSIM Comparison",
    "ssim_comparison.png",
    ".6f"
)

make_chart(
    fps,
    "Frames per Second",
    "Inference Speed Comparison",
    "fps_comparison.png",
    ".2f"
)

print(f"Charts saved to: {OUT}")
