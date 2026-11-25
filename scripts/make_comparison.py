from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "comparison"

images = [
    ("Blurred", ROOT / "GOPRO_Large" / "test" / "GOPR0384_11_00" / "blur" / "000001.png"),
    ("NAFNet\n33.3763 dB | 0.930134", OUT / "nafnet_000001.png"),
    ("DeblurGAN Inception\n25.4304 dB | 0.746337", OUT / "deblurgan_inception_000001.png"),
    ("DeblurGAN MobileNet\n23.6816 dB | 0.690560", OUT / "deblurgan_mobilenet_000001.png"),
]

loaded = [(title, Image.open(path).convert("RGB")) for title, path in images]

w, h = loaded[0][1].size
label_h = 70

canvas = Image.new("RGB", (w * 2, (h + label_h) * 2), "white")
draw = ImageDraw.Draw(canvas)

for i, (title, img) in enumerate(loaded):
    x = (i % 2) * w
    y = (i // 2) * (h + label_h)

    canvas.paste(img, (x, y + label_h))
    draw.text((x + 20, y + 20), title, fill="black")

output = OUT / "visual_comparison.png"
canvas.save(output)

print(f"Saved: {output}")
