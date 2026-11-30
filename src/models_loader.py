"""Unified model loading, inference, MACs/params, and CPU timing utilities."""

import copy
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from thop import profile

ROOT = Path(__file__).resolve().parents[1]
NAFNET_DIR = ROOT / "third_party" / "NAFNet"
DEBLURGAN_DIR = ROOT / "third_party" / "DeblurGANv2"

if str(NAFNET_DIR) not in sys.path:
    sys.path.insert(0, str(NAFNET_DIR))
if str(DEBLURGAN_DIR) not in sys.path:
    sys.path.insert(0, str(DEBLURGAN_DIR))

from basicsr.models.archs.NAFNet_arch import NAFNet, NAFNetLocal  # noqa: E402
from models.networks import get_generator  # noqa: E402


def load_nafnet(
    weights_path: Path,
    device: torch.device,
    use_tlc: bool = True,
    state_dict: dict = None,
) -> nn.Module:
    """Load NAFNet-width32 (with or without NAFNetLocal TLC wrapper)."""
    cls = NAFNetLocal if use_tlc else NAFNet
    model = cls(
        img_channel=3,
        width=32,
        enc_blk_nums=[1, 1, 1, 28],
        middle_blk_num=1,
        dec_blk_nums=[1, 1, 1, 1],
    )
    if state_dict is None:
        ckpt = torch.load(str(weights_path), map_location=device)
        sd = ckpt["params"] if "params" in ckpt else ckpt
    else:
        sd = state_dict
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def load_deblurgan(g_name: str, weights_path: Path, device: torch.device) -> nn.Module:
    """Load DeblurGAN-v2 generator (`fpn_inception` or `fpn_mobilenet`) in official train(True) inference mode."""
    config = {"g_name": g_name, "norm_layer": "instance"}
    model = get_generator(config)
    ckpt = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    # Unwrap DataParallel when running on CPU or single device
    if isinstance(model, nn.DataParallel):
        model = model.module
    model = model.to(device)
    # Official DeblurGAN-v2 predict.py sets train(True) so norm layers use instance/batch stats
    model.train(True)
    return model


@torch.no_grad()
def infer_nafnet(model: nn.Module, img_rgb_u8: np.ndarray, device: torch.device) -> np.ndarray:
    """Run NAFNet inference on an 8-bit RGB image and return 8-bit RGB uint8."""
    inp = img_rgb_u8.astype(np.float32) / 255.0
    tensor = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
    out = model(tensor).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


@torch.no_grad()
def infer_deblurgan(
    model: nn.Module,
    img_rgb_u8: np.ndarray,
    device: torch.device,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """Run DeblurGAN-v2 inference using [-1, 1] normalization and 32-multiple padding."""
    h, w = img_rgb_u8.shape[:2]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph > 0 or pw > 0:
        border = cv2.BORDER_REFLECT if pad_mode == "reflect" else cv2.BORDER_CONSTANT
        img_p = cv2.copyMakeBorder(img_rgb_u8, 0, ph, 0, pw, border, value=(0, 0, 0))
    else:
        img_p = img_rgb_u8
    inp = (img_p.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
    out = model(tensor).squeeze(0).permute(1, 2, 0).cpu().numpy()
    out = np.clip((out + 1.0) / 2.0 * 255.0, 0.0, 255.0).round().astype(np.uint8)
    return out[:h, :w]


def count_macs_and_params(model: nn.Module, height: int = 720, width: int = 1280, pad_32: bool = False) -> Dict[str, float]:
    """Count MACs (GMACs) and parameters (M) at 1280x720 on a deep copy so thop hooks never touch model."""
    device = next(model.parameters()).device
    if pad_32:
        height = ((height + 31) // 32) * 32
        width = ((width + 31) // 32) * 32
    dummy = torch.zeros(1, 3, height, width, device=device)
    model_copy = copy.deepcopy(model)
    macs, params = profile(model_copy, inputs=(dummy,), verbose=False)
    del model_copy
    return {
        "gmacs": float(macs) / 1e9,
        "params_m": float(params) / 1e6,
    }
