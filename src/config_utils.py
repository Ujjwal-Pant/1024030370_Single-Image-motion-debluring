"""Configuration, frozen dataset splits, path guard, and bootstrap utilities."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "experiment.yaml"


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(cfg: Dict, path: Path = DEFAULT_CONFIG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def get_split_pairs(cfg: Dict, split: str, blur_dir_name: str = "blur") -> List[Tuple[str, Path, Path]]:
    """Return sorted list of (seq_name, blur_path, sharp_path) for 'train', 'dev', or 'test'."""
    root = ROOT / cfg["dataset"]["root"]
    if split == "train":
        subdir = "train"
        seqs = cfg["dataset"]["train_sequences"]
    elif split == "dev":
        subdir = "train"
        seqs = cfg["dataset"]["dev_sequences"]
    elif split == "test":
        subdir = "test"
        seqs = cfg["dataset"]["test_sequences"]
    else:
        raise ValueError(f"Unknown split: {split}")

    pairs: List[Tuple[str, Path, Path]] = []
    for seq in seqs:
        sharp_dir = root / subdir / seq / "sharp"
        blur_dir = root / subdir / seq / blur_dir_name
        for sp in sorted(sharp_dir.glob("*.png")):
            bp = blur_dir / sp.name
            if not bp.exists():
                raise FileNotFoundError(f"Missing blurry pair: {bp}")
            pairs.append((seq, bp, sp))
    return pairs


def get_fixed_runtime_list(cfg: Dict, n_images: int = 30) -> List[Tuple[str, Path]]:
    """Return deterministic fixed list of 30 test images across all 11 test sequences."""
    pairs = get_split_pairs(cfg, "test", blur_dir_name="blur")
    by_seq: Dict[str, List[Tuple[str, Path]]] = {}
    for seq, bp, _ in pairs:
        by_seq.setdefault(seq, []).append((seq, bp))
    # Pick evenly spaced indices across sequences until we have n_images
    selected: List[Tuple[str, Path]] = []
    seqs = sorted(by_seq.keys())
    idx = 0
    while len(selected) < n_images:
        added = False
        for seq in seqs:
            lst = by_seq[seq]
            pos = (idx * len(lst)) // 3
            if pos < len(lst):
                item = lst[pos]
                if item not in selected:
                    selected.append(item)
                    added = True
                    if len(selected) >= n_images:
                        break
        idx += 1
        if not added:
            break
    return selected


def assert_test_unlocked(cfg: Dict, output_path: Path, allow_baseline: bool = False) -> None:
    """Path guard preventing accidental test-set evaluation before config is frozen (Sec 6.3 & Gate 1)."""
    if allow_baseline:
        return
    if not cfg.get("intervention", {}).get("frozen", False):
        raise RuntimeError(
            f"Path guard blocked writing {output_path}: intervention config is not frozen yet!"
        )


def cluster_bootstrap_ci(
    seq_names: np.ndarray,
    values: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute (mean, ci_low_95, ci_high_95) resampling whole sequences with replacement (Sec 4 & 6.1)."""
    rng = np.random.default_rng(seed)
    unique_seqs = np.unique(seq_names)
    seq_vals = [values[seq_names == s] for s in unique_seqs]
    point_mean = float(np.mean(values))
    k = len(unique_seqs)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.integers(0, k, size=k)
        sample = np.concatenate([seq_vals[c] for c in chosen])
        boots[i] = np.mean(sample)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point_mean, float(lo), float(hi)
