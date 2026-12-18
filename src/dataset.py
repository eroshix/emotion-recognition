"""Shared PyTorch dataset for the RAVDESS frame clips (used by every video experiment).

Each item is one performance:
    frames : float tensor (16, 3, H, W), normalized   (T, C, H, W; models that need (C, T, H, W) permute it)
    label  : int, 0..7  (emotion code 1..8 minus 1, see EMOTIONS)
    pid    : str, performance_id (needed to save per-clip test predictions)

Where the data is ("data root" = the folder that contains frames_full_224/, audio_speech/, index.csv):
    - default: <repo>/data/processed
    - or set the environment variable RAVDESS_DATA_ROOT, or pass data_root=... (e.g. the Kaggle dataset folder)
File paths are built from performance_id and actor, so the same code works locally and on Kaggle.

Normalization (agreed 2026-12-18): mean / std per color channel are computed from the TRAINING clips of each
fold only, and the same values are used for that fold's val and test clips. They are stored in
splits/norm_stats.json so everyone uses identical numbers. Pretrained models can pass their own mean / std.

Augmentation (agreed 2026-12-18): optional, OFF by default. When on: random horizontal flip and a mild random
crop, applied identically to all 16 frames of a clip.

Usage (from the repository root, with .venv active):
    python src/dataset.py        # computes splits/norm_stats.json (if missing) and runs a quick self-check
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPLITS = REPO_ROOT / "splits" / "splits.csv"
NORM_STATS_PATH = REPO_ROOT / "splits" / "norm_stats.json"

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]  # label 0..7
FOLDS = [f"actor_fold{k}" for k in range(1, 5)] + [f"random_fold{k}" for k in range(1, 5)]
CACHED_SIZE = 224


def default_data_root():
    env = os.environ.get("RAVDESS_DATA_ROOT")
    return Path(env) if env else REPO_ROOT / "data" / "processed"


def frames_path(data_root, performance_id, actor):
    return Path(data_root) / "frames_full_224" / f"Actor_{int(actor):02d}" / f"{performance_id}.npy"


def audio_path(data_root, performance_id, actor):
    return Path(data_root) / "audio_speech" / f"Actor_{int(actor):02d}" / f"03-{performance_id}.wav"


def load_split(fold, role, splits_path=DEFAULT_SPLITS):
    """Rows of splits.csv that belong to `role` ("train", "val" or "test") in column `fold` (e.g. "actor_fold1")."""
    splits = pd.read_csv(splits_path)
    if fold not in splits.columns:
        raise ValueError(f"unknown fold '{fold}', expected one of {FOLDS}")
    return splits[splits[fold] == role].reset_index(drop=True)


def compute_norm_stats(data_root, fold, splits_path=DEFAULT_SPLITS):
    """Per-channel mean and std (pixel values scaled to 0..1) over all frames of the training clips of `fold`."""
    rows = load_split(fold, "train", splits_path)
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for row in rows.itertuples():
        x = np.load(frames_path(data_root, row.performance_id, row.actor)).reshape(-1, 3).astype(np.float64) / 255.0
        total += x.sum(axis=0)
        total_sq += (x ** 2).sum(axis=0)
        count += x.shape[0]
    mean = total / count
    std = np.sqrt(total_sq / count - mean ** 2)
    return mean.tolist(), std.tolist()


def load_norm_stats(fold, path=NORM_STATS_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python src/dataset.py` once to create it.")
    stats = json.loads(Path(path).read_text())
    return stats[fold]["mean"], stats[fold]["std"]


class RavdessFrames(Dataset):
    def __init__(self, fold, role, data_root=None, splits_path=DEFAULT_SPLITS, size=224,
                 mean=None, std=None, augment=False, preload=False):
        """
        fold      : column of splits.csv, e.g. "actor_fold1" or "random_fold3"
        role      : "train", "val" or "test"
        size      : output frame size (224 = as cached; e.g. 112 for R(2+1)D or the resolution ablation)
        mean, std : 3 values each; default = this fold's training statistics from splits/norm_stats.json
        augment   : random flip + mild crop (use only for training)
        preload   : keep all clips of this split in memory (faster epochs, ~2.4 MB per clip)
        """
        self.data_root = Path(data_root) if data_root else default_data_root()
        self.rows = load_split(fold, role, splits_path)
        self.size = size
        self.augment = augment
        if mean is None or std is None:
            mean, std = load_norm_stats(fold)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.cache = [self._read(i) for i in range(len(self.rows))] if preload else None

    def __len__(self):
        return len(self.rows)

    def _read(self, i):
        row = self.rows.iloc[i]
        return np.load(frames_path(self.data_root, row["performance_id"], row["actor"]))

    def _augment(self, x):
        """x: (T, C, H, W). Same random flip and crop for every frame of the clip."""
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[3])
        h, w = x.shape[-2:]
        scale = 0.8 + 0.2 * torch.rand(1).item()  # keep 80-100% of each side
        ch, cw = int(h * scale), int(w * scale)
        top = torch.randint(0, h - ch + 1, (1,)).item()
        left = torch.randint(0, w - cw + 1, (1,)).item()
        x = x[..., top:top + ch, left:left + cw]
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=True)

    def __getitem__(self, i):
        clip = self.cache[i] if self.cache is not None else self._read(i)  # (T, H, W, C) uint8
        x = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255.0     # (T, C, H, W) in 0..1
        if self.augment:
            x = self._augment(x)
        if self.size != x.shape[-1]:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        row = self.rows.iloc[i]
        return x, int(row["emotion_code"]) - 1, row["performance_id"]


def main():
    parser = argparse.ArgumentParser(description="Compute normalization statistics and check the dataset.")
    parser.add_argument("--data-root", default=None, help="folder with frames_full_224/ (default: data/processed)")
    parser.add_argument("--recompute", action="store_true", help="recompute splits/norm_stats.json")
    args = parser.parse_args()
    data_root = Path(args.data_root) if args.data_root else default_data_root()
    print(f"Data root: {data_root}")

    if args.recompute or not NORM_STATS_PATH.exists():
        stats = {}
        for fold in FOLDS:
            mean, std = compute_norm_stats(data_root, fold)
            stats[fold] = {"mean": [round(v, 6) for v in mean], "std": [round(v, 6) for v in std]}
            print(f"  {fold}: mean {stats[fold]['mean']}, std {stats[fold]['std']}")
        NORM_STATS_PATH.write_text(json.dumps(stats, indent=2))
        print(f"Saved {NORM_STATS_PATH.relative_to(REPO_ROOT)}")
    else:
        print(f"Using existing {NORM_STATS_PATH.relative_to(REPO_ROOT)}")

    print("\nSelf-check on actor_fold1:")
    for role in ("train", "val", "test"):
        ds = RavdessFrames("actor_fold1", role, data_root=data_root)
        print(f"  {role:5s}: {len(ds)} clips")
    ds = RavdessFrames("actor_fold1", "train", data_root=data_root, augment=True, size=112)
    x, y, pid = ds[0]
    print(f"  one item (augment on, size 112): frames {tuple(x.shape)}, label {y} ({EMOTIONS[y]}), id {pid}")
    batch_x, batch_y, _ = next(iter(DataLoader(RavdessFrames("actor_fold1", "val", data_root=data_root),
                                               batch_size=8, shuffle=False)))
    print(f"  one batch (size 224): frames {tuple(batch_x.shape)}, labels {batch_y.tolist()}")
    print(f"  batch mean {batch_x.mean():.3f}, std {batch_x.std():.3f}  (should be roughly 0 and 1)")
    print("Done.")


if __name__ == "__main__":
    main()
