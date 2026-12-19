"""Shared PyTorch datasets for RAVDESS audio-only and audio-visual experiments.

Classes:
  RavdessAudio       : returns (spec, label, pid) where spec is (C, 128, 251) float tensor
  RavdessAudioVisual : returns ((frames, spec), label, pid) aligned by performance_id

Works both locally (reads cached mel_specs/ if present) and on Kaggle (computes log-mel
from audio_speech/ on the fly if mel_specs/ is not cached).

Usage (from the repository root, with .venv active):
    python src/audio_dataset.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import (
    DEFAULT_SPLITS,
    EMOTIONS,
    REPO_ROOT,
    RavdessFrames,
    audio_path,
    default_data_root,
    load_split,
)
from extract_audio import (
    AUDIO_NORM_STATS_PATH,
    compute_log_mel,
    load_and_fix_audio,
    mel_path,
)


def load_audio_norm_stats(fold, path=AUDIO_NORM_STATS_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/extract_audio.py` once to create it."
        )
    stats = json.loads(Path(path).read_text())
    return float(stats[fold]["mean"]), float(stats[fold]["std"])


class RavdessAudio(Dataset):
    def __init__(
        self,
        fold,
        role,
        data_root=None,
        splits_path=DEFAULT_SPLITS,
        channels=1,
        mean=None,
        std=None,
        augment=False,
        preload=False,
    ):
        """
        fold     : column of splits.csv, e.g. "actor_fold1" or "random_fold1"
        role     : "train", "val", or "test"
        channels : 1 for scratch 2D CNN; 3 to repeat across channels for ImageNet-pretrained models
        mean/std : scalar normalization values; default = fold's training stats
        augment  : SpecAugment (frequency + time masking), use only for training
        preload  : keep all spectrograms of this split in RAM (~128 KB per clip)
        """
        if channels not in (1, 3):
            raise ValueError(f"channels must be 1 or 3, got {channels}")
        self.data_root = Path(data_root) if data_root else default_data_root()
        self.rows = load_split(fold, role, splits_path)
        self.channels = channels
        self.augment = augment

        if mean is None or std is None:
            mean, std = load_audio_norm_stats(fold)
        self.mean = float(mean)
        self.std = float(std)

        self.cache = [self._read(i) for i in range(len(self.rows))] if preload else None

    def __len__(self):
        return len(self.rows)

    def _read(self, i):
        row = self.rows.iloc[i]
        mpath = mel_path(self.data_root, row["performance_id"], row["actor"])
        if mpath.exists():
            return np.load(mpath)
        wav = audio_path(self.data_root, row["performance_id"], row["actor"])
        return compute_log_mel(load_and_fix_audio(wav))

    def _spec_augment(self, x):
        """Apply SpecAugment (1 frequency mask + 1 time mask) on (1, F, T) normalized tensor."""
        _, n_mels, n_frames = x.shape
        x = x.clone()
        # Frequency mask (up to 16 mel bins)
        f = torch.randint(0, 17, (1,)).item()
        if f > 0:
            f0 = torch.randint(0, n_mels - f + 1, (1,)).item()
            x[:, f0:f0 + f, :] = 0.0
        # Time mask (up to 25 frames, ~0.4s)
        t = torch.randint(0, 26, (1,)).item()
        if t > 0:
            t0 = torch.randint(0, n_frames - t + 1, (1,)).item()
            x[:, :, t0:t0 + t] = 0.0
        return x

    def __getitem__(self, i):
        spec = self.cache[i] if self.cache is not None else self._read(i)  # (F, T) float32
        x = torch.from_numpy(spec).unsqueeze(0).float()                    # (1, F, T)
        x = (x - self.mean) / self.std
        if self.augment:
            x = self._spec_augment(x)
        if self.channels == 3:
            x = x.repeat(3, 1, 1)
        row = self.rows.iloc[i]
        return x, int(row["emotion_code"]) - 1, row["performance_id"]


class RavdessAudioVisual(Dataset):
    """Paired video + audio dataset returning ((frames, spec), label, pid)."""

    def __init__(
        self,
        fold,
        role,
        data_root=None,
        splits_path=DEFAULT_SPLITS,
        frame_size=224,
        frame_mean=None,
        frame_std=None,
        audio_channels=1,
        augment=False,
        preload_audio=True,
        preload_frames=False,
    ):
        self.frames_ds = RavdessFrames(
            fold=fold,
            role=role,
            data_root=data_root,
            splits_path=splits_path,
            size=frame_size,
            mean=frame_mean,
            std=frame_std,
            augment=augment,
            preload=preload_frames,
        )
        self.audio_ds = RavdessAudio(
            fold=fold,
            role=role,
            data_root=data_root,
            splits_path=splits_path,
            channels=audio_channels,
            augment=augment,
            preload=preload_audio,
        )
        assert len(self.frames_ds) == len(self.audio_ds)

    def __len__(self):
        return len(self.audio_ds)

    def __getitem__(self, i):
        frames, label_v, pid_v = self.frames_ds[i]
        spec, label_a, pid_a = self.audio_ds[i]
        assert pid_v == pid_a and label_v == label_a
        return (frames, spec), label_a, pid_a


def main():
    parser = argparse.ArgumentParser(description="Self-check RavdessAudio and RavdessAudioVisual.")
    parser.add_argument("--data-root", default=None, help="data root folder (default: data/processed)")
    args = parser.parse_args()
    data_root = Path(args.data_root) if args.data_root else default_data_root()

    print(f"Data root: {data_root}\nSelf-check on actor_fold1:")
    for role in ("train", "val", "test"):
        ds = RavdessAudio("actor_fold1", role, data_root=data_root)
        print(f"  {role:5s}: {len(ds)} clips")

    ds_aug = RavdessAudio("actor_fold1", "train", data_root=data_root, channels=3, augment=True)
    x, y, pid = ds_aug[0]
    print(f"  one audio item (3ch, augment): {tuple(x.shape)}, label {y} ({EMOTIONS[y]}), id {pid}")

    batch_x, batch_y, _ = next(
        iter(DataLoader(RavdessAudio("actor_fold1", "val", data_root=data_root), batch_size=8))
    )
    print(f"  audio batch: {tuple(batch_x.shape)}, mean {batch_x.mean():.3f}, std {batch_x.std():.3f}")

    av_ds = RavdessAudioVisual("actor_fold1", "val", data_root=data_root, frame_size=112, preload_audio=False)
    (v, a), y_av, pid_av = av_ds[0]
    print(f"  AV item: frames {tuple(v.shape)}, spec {tuple(a.shape)}, label {y_av}, id {pid_av}")
    print("Done.")


if __name__ == "__main__":
    main()