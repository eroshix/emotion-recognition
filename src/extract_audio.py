"""Extract log-mel spectrograms from RAVDESS audio-only (03) files and compute per-fold norm stats.

Output:
  data/processed/mel_specs/Actor_XX/<performance_id>.npy   float32 array of shape (128, 251)
  splits/audio_norm_stats.json                             per-fold train mean/std (committed to repo)

Usage (from the repository root, with .venv active):
    python src/extract_audio.py
    python src/extract_audio.py --data-root /path/to/data
"""

import argparse
import json
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from dataset import DEFAULT_SPLITS, FOLDS, REPO_ROOT, audio_path, default_data_root, load_split

AUDIO_NORM_STATS_PATH = REPO_ROOT / "splits" / "audio_norm_stats.json"

TARGET_SR = 16000
DURATION_SEC = 4.0
TARGET_SAMPLES = int(TARGET_SR * DURATION_SEC)  # 64,000 samples

N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
FMIN = 20
FMAX = 8000


def mel_path(data_root, performance_id, actor):
    return Path(data_root) / "mel_specs" / f"Actor_{int(actor):02d}" / f"{performance_id}.npy"


def load_and_fix_audio(wav_path):
    """Read wav, convert to mono if needed, resample to TARGET_SR, and pad/crop to TARGET_SAMPLES."""
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

    n = len(y)
    if n > TARGET_SAMPLES:
        start = (n - TARGET_SAMPLES) // 2
        y = y[start:start + TARGET_SAMPLES]
    elif n < TARGET_SAMPLES:
        pad_total = TARGET_SAMPLES - n
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode="constant")
    return y


def compute_log_mel(y):
    """Compute log-mel spectrogram in dB with shape (N_MELS, T)."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=TARGET_SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)


def compute_audio_norm_stats(data_root, fold, splits_path=DEFAULT_SPLITS):
    """Compute scalar mean and std over all training log-mel spectrograms of `fold`."""
    rows = load_split(fold, "train", splits_path)
    total = 0.0
    total_sq = 0.0
    count = 0
    for row in rows.itertuples():
        x = np.load(mel_path(data_root, row.performance_id, row.actor)).astype(np.float64)
        total += x.sum()
        total_sq += (x ** 2).sum()
        count += x.size
    mean = total / count
    std = float(np.sqrt(total_sq / count - mean ** 2))
    return float(mean), std


def main():
    parser = argparse.ArgumentParser(description="Extract log-mel spectrograms and compute norm stats.")
    parser.add_argument("--data-root", default=None, help="folder with audio_speech/ (default: data/processed)")
    parser.add_argument("--recompute-stats", action="store_true", help="recompute splits/audio_norm_stats.json")
    args = parser.parse_args()

    data_root = Path(args.data_root) if args.data_root else default_data_root()
    print(f"Data root: {data_root}")

    import pandas as pd
    splits = pd.read_csv(DEFAULT_SPLITS)
    todo = [r for r in splits.itertuples() if not mel_path(data_root, r.performance_id, r.actor).exists()]
    print(f"Total clips: {len(splits)} | Already extracted: {len(splits) - len(todo)} | To do: {len(todo)}")

    for i, row in enumerate(todo, start=1):
        wav = audio_path(data_root, row.performance_id, row.actor)
        out = mel_path(data_root, row.performance_id, row.actor)
        y = load_and_fix_audio(wav)
        spec = compute_log_mel(y)

        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(spec))
        os.replace(tmp, out)

        if i % 200 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} spectrograms extracted (shape: {spec.shape})")

    if args.recompute_stats or not AUDIO_NORM_STATS_PATH.exists():
        print("\nComputing per-fold audio normalization stats (train clips only)...")
        stats = {}
        for fold in FOLDS:
            mean, std = compute_audio_norm_stats(data_root, fold)
            stats[fold] = {"mean": round(mean, 6), "std": round(std, 6)}
            print(f"  {fold:14s}: mean={stats[fold]['mean']}, std={stats[fold]['std']}")
        AUDIO_NORM_STATS_PATH.write_text(json.dumps(stats, indent=2))
        print(f"Saved {AUDIO_NORM_STATS_PATH.relative_to(REPO_ROOT)}")
    else:
        print(f"Using existing {AUDIO_NORM_STATS_PATH.relative_to(REPO_ROOT)}")

    print("Done.")


if __name__ == "__main__":
    main()