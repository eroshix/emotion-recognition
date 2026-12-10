"""Inspect the downloaded RAVDESS speech files (read-only, changes nothing).

Prints a summary of:
  1. File names: are they all valid, how many files per modality / emotion / actor,
     does every performance have all three versions (01 AV, 02 video-only, 03 audio-only)?
  2. Videos (.mp4): resolution, frames per second, duration.
  3. Audio (.wav): sample rate, channels, duration.
  4. Audio vs. video duration of the same performance.
  5. Are the frames of 01 (audio-visual) and 02 (video-only) identical? (random sample)

Usage (from the repository root, with .venv active):
    python src/inspect_data.py

RAVDESS file name format (7 two-digit fields), e.g. 01-01-06-01-02-01-12.mp4:
  modality - vocal channel - emotion - intensity - statement - repetition - actor
"""

import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
AUDIO_DIR = RAW_DIR / "audio_speech"
VIDEO_DIR = RAW_DIR / "video_speech"

MODALITIES = {"01": "audio-visual", "02": "video-only", "03": "audio-only"}
EMOTIONS = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
            "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}

N_PAIRS_TO_COMPARE = 20  # how many 01/02 video pairs to compare frame by frame
SEED = 0


def parse_name(path):
    """Split a RAVDESS file name into its fields. Returns None if the name is not valid."""
    parts = path.stem.split("-")
    if len(parts) != 7 or not all(len(p) == 2 and p.isdigit() for p in parts):
        return None
    modality, vocal, emotion, intensity, statement, repetition, actor = parts
    valid = (modality in MODALITIES and vocal == "01" and emotion in EMOTIONS
             and intensity in ("01", "02") and statement in ("01", "02")
             and repetition in ("01", "02") and 1 <= int(actor) <= 24)
    if not valid:
        return None
    return {"path": path, "modality": modality, "emotion": emotion, "intensity": intensity,
            "statement": statement, "repetition": repetition, "actor": actor,
            # A "performance" is the same take in all three versions: everything except the modality.
            "performance": "-".join(parts[1:])}


def describe(values, unit=""):
    if not values:
        return "no values"
    return (f"min {min(values):.3f}{unit}, max {max(values):.3f}{unit}, "
            f"mean {statistics.mean(values):.3f}{unit}, median {statistics.median(values):.3f}{unit}")


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def check_file_names():
    section("1. FILE NAMES")
    paths = sorted(AUDIO_DIR.rglob("*.wav")) + sorted(VIDEO_DIR.rglob("*.mp4"))
    print(f"Found {len(paths)} files in total.")

    files, invalid, wrong_folder = [], [], []
    for p in paths:
        info = parse_name(p)
        if info is None:
            invalid.append(p)
            continue
        # Folder name should match the actor number in the file name (e.g. Actor_07 for ...-07).
        if p.parent.name != f"Actor_{info['actor']}":
            wrong_folder.append(p)
        # .wav must be audio-only (03), .mp4 must be 01 or 02.
        if (p.suffix == ".wav") != (info["modality"] == "03"):
            invalid.append(p)
            continue
        files.append(info)

    print(f"Invalid names: {len(invalid)}" + (f"  e.g. {invalid[:3]}" if invalid else ""))
    print(f"Files whose folder does not match the actor: {len(wrong_folder)}"
          + (f"  e.g. {wrong_folder[:3]}" if wrong_folder else ""))

    print("\nFiles per modality:")
    for code, n in sorted(Counter(f["modality"] for f in files).items()):
        print(f"  {code} {MODALITIES[code]:13s}: {n}")

    print("\nFiles per emotion (each modality separately):")
    per_emotion = defaultdict(Counter)
    for f in files:
        per_emotion[f["emotion"]][f["modality"]] += 1
    for code in sorted(per_emotion):
        counts = ", ".join(f"{m}: {per_emotion[code][m]}" for m in sorted(MODALITIES))
        print(f"  {code} {EMOTIONS[code]:10s} -> {counts}")

    print("\nIntensity per emotion (audio-only files):")
    for code in sorted(EMOTIONS):
        c = Counter(f["intensity"] for f in files if f["modality"] == "03" and f["emotion"] == code)
        print(f"  {EMOTIONS[code]:10s}: normal {c['01']}, strong {c['02']}")

    per_actor = Counter(f["actor"] for f in files)
    print(f"\nFiles per actor: min {min(per_actor.values())}, max {max(per_actor.values())} "
          f"(expected 180 = 60 performances x 3 versions)")
    odd = [a for a, n in per_actor.items() if n != 180]
    if odd:
        print(f"  Actors with a different count: {sorted(odd)}")

    by_performance = defaultdict(dict)
    for f in files:
        by_performance[f["performance"]][f["modality"]] = f
    complete = {k: v for k, v in by_performance.items() if len(v) == 3}
    print(f"\nPerformances: {len(by_performance)}, with all three versions: {len(complete)} (expected 1440)")
    incomplete = [k for k in by_performance if k not in complete]
    if incomplete:
        print(f"  Incomplete, e.g.: {incomplete[:5]}")
    return complete


def check_videos(performances):
    section("2. VIDEOS (.mp4)")
    stats = {}
    videos = [p[m] for p in performances.values() for m in ("01", "02")]
    for i, f in enumerate(videos, start=1):
        cap = cv2.VideoCapture(str(f["path"]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        stats[f["path"]] = {"fps": fps, "frames": n_frames, "size": (width, height),
                            "duration": n_frames / fps if fps else 0.0}
        if i % 500 == 0:
            print(f"  read {i}/{len(videos)} videos ...")

    print(f"Resolutions (width x height): {dict(Counter(s['size'] for s in stats.values()))}")
    print(f"Frames per second: {dict(Counter(round(s['fps'], 3) for s in stats.values()))}")
    print(f"Number of frames: {describe([s['frames'] for s in stats.values()])}")
    print(f"Duration: {describe([s['duration'] for s in stats.values()], ' s')}")
    return stats


def check_audio(performances):
    section("3. AUDIO (.wav)")
    stats = {}
    for p in performances.values():
        info = sf.info(str(p["03"]["path"]))
        stats[p["03"]["path"]] = {"rate": info.samplerate, "channels": info.channels,
                                  "duration": info.frames / info.samplerate}
    print(f"Sample rates: {dict(Counter(s['rate'] for s in stats.values()))}")
    print(f"Channels: {dict(Counter(s['channels'] for s in stats.values()))}")
    print(f"Duration: {describe([s['duration'] for s in stats.values()], ' s')}")
    return stats


def compare_durations(performances, video_stats, audio_stats):
    section("4. AUDIO vs. VIDEO DURATION (same performance)")
    diff_av = [audio_stats[p["03"]["path"]]["duration"] - video_stats[p["01"]["path"]]["duration"]
               for p in performances.values()]
    diff_vv = [video_stats[p["01"]["path"]]["frames"] - video_stats[p["02"]["path"]]["frames"]
               for p in performances.values()]
    print(f"wav duration minus 01 video duration: {describe(diff_av, ' s')}")
    print(f"01 frames minus 02 frames: {dict(Counter(diff_vv))}")


def read_all_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def compare_av_and_video_only(performances):
    section(f"5. ARE 01 AND 02 FRAMES IDENTICAL? ({N_PAIRS_TO_COMPARE} random pairs)")
    keys = sorted(performances)
    random.Random(SEED).shuffle(keys)
    results = []
    for key in keys[:N_PAIRS_TO_COMPARE]:
        av = read_all_frames(performances[key]["01"]["path"])
        vo = read_all_frames(performances[key]["02"]["path"])
        n = min(len(av), len(vo))
        diffs = [float(np.abs(av[i].astype(np.int16) - vo[i].astype(np.int16)).mean()) for i in range(n)]
        identical = len(av) == len(vo) and all(d == 0.0 for d in diffs)
        results.append(identical)
        print(f"  {key}: frames 01={len(av)} 02={len(vo)}, "
              f"mean abs pixel diff: max {max(diffs) if diffs else float('nan'):.4f}, "
              f"avg {statistics.mean(diffs) if diffs else float('nan'):.4f}  -> "
              f"{'IDENTICAL' if identical else 'different'}")
    print(f"\nIdentical pairs: {sum(results)}/{len(results)}")
    print("(Pixel values are 0-255. A small non-zero diff can come from separate video compression.)")


def main():
    print(f"Data folder: {RAW_DIR}")
    performances = check_file_names()
    if not performances:
        print("No complete performances found. Stopping.")
        return
    video_stats = check_videos(performances)
    audio_stats = check_audio(performances)
    compare_durations(performances, video_stats, audio_stats)
    compare_av_and_video_only(performances)
    print("\nDone.")


if __name__ == "__main__":
    main()
