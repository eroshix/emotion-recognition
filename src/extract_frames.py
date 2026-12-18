"""Extract 16 frames per video from the RAVDESS video-only (02) files and cache them on disk.

Decisions (agreed 2026-12-11):
  - Frames come ONLY from the 02 (video-only) files. The audio-visual setting uses these frames
    together with the 03 (.wav) audio of the same performance.
  - 16 frames per clip, evenly spaced over the whole clip.
  - Center crop to a square (1280x720 -> middle 720x720), then resize to 224x224. No face cropping yet.
  - Frames are stored as RGB uint8. Smaller sizes (e.g. 112x112) are made at load time.

Output:
  data/processed/frames_full_224/Actor_XX/<performance_id>.npy   array of shape (16, 224, 224, 3), uint8, RGB
  data/processed/index.csv                                       one row per performance (labels + file paths)
  data/processed/samples/                                        a few images per actor, for checking by eye

<performance_id> is the file name without the modality field, e.g. 01-06-01-01-02-17
(vocal channel - emotion - intensity - statement - repetition - actor). It links the 02 video and the 03 audio.

Usage (from the repository root, with .venv active):
    python src/extract_frames.py
Already extracted clips are skipped, so the script can be stopped and started again.
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
VIDEO_DIR = RAW_DIR / "video_speech"
AUDIO_DIR = RAW_DIR / "audio_speech"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FRAMES_DIR = PROCESSED_DIR / "frames_full_224"
SAMPLES_DIR = PROCESSED_DIR / "samples"
INDEX_PATH = PROCESSED_DIR / "index.csv"

N_FRAMES = 16
SIZE = 224

EMOTIONS = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
            "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
INTENSITIES = {"01": "normal", "02": "strong"}


def center_crop_square(frame):
    """Cut the largest centered square out of a frame (1280x720 -> the middle 720x720)."""
    h, w = frame.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return frame[top:top + side, left:left + side]


def read_cropped_frames(video_path):
    """Read every frame of a video, center-crop it and resize it to SIZE x SIZE (still BGR)."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        square = center_crop_square(frame)
        frames.append(cv2.resize(square, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    cap.release()
    return frames


def evenly_spaced_indices(n_available, n_wanted):
    """Indices of n_wanted frames spread evenly from the first to the last frame."""
    return np.linspace(0, n_available - 1, n_wanted).round().astype(int)


def process_video(video_path, out_path):
    """Extract N_FRAMES frames from one video and save them. Returns the number of frames in the video."""
    frames = read_cropped_frames(video_path)
    if len(frames) < N_FRAMES:
        raise RuntimeError(f"{video_path.name} has only {len(frames)} frames")
    chosen = np.stack([frames[i] for i in evenly_spaced_indices(len(frames), N_FRAMES)])
    chosen = chosen[..., ::-1]  # OpenCV gives BGR; PyTorch / torchvision expect RGB
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + ".tmp.npy")
    np.save(tmp_path, np.ascontiguousarray(chosen))
    os.replace(tmp_path, out_path)  # only a complete file gets the final name
    return len(frames)


def build_rows():
    """One row per performance, based on the 02 video files."""
    rows = []
    for video_path in sorted(VIDEO_DIR.rglob("02-*.mp4")):
        fields = video_path.stem.split("-")
        _, vocal, emotion, intensity, statement, repetition, actor = fields
        performance_id = "-".join(fields[1:])
        audio_path = AUDIO_DIR / f"Actor_{actor}" / f"03-{performance_id}.wav"
        frames_path = FRAMES_DIR / f"Actor_{actor}" / f"{performance_id}.npy"
        rows.append({
            "performance_id": performance_id,
            "actor": int(actor),
            "gender": "male" if int(actor) % 2 == 1 else "female",  # RAVDESS: odd = male, even = female
            "emotion_code": int(emotion),
            "emotion": EMOTIONS[emotion],
            "intensity": INTENSITIES[intensity],
            "statement": int(statement),
            "repetition": int(repetition),
            "video_path": video_path.relative_to(REPO_ROOT).as_posix(),
            "audio_path": audio_path.relative_to(REPO_ROOT).as_posix(),
            "frames_path": frames_path.relative_to(REPO_ROOT).as_posix(),
            "audio_exists": audio_path.exists(),
        })
    return rows


def save_samples(rows):
    """Per actor: one full frame with the crop box drawn, and the 16 extracted frames as a 4x4 grid."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    first_per_actor = {}
    for row in rows:
        first_per_actor.setdefault(row["actor"], row)
    for actor, row in sorted(first_per_actor.items()):
        cap = cv2.VideoCapture(str(REPO_ROOT / row["video_path"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, frame = cap.read()
        cap.release()
        if ok:
            h, w = frame.shape[:2]
            side = min(h, w)
            top, left = (h - side) // 2, (w - side) // 2
            cv2.rectangle(frame, (left, top), (left + side - 1, top + side - 1), (0, 0, 255), 4)
            small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(SAMPLES_DIR / f"Actor_{actor:02d}_crop_box.jpg"), small)

        clip = np.load(REPO_ROOT / row["frames_path"])[..., ::-1]  # back to BGR for saving with OpenCV
        grid = np.vstack([np.hstack(list(clip[r * 4:(r + 1) * 4])) for r in range(4)])
        cv2.imwrite(str(SAMPLES_DIR / f"Actor_{actor:02d}_frames.jpg"), grid)


def main():
    parser = argparse.ArgumentParser(description="Extract and cache RAVDESS video frames.")
    parser.add_argument("--workers", type=int, default=4,
                        help="number of videos processed in parallel (default 4)")
    args = parser.parse_args()

    rows = build_rows()
    print(f"Found {len(rows)} video-only (02) files (expected 1440).")
    missing_audio = [r["performance_id"] for r in rows if not r["audio_exists"]]
    if missing_audio:
        print(f"WARNING: no matching .wav for {len(missing_audio)} performances, e.g. {missing_audio[:3]}")

    todo = [r for r in rows if not (REPO_ROOT / r["frames_path"]).exists()]
    print(f"{len(rows) - len(todo)} already extracted, {len(todo)} to go. Using {args.workers} workers.")

    n_frames = {}
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_video, REPO_ROOT / r["video_path"], REPO_ROOT / r["frames_path"]):
                   r["performance_id"] for r in todo}
        for i, future in enumerate(as_completed(futures), start=1):
            pid = futures[future]
            try:
                n_frames[pid] = future.result()
            except Exception as error:
                failed.append(pid)
                print(f"  FAILED {pid}: {error}")
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} videos done")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    columns = [c for c in rows[0] if c != "audio_exists"]
    with open(INDEX_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nIndex written: {INDEX_PATH.relative_to(REPO_ROOT)} ({len(rows)} rows)")

    done = [r for r in rows if (REPO_ROOT / r["frames_path"]).exists()]
    shapes = {np.load(REPO_ROOT / r["frames_path"], mmap_mode="r").shape for r in done[:: max(1, len(done) // 50)]}
    print(f"Frame files: {len(done)}/{len(rows)}, checked shapes: {shapes} (expected {{({N_FRAMES}, {SIZE}, {SIZE}, 3)}})")
    if failed:
        print(f"FAILED videos: {len(failed)} -> run the script again; if they fail again, send me the output.")
        return

    save_samples(rows)
    print(f"Sample images saved in {SAMPLES_DIR.relative_to(REPO_ROOT)} (2 per actor).")
    print("Done.")


if __name__ == "__main__":
    main()
