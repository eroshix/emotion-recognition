"""Download the RAVDESS speech files from Zenodo into data/raw/.

What it downloads (speech part only, no song files):
  - Audio_Speech_Actors_01-24.zip        -> data/raw/audio_speech/  (audio-only .wav, modality 03)
  - Video_Speech_Actor_01..24.zip        -> data/raw/video_speech/  (.mp4, modality 01 = audio-visual, 02 = video-only)

How it works:
  - Gets the file list and MD5 checksums from the Zenodo API.
  - Handles one zip at a time: download -> verify MD5 -> extract -> delete the zip.
    So at most one zip is on disk at any moment (saves disk space).
  - Remembers finished zips (data/raw/.done/). If the script stops, run it again and it
    continues with the zips that are not finished yet.

Usage (from the repository root):
    python src/download_ravdess.py

Dataset: Livingstone & Russo (2018), https://zenodo.org/records/1188976 (CC BY-NC-SA 4.0).
Only the Python standard library is used.
"""

import hashlib
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RECORD_ID = "1188976"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
DONE_DIR = RAW_DIR / ".done"
TMP_DIR = RAW_DIR / "_tmp"

CHUNK_SIZE = 1024 * 1024  # 1 MB
MAX_TRIES = 3


def target_dir_for(name):
    """Return the folder a zip is extracted into, or None if we do not need this file."""
    if name == "Audio_Speech_Actors_01-24.zip":
        return RAW_DIR / "audio_speech"
    if name.startswith("Video_Speech_Actor_") and name.endswith(".zip"):
        return RAW_DIR / "video_speech"
    return None  # song files and anything else are skipped


def get_file_list():
    """Ask the Zenodo API for the files of the record: name, size, md5, download link."""
    with urllib.request.urlopen(API_URL, timeout=60) as response:
        record = json.load(response)

    files = []
    for f in record["files"]:
        name = f.get("key") or f.get("filename")
        if target_dir_for(name) is None:
            continue
        md5 = f["checksum"].split(":", 1)[-1]
        links = f.get("links", {})
        url = links.get("self") or links.get("download") or links.get("content")
        files.append({"name": name, "size": int(f["size"]), "md5": md5, "url": url})

    files.sort(key=lambda f: f["name"])
    return files


def format_gb(n_bytes):
    return f"{n_bytes / 1024**3:.2f} GB"


def download(url, dest, expected_size):
    """Download url to dest, printing progress. Returns the MD5 of the downloaded file."""
    md5 = hashlib.md5()
    done = 0
    start = time.time()
    with urllib.request.urlopen(url, timeout=60) as response, open(dest, "wb") as out:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)
            md5.update(chunk)
            done += len(chunk)
            speed = done / max(time.time() - start, 1e-6) / 1024**2
            percent = 100 * done / expected_size if expected_size else 0
            print(f"\r    {percent:5.1f}%  ({done / 1024**2:.0f} MB, {speed:.1f} MB/s)", end="", flush=True)
    print()
    return md5.hexdigest()


def main():
    print(f"Data folder: {RAW_DIR}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DONE_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print("Getting the file list from Zenodo ...")
    files = get_file_list()
    if len(files) != 25:
        print(f"WARNING: expected 25 speech zips, Zenodo listed {len(files)}. Stopping, please check.")
        sys.exit(1)

    todo = [f for f in files if not (DONE_DIR / f["name"]).exists()]
    print(f"{len(files) - len(todo)} of {len(files)} zips already done, {len(todo)} to go "
          f"({format_gb(sum(f['size'] for f in todo))} to download).")

    for i, f in enumerate(todo, start=1):
        name, size = f["name"], f["size"]
        print(f"\n[{i}/{len(todo)}] {name} ({format_gb(size)})")

        # Need room for the zip itself plus its extracted content (about the same size again).
        free = shutil.disk_usage(RAW_DIR).free
        if free < 2.2 * size:
            print(f"STOP: only {format_gb(free)} free on the disk, need about {format_gb(2.2 * size)}.")
            sys.exit(1)

        zip_path = TMP_DIR / name
        for attempt in range(1, MAX_TRIES + 1):
            try:
                md5 = download(f["url"], zip_path, size)
            except Exception as error:  # network problems
                print(f"    Download failed (try {attempt}/{MAX_TRIES}): {error}")
                time.sleep(5)
                continue
            if md5 == f["md5"]:
                print("    MD5 checksum OK")
                break
            print(f"    MD5 mismatch (try {attempt}/{MAX_TRIES})")
        else:
            zip_path.unlink(missing_ok=True)
            print(f"STOP: could not download {name} correctly. Run the script again later.")
            sys.exit(1)

        target = target_dir_for(name)
        target.mkdir(parents=True, exist_ok=True)
        print(f"    Extracting to {target.relative_to(REPO_ROOT)} ...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(target)
        zip_path.unlink()
        (DONE_DIR / name).touch()

    if TMP_DIR.exists() and not any(TMP_DIR.iterdir()):
        TMP_DIR.rmdir()

    n_wav = len(list((RAW_DIR / "audio_speech").rglob("*.wav")))
    n_mp4 = len(list((RAW_DIR / "video_speech").rglob("*.mp4")))
    print(f"\nFinished. Found {n_wav} .wav files (expected 1440) and {n_mp4} .mp4 files (expected 2880).")


if __name__ == "__main__":
    main()
