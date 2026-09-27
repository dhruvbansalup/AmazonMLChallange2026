#!/usr/bin/env python3
"""
ML Challenge 2026 — Dataset Downloader & Extractor

Automatically downloads and extracts the competition dataset zip directly
from the CDN into the required `dataset/` directory structure.
Eliminates the need to manually download and upload GBs of data to Google Drive.

Usage:
    python utils/download_dataset.py
    python utils/download_dataset.py --data-dir dataset --keep-zip
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from typing import List, Optional

DEFAULT_DATASET_URL = "https://cdn.unstop.com/files/6ab10eb3b23ba_student_resource.zip"

EXPECTED_FILES = [
    os.path.join("train", "train_source1.tsv"),
    os.path.join("train", "train_source2.tsv"),
    os.path.join("train", "train_source3.tsv"),
    os.path.join("train", "train_ground_truth.tsv"),
    os.path.join("test", "test_source1.tsv"),
    os.path.join("test", "test_source2.tsv"),
    os.path.join("test", "test_source3.tsv"),
]


def log(msg: str) -> None:
    """Print message with immediate flush."""
    print(msg, flush=True)


def verify_dataset(data_dir: str = "dataset") -> bool:
    """Verify that all required train and test dataset files exist and are non-empty.

    Args:
        data_dir: Root directory of dataset.

    Returns:
        True if all files exist and have non-zero size, False otherwise.
    """
    if not os.path.isdir(data_dir):
        return False

    for rel_path in EXPECTED_FILES:
        full_path = os.path.join(data_dir, rel_path)
        if not os.path.exists(full_path) or os.path.getsize(full_path) == 0:
            return False

    return True


def display_dataset_summary(data_dir: str = "dataset") -> None:
    """Print file sizes of all verified dataset files."""
    log("\n=======================================================")
    log(f" Dataset Files Verified in '{data_dir}':")
    log("=======================================================")
    total_size_bytes = 0
    for rel_path in EXPECTED_FILES:
        full_path = os.path.join(data_dir, rel_path)
        if os.path.exists(full_path):
            size_bytes = os.path.getsize(full_path)
            total_size_bytes += size_bytes
            size_mb = size_bytes / (1024 * 1024)
            log(f"  - {rel_path:<36} : {size_mb:>8.1f} MB")
        else:
            log(f"  - {rel_path:<36} : MISSING")
    log(f"Total Dataset Size: {total_size_bytes / (1024 * 1024):.1f} MB")
    log("=======================================================\n")


def find_existing_local_zip(data_dir: str) -> Optional[str]:
    """Check common local paths for an already downloaded zip file."""
    search_paths = [
        "6ab10eb3b23ba_student_resource.zip",
        "student_resource.zip",
        os.path.join(data_dir, "student_resource.zip"),
        os.path.join("..", "6ab10eb3b23ba_student_resource.zip"),
        os.path.join("..", "student_resource.zip"),
    ]
    for p in search_paths:
        if os.path.isfile(p) and os.path.getsize(p) > 100_000_000:
            return os.path.abspath(p)
    return None


def download_file(url: str, dest_path: str) -> None:
    """Download file from url to dest_path with progress display.

    Uses tqdm if available, otherwise prints progress percentage at intervals.
    """
    log(f"Connecting to {url}...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    req = urllib.request.Request(url, headers=headers)

    tmp_path = dest_path + ".tmp"
    start_time = time.time()

    with urllib.request.urlopen(req) as response:
        total_size = int(response.headers.get("Content-Length", 0))
        chunk_size = 4 * 1024 * 1024  # 4 MB chunks
        downloaded = 0

        # Try using tqdm if installed
        try:
            from tqdm import tqdm
            pbar = tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="Downloading dataset",
            )
        except ImportError:
            pbar = None

        with open(tmp_path, "wb") as f:
            last_reported_pct = -1
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)

                if pbar is not None:
                    pbar.update(len(chunk))
                else:
                    if total_size > 0:
                        pct = int((downloaded / total_size) * 100)
                        if pct % 10 == 0 and pct != last_reported_pct:
                            last_reported_pct = pct
                            mb_down = downloaded / (1024 * 1024)
                            mb_total = total_size / (1024 * 1024)
                            log(f"Downloaded {mb_down:.1f} MB / {mb_total:.1f} MB ({pct}%)...")

            if pbar is not None:
                pbar.close()

    elapsed = time.time() - start_time
    mb_total = downloaded / (1024 * 1024)
    speed_mb_s = mb_total / max(elapsed, 0.01)
    log(f"Download completed in {elapsed:.1f}s ({speed_mb_s:.1f} MB/s).")

    if os.path.exists(dest_path):
        os.remove(dest_path)
    os.rename(tmp_path, dest_path)


def extract_dataset_zip(zip_path: str, data_dir: str = "dataset") -> None:
    """Extract dataset files from zip directly into data_dir.

    Extracts members matching 'student_resource/dataset/' directly to data_dir/
    stripping unwanted parent directories and ignoring macOS metadata.
    """
    log(f"Extracting dataset files from '{zip_path}' to '{data_dir}'...")
    os.makedirs(data_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        prefix = "student_resource/dataset/"

        dataset_members = [
            m for m in members
            if m.filename.startswith(prefix)
            and not m.filename.endswith("/")
            and "__MACOSX" not in m.filename
            and ".DS_Store" not in m.filename
        ]

        if not dataset_members:
            # Fallback if structure differs
            dataset_members = [
                m for m in members
                if not m.filename.endswith("/")
                and "__MACOSX" not in m.filename
                and ".DS_Store" not in m.filename
                and any(target in m.filename for target in ["train_", "test_"])
            ]
            prefix = ""

        try:
            from tqdm import tqdm
            pbar = tqdm(total=len(dataset_members), desc="Extracting files")
        except ImportError:
            pbar = None

        for member in dataset_members:
            if prefix and member.filename.startswith(prefix):
                rel_path = member.filename[len(prefix):]
            else:
                # Find relative subpath under test/ or train/
                if "test/" in member.filename:
                    rel_path = os.path.join("test", os.path.basename(member.filename))
                elif "train/" in member.filename:
                    rel_path = os.path.join("train", os.path.basename(member.filename))
                else:
                    rel_path = os.path.basename(member.filename)

            dest_file = os.path.join(data_dir, rel_path)
            os.makedirs(os.path.dirname(dest_file), exist_ok=True)

            with zf.open(member) as source_file, open(dest_file, "wb") as target_file:
                shutil.copyfileobj(source_file, target_file)

            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()

    log("Extraction complete.")


def ensure_dataset(
    url: str = DEFAULT_DATASET_URL,
    data_dir: str = "dataset",
    keep_zip: bool = False,
    force: bool = False,
) -> bool:
    """Ensure dataset is present and verified. Downloads and extracts if needed.

    Args:
        url: Direct download URL for the competition dataset zip.
        data_dir: Destination folder for the dataset (default: 'dataset').
        keep_zip: If False, deletes the temporary zip file after extraction.
        force: If True, re-downloads and re-extracts even if files exist.

    Returns:
        True if dataset is ready, False on error.
    """
    if not force and verify_dataset(data_dir):
        log(f"All required dataset files already exist in '{data_dir}'.")
        display_dataset_summary(data_dir)
        return True

    log(f"Dataset files missing or incomplete in '{data_dir}'. Preparing download...")

    # Check if a zip already exists locally
    local_zip = find_existing_local_zip(data_dir)
    downloaded_here = False

    if local_zip:
        log(f"Found existing local dataset archive at: {local_zip}")
        zip_path = local_zip
    else:
        zip_path = os.path.join(data_dir if os.path.isdir(data_dir) else ".", "student_resource.zip")
        download_file(url, zip_path)
        downloaded_here = True

    # Extract
    extract_dataset_zip(zip_path, data_dir)

    # Clean up downloaded zip if requested
    if downloaded_here and not keep_zip:
        try:
            log(f"Removing temporary archive '{zip_path}' to reclaim disk space...")
            os.remove(zip_path)
        except OSError:
            pass

    # Verify final extraction
    if verify_dataset(data_dir):
        display_dataset_summary(data_dir)
        return True
    else:
        log("ERROR: Dataset verification failed after extraction. Check zip archive contents.")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ML Challenge 2026 — Automatic Dataset Downloader & Extractor"
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_DATASET_URL,
        help=f"Dataset download URL (default: {DEFAULT_DATASET_URL})",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="dataset",
        help="Target directory for dataset files (default: dataset)",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded zip archive after extraction instead of deleting it.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-extraction even if files already exist.",
    )

    args = parser.parse_args()

    success = ensure_dataset(
        url=args.url,
        data_dir=args.data_dir,
        keep_zip=args.keep_zip,
        force=args.force,
    )
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
