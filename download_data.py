#!/usr/bin/env python3
"""
download_data.py
Automated downloader for the Paderborn University Bearing Dataset from the Zenodo mirror.

Downloads the 12 required bearing archives:
  - Healthy: K001, K002, K003, K004
  - Inner Race: KI01, KI03, KI05, KI07
  - Outer Race: KA01, KA03, KA05, KA07

Extracts only the specified operating condition (default: N15_M07_F10)
to conserve disk space, and cleans up archives after extraction.
"""

import os
import sys
import argparse
import subprocess
import urllib.request
import shutil
from pathlib import Path

# Zenodo Record 15845309 URL template
ZENODO_URL_TEMPLATE = "https://zenodo.org/records/15845309/files/{bearing}.rar?download=1"

BEARING_TO_SPLIT = {
    "K001": "train", "K002": "train", "KI01": "train", "KI03": "train", "KA01": "train", "KA03": "train",
    "K003": "val", "KI05": "val", "KA05": "val",
    "K004": "test", "KI07": "test", "KA07": "test",
}

DEFAULT_BEARINGS = list(BEARING_TO_SPLIT.keys())

def check_extraction_tool():
    """Check for 7z or unrar."""
    for tool in ["7z", "7za", "unrar"]:
        if shutil.which(tool):
            return tool
    return None

def download_file(url: str, dest_path: Path):
    """Download a file with progress reporting using curl or urllib."""
    print(f"Downloading from {url}...")
    if shutil.which("curl"):
        cmd = ["curl", "-f", "-L", "--progress-bar", "-o", str(dest_path), url]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"curl failed with exit code {res.returncode}")
    else:
        headers = {"User-Agent": "curl/7.88.1"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
    print("  Download complete.")

def extract_condition(rar_path: Path, output_dir: Path, condition: str, extractor: str):
    """Extract only files matching condition pattern."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = f"*{condition}*"
    print(f"  Extracting pattern '{pattern}' into {output_dir} using {extractor}...")

    if "7z" in extractor:
        cmd = [extractor, "e", str(rar_path), f"-o{output_dir}", pattern, "-r", "-y"]
    else:  # unrar
        cmd = [extractor, "e", "-y", str(rar_path), pattern, str(output_dir)]

    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 and "No files to process" not in res.stdout:
        print(f"  Warning during extraction:\n{res.stderr or res.stdout}")

    extracted_files = list(output_dir.glob(f"*{condition}*.mat"))
    print(f"  Extracted {len(extracted_files)} files.")
    return extracted_files

def main():
    parser = argparse.ArgumentParser(description="Download and extract Paderborn Bearing Dataset from Zenodo.")
    parser.add_argument("--dest", type=str, default="data/raw", help="Target directory for extracted files.")
    parser.add_argument("--condition", type=str, default="N15_M07_F10", help="Operating condition filter.")
    parser.add_argument("--bearings", nargs="+", default=DEFAULT_BEARINGS, help="Bearing codes to download.")
    parser.add_argument("--keep-rar", action="store_true", help="Keep downloaded .rar archives.")
    args = parser.parse_args()

    extractor = check_extraction_tool()
    if not extractor:
        print("Error: Neither 7z nor unrar was found on this system. Please install p7zip or unrar.")
        sys.exit(1)

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    rar_temp_dir = dest_dir / "_rar_temp"
    rar_temp_dir.mkdir(parents=True, exist_ok=True)

    print(f"==================================================")
    print(f"Paderborn Bearing Dataset Downloader")
    print(f"Condition: {args.condition}")
    print(f"Target Directory: {dest_dir.resolve()}")
    print(f"Bearings ({len(args.bearings)}): {', '.join(args.bearings)}")
    print(f"Extraction tool: {extractor}")
    print(f"==================================================\n")

    for idx, bearing in enumerate(args.bearings, 1):
        split = BEARING_TO_SPLIT.get(bearing, "")
        bearing_target_dir = dest_dir / split / bearing if split else dest_dir / bearing
        existing = list(bearing_target_dir.glob(f"*{args.condition}*.mat"))
        if len(existing) >= 20:
            print(f"[{idx}/{len(args.bearings)}] Bearing {bearing}: Already has {len(existing)} files. Skipping download.")
            continue

        print(f"[{idx}/{len(args.bearings)}] Processing bearing: {bearing}")
        url = ZENODO_URL_TEMPLATE.format(bearing=bearing)
        rar_file = rar_temp_dir / f"{bearing}.rar"

        try:
            download_file(url, rar_file)
            extract_condition(rar_file, bearing_target_dir, args.condition, extractor)
        except Exception as e:
            print(f"  Error processing {bearing}: {e}")
        finally:
            if not args.keep_rar and rar_file.exists():
                rar_file.unlink()

    if not args.keep_rar and rar_temp_dir.exists():
        shutil.rmtree(rar_temp_dir, ignore_errors=True)

    print("\n==================================================")
    print("Download and extraction summary:")
    total_files = 0
    for bearing in args.bearings:
        split = BEARING_TO_SPLIT.get(bearing, "")
        b_dir = dest_dir / split / bearing if split else dest_dir / bearing
        b_files = list(b_dir.glob(f"*{args.condition}*.mat"))
        total_files += len(b_files)
        print(f"  - {bearing}: {len(b_files)} recordings")
    print(f"Total recordings available: {total_files}")
    print("==================================================")

if __name__ == "__main__":
    main()
