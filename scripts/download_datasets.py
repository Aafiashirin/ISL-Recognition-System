"""
Automated Dataset Acquisition Script for Indian Sign Language (ISL) Recognition.

Downloads publicly accessible ISL datasets without requiring manual credentials:
  1. RealSign ISL Alphabet Dataset (GitHub LFS, CC0-1.0)
     - 26 classes (A-Z), 4 diverse signers, real RGB photos + reference Letters/ folder
     - https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset
  2. Mendeley Emergency ISL Gesture Videos (Cropped zips, CC BY 4.0)
     - 8 emergency communication gestures: accident, call, doctor, help, hot, lose, pain, thief
     - 26 signers x 2 videos each (~52 videos per class)
     - https://data.mendeley.com/datasets/2vfdm42337/1
  3. (Optional) Ayesha Hannure ISL Alphabet Dataset (GitHub LFS, Apache-2.0)
     - Excluded by default if RealSign succeeds, can be enabled with --include-ayesha
     - https://github.com/ayesha-hannure/Indian-Sign-Language-dataset
  4. HuggingFace suneetpaul/sign-dictionary-isl-words-video (CC BY-SA 4.0)
     - 7.1 GB across 7 webdataset shards, only 1 video per gloss (3,077 glosses).
     - Skipped by default to avoid downloading enormous single-sample dictionary shards.

Preserves original attribution and license information in data/ATTRIBUTIONS.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR = PROJECT_ROOT / "data"
ATTRIBUTIONS_FILE = DATA_DIR / "ATTRIBUTIONS.md"
MANIFEST_FILE = DATA_DIR / "dataset_manifest.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ISL-Recognition-Academic-Project/1.0)"}

REALSIGN_LFS_URL = (
    "https://media.githubusercontent.com/media/RealSign62/"
    "RealSign-Indian-Sign-Language-Dataset/main/Dataset.zip"
)
AYESHA_LFS_URL = (
    "https://media.githubusercontent.com/media/ayesha-hannure/"
    "Indian-Sign-Language-dataset/main/dataset_ISL.zip"
)
MENDELEY_API_URL = "https://data.mendeley.com/public-api/datasets/2vfdm42337"

DEFAULT_EMERGENCY_CLASSES = [
    "accident",
    "call",
    "doctor",
    "help",
    "hot",
    "lose",
    "pain",
    "thief",
]


def download_file(url: str, dest: Path, expected_size: Optional[int] = None) -> bool:
    """Download a file with resume support and progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        print(f"[SKIP] {dest.name} already downloaded ({expected_size / 1e6:.1f} MB).")
        return True

    temp_dest = dest.with_suffix(dest.suffix + ".part")
    resume_pos = temp_dest.stat().st_size if temp_dest.exists() else 0
    headers = dict(HEADERS)
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    try:
        with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
            if r.status_code == 416:  # Already complete
                if temp_dest.exists():
                    temp_dest.replace(dest)
                return True
            r.raise_for_status()

            mode = "ab" if (resume_pos > 0 and r.status_code == 206) else "wb"
            if mode == "wb":
                resume_pos = 0

            total_header = r.headers.get("Content-Length")
            total = (int(total_header) + resume_pos) if total_header else expected_size

            with open(temp_dest, mode) as f, tqdm(
                total=total,
                initial=resume_pos,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
                ncols=90,
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        temp_dest.replace(dest)
        size_mb = dest.stat().st_size / 1e6
        if size_mb < 0.01:
            print(f"[WARN] Downloaded file {dest.name} is suspiciously small ({dest.stat().st_size} bytes).")
            return False
        print(f"[OK] Downloaded {dest.name} ({size_mb:.1f} MB)")
        return True
    except Exception as exc:
        print(f"[ERROR] Failed downloading {url}: {exc}")
        return False


def extract_zip(zip_path: Path, extract_to: Path, marker_name: str = ".extracted") -> bool:
    """Safely extract a zip archive once."""
    marker = extract_to / marker_name
    if marker.exists():
        print(f"[SKIP] {zip_path.name} already extracted to {extract_to}")
        return True

    extract_to.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] Extracting {zip_path.name} -> {extract_to} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_file = zf.testzip()
            if bad_file is not None:
                print(f"[WARN] Zip CRC check flagged entry: {bad_file}")
            zf.extractall(extract_to)
        marker.write_text(f"Extracted from {zip_path.name}\n", encoding="utf-8")
        print(f"[OK] Extracted {zip_path.name}")
        return True
    except Exception as exc:
        print(f"[ERROR] Failed extracting {zip_path.name}: {exc}")
        return False


def download_realsign(remove_zip: bool = False) -> dict:
    info = {
        "name": "RealSign ISL Alphabet Dataset",
        "source": "https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset",
        "license": "CC0-1.0 (Public Domain)",
        "type": "static_images",
        "classes": "A-Z (26 classes)",
        "status": "skipped",
        "path": "data/raw/realsign",
    }
    zip_path = RAW_DIR / "realsign_Dataset.zip"
    extract_dir = RAW_DIR / "realsign"

    if (extract_dir / ".extracted").exists():
        print("[SKIP] RealSign dataset already extracted.")
        info["status"] = "available"
        return info

    print("\n=== 1. Downloading RealSign ISL Alphabet Dataset (656.7 MB, CC0-1.0) ===")
    if download_file(REALSIGN_LFS_URL, zip_path, expected_size=656689688):
        if extract_zip(zip_path, extract_dir):
            info["status"] = "available"
            # Preserve license & README alongside raw data
            for extra in ("LICENSE", "CITATION.cff", "README.md"):
                try:
                    r = requests.get(
                        f"https://raw.githubusercontent.com/RealSign62/RealSign-Indian-Sign-Language-Dataset/main/{extra}",
                        headers=HEADERS,
                        timeout=20,
                    )
                    if r.status_code == 200:
                        (extract_dir / extra).write_text(r.text, encoding="utf-8")
                except Exception:
                    pass
            if remove_zip and zip_path.exists():
                zip_path.unlink()
                print(f"[CLEAN] Removed archive {zip_path.name} to save disk space.")
    return info


def download_ayesha(remove_zip: bool = False) -> dict:
    info = {
        "name": "Ayesha Hannure ISL Alphabet Dataset",
        "source": "https://github.com/ayesha-hannure/Indian-Sign-Language-dataset",
        "license": "Apache-2.0",
        "type": "static_images",
        "classes": "A-Z (26 classes)",
        "status": "skipped",
        "path": "data/raw/ayesha",
    }
    zip_path = RAW_DIR / "ayesha_dataset_ISL.zip"
    extract_dir = RAW_DIR / "ayesha"

    if (extract_dir / ".extracted").exists():
        print("[SKIP] Ayesha dataset already extracted.")
        info["status"] = "available"
        return info

    print("\n=== 2. Downloading Ayesha Hannure ISL Dataset (120.7 MB, Apache-2.0) ===")
    if download_file(AYESHA_LFS_URL, zip_path, expected_size=120701659):
        if extract_zip(zip_path, extract_dir):
            info["status"] = "available"
            for extra in ("LICENSE", "README.md"):
                try:
                    r = requests.get(
                        f"https://raw.githubusercontent.com/ayesha-hannure/Indian-Sign-Language-dataset/main/{extra}",
                        headers=HEADERS,
                        timeout=20,
                    )
                    if r.status_code == 200:
                        (extract_dir / extra).write_text(r.text, encoding="utf-8")
                except Exception:
                    pass
            if remove_zip and zip_path.exists():
                zip_path.unlink()
    return info


def download_mendeley_emergency(classes: list[str], remove_zip: bool = False) -> dict:
    info = {
        "name": "Emergency ISL Hand Gesture Video Dataset (Adithya V. & Rajesh R.)",
        "source": "https://data.mendeley.com/datasets/2vfdm42337/1",
        "doi": "10.17632/2vfdm42337.1",
        "license": "CC BY 4.0",
        "type": "dynamic_videos",
        "classes": classes,
        "downloaded_classes": [],
        "status": "skipped",
        "path": "data/raw/mendeley_emergency",
    }

    print(f"\n=== 3. Downloading Mendeley Emergency ISL Videos (Cropped, classes={classes}) ===")
    try:
        r = requests.get(MENDELEY_API_URL, headers=HEADERS, timeout=30)
        r.raise_for_status()
        meta = r.json()
    except Exception as exc:
        print(f"[ERROR] Could not query Mendeley public API: {exc}")
        info["status"] = "failed"
        return info

    files = meta.get("files", [])
    base_dir = RAW_DIR / "mendeley_emergency"
    base_dir.mkdir(parents=True, exist_ok=True)
    # Save original metadata for attribution
    (base_dir / "mendeley_metadata.json").write_text(
        json.dumps(
            {
                "name": meta.get("name"),
                "doi": meta.get("doi"),
                "contributors": meta.get("contributors"),
                "data_licence": meta.get("data_licence"),
                "publish_date": meta.get("publish_date"),
                "description": meta.get("description"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for cls in classes:
        target_name = f"{cls.lower()}_Cropped.zip"
        entry = next((f for f in files if f.get("filename", "").lower() == target_name.lower()), None)
        if not entry:
            print(f"[WARN] File {target_name} not found in Mendeley metadata.")
            continue

        extract_dir = base_dir / cls.lower()
        if (extract_dir / ".extracted").exists():
            print(f"[SKIP] Emergency class '{cls}' already extracted.")
            info["downloaded_classes"].append(cls.lower())
            continue

        dl_url = entry["content_details"]["download_url"]
        expected_size = entry.get("size")
        zip_path = base_dir / target_name
        if download_file(dl_url, zip_path, expected_size=expected_size):
            if extract_zip(zip_path, extract_dir):
                info["downloaded_classes"].append(cls.lower())
                if remove_zip and zip_path.exists():
                    zip_path.unlink()
                    print(f"[CLEAN] Removed {zip_path.name} to save disk space.")

    if info["downloaded_classes"]:
        info["status"] = "available"
    else:
        info["status"] = "failed"
    return info


def write_attributions(manifest: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ISL Dataset Attributions & Licenses",
        "",
        "This project uses publicly available Indian Sign Language datasets.",
        "All original attribution, DOI, and license terms are preserved below.",
        "",
        "## 1. RealSign ISL Alphabet Dataset",
        "- **Source:** https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset",
        "- **License:** CC0-1.0 (Public Domain)",
        "- **Contents:** 26 ISL alphabet classes (A-Z) contributed by 4 signers across varied lighting, backgrounds, and skin tones, plus reference `Letters/` images.",
        f"- **Status:** {manifest['datasets']['realsign']['status']}",
        "",
        "## 2. Emergency ISL Hand Gesture Video Dataset",
        "- **Authors:** Adithya V. and Rajesh R.",
        "- **Source:** https://data.mendeley.com/datasets/2vfdm42337/1",
        "- **DOI:** `10.17632/2vfdm42337.1`",
        "- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "- **Contents:** Cropped video sequences of emergency ISL words (`accident`, `call`, `doctor`, `help`, `hot`, `lose`, `pain`, `thief`) recorded from 26 individuals (2 samples each).",
        f"- **Status:** {manifest['datasets']['mendeley_emergency']['status']} (downloaded: {', '.join(manifest['datasets']['mendeley_emergency'].get('downloaded_classes', [])) or 'none'})",
        "",
        "## 3. Ayesha Hannure ISL Alphabet Dataset (Optional Supplement)",
        "- **Source:** https://github.com/ayesha-hannure/Indian-Sign-Language-dataset",
        "- **License:** Apache-2.0",
        "- **Contents:** ~12,700 images covering 26 ISL alphabets (A-Z).",
        f"- **Status:** {manifest['datasets']['ayesha']['status']}",
        "",
        "## 4. Sign Dictionary ISL Words Video (HuggingFace) — Intentionally Skipped",
        "- **Source:** https://huggingface.co/datasets/suneetpaul/sign-dictionary-isl-words-video (origin: `bridgeconn/sign-dictionary-isl`)",
        "- **License:** CC BY-SA 4.0",
        "- **Reason skipped:** Total download size is ~7.1 GB across 7 WebDataset shards (`shard_00001..00007-train.tar`) with only ~1 video per gloss (3,077 glosses), which is insufficient samples per class for training a supervised classifier.",
        "",
    ]
    ATTRIBUTIONS_FILE.write_text("\n".join(lines), encoding="utf-8")
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[OK] Wrote {ATTRIBUTIONS_FILE} and {MANIFEST_FILE}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and extract ISL datasets.")
    parser.add_argument("--skip-realsign", action="store_true", help="Skip RealSign alphabet dataset.")
    parser.add_argument("--include-ayesha", action="store_true", help="Also download Ayesha Hannure dataset.")
    parser.add_argument("--skip-emergency", action="store_true", help="Skip Mendeley emergency videos.")
    parser.add_argument(
        "--emergency-classes",
        nargs="+",
        default=DEFAULT_EMERGENCY_CLASSES,
        help="Emergency word classes to download (default: all 8 cropped zips).",
    )
    parser.add_argument(
        "--remove-zips",
        action="store_true",
        help="Delete downloaded zip archives after successful extraction to save disk space.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1e9
    print(f"Free disk space: {free_gb:.1f} GB")

    manifest = {
        "datasets": {
            "realsign": {"status": "skipped"},
            "ayesha": {"status": "skipped"},
            "mendeley_emergency": {"status": "skipped", "downloaded_classes": []},
            "hf_sign_dictionary": {
                "name": "Sign Dictionary ISL Words Video",
                "source": "https://huggingface.co/datasets/suneetpaul/sign-dictionary-isl-words-video",
                "license": "CC BY-SA 4.0",
                "status": "skipped_large_single_sample",
                "reason": "7.1 GB shards with ~1 video per gloss; not suitable for multi-sample supervised training.",
            },
        }
    }

    if not args.skip_realsign:
        manifest["datasets"]["realsign"] = download_realsign(remove_zip=args.remove_zips)

    if args.include_ayesha:
        manifest["datasets"]["ayesha"] = download_ayesha(remove_zip=args.remove_zips)

    if not args.skip_emergency:
        valid_classes = [c.lower() for c in args.emergency_classes if c.lower() in DEFAULT_EMERGENCY_CLASSES]
        manifest["datasets"]["mendeley_emergency"] = download_mendeley_emergency(
            valid_classes, remove_zip=args.remove_zips
        )

    write_attributions(manifest)

    realsign_ok = manifest["datasets"]["realsign"]["status"] == "available"
    emerg_ok = manifest["datasets"]["mendeley_emergency"]["status"] == "available"
    if not realsign_ok and not emerg_ok:
        print("[ERROR] No primary datasets were downloaded successfully.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
