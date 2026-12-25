"""
Dataset Preparation & MediaPipe Landmark Extraction Script.

Features:
  - Scans downloaded RealSign (A-Z static images) and optional Ayesha dataset
  - Scans Mendeley Emergency ISL videos (cropped)
  - Validates file integrity (removes/skips corrupted files)
  - Deduplicates images using MD5 content hashing
  - Extracts 128-dim canonical 2-hand MediaPipe landmarks
  - Preserves authentic reference images in data/library/ for the Gesture Library
  - Splits cleanly into train / validation / test sets (zero leakage)
  - Writes detailed stats to data/processed/dataset_stats.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    HAND_FEATURE_DIM,
    LIBRARY_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEQUENCE_LENGTH,
)
from backend.hand_tracker import HandTracker

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mpg", ".mpeg", ".mkv", ".wmv"}

# Worker-local tracker (initialized once per process)
_WORKER_TRACKER: Optional[HandTracker] = None


def _init_worker() -> None:
    global _WORKER_TRACKER
    _WORKER_TRACKER = HandTracker(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.35,
        model_complexity=1,
    )


def _process_image_batch(items: list[tuple[str, str, str]]) -> dict:
    """Process a batch of (filepath, label, split) tuples in a worker process."""
    global _WORKER_TRACKER
    if _WORKER_TRACKER is None:
        _init_worker()

    feats, labels, splits, hand_counts, paths = [], [], [], [], []
    corrupted = 0
    no_hand = 0

    for fpath, label, split in items:
        try:
            img = cv2.imread(fpath)
            if img is None or img.size == 0:
                corrupted += 1
                continue

            # Resize large images for consistent & fast MediaPipe processing
            h, w = img.shape[:2]
            max_side = max(h, w)
            if max_side > 640:
                scale = 640.0 / max_side
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            vec, _, n_hands = _WORKER_TRACKER.extract(img)
            if vec is None:
                # Retry once on mildly brightened image for dark samples
                bright = cv2.convertScaleAbs(img, alpha=1.25, beta=20)
                vec, _, n_hands = _WORKER_TRACKER.extract(bright)

            if vec is None:
                no_hand += 1
                continue

            feats.append(vec)
            labels.append(label)
            splits.append(split)
            hand_counts.append(n_hands)
            paths.append(fpath)
        except Exception:
            corrupted += 1

    return {
        "feats": feats,
        "labels": labels,
        "splits": splits,
        "hand_counts": hand_counts,
        "paths": paths,
        "corrupted": corrupted,
        "no_hand": no_hand,
    }


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def save_library_image(src: Path, dest: Path, max_size: int = 512) -> bool:
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            im.save(dest, format="JPEG", quality=90)
        return True
    except Exception:
        return False


def discover_realsign_files(
    realsign_dir: Path,
    max_train: int,
    max_val: int,
    max_test: int,
    seed: int = 42,
) -> tuple[list[tuple[str, str, str]], dict[str, Path]]:
    """
    Discover RealSign images across Training/Validation/Testing/Letters folders.
    Handles arbitrary nesting inside realsign_dir.
    """
    rng = random.Random(seed)
    split_map = {
        "training": "train",
        "train": "train",
        "validation": "val",
        "val": "val",
        "testing": "test",
        "test": "test",
    }
    max_map = {"train": max_train, "val": max_val, "test": max_test}

    grouped: dict[tuple[str, str], list[Path]] = defaultdict(list)
    ref_images: dict[str, Path] = {}

    for p in realsign_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        parts_lower = [part.lower() for part in p.parts]

        # Capture official reference Letters/ images for the Gesture Library
        if "letters" in parts_lower:
            stem = p.stem.strip().upper()
            if len(stem) == 1 and "A" <= stem <= "Z":
                ref_images[stem] = p
            elif len(p.parent.name) == 1 and "A" <= p.parent.name.upper() <= "Z":
                ref_images.setdefault(p.parent.name.upper(), p)
            continue

        # Identify split and class label
        detected_split = None
        for idx, part in enumerate(parts_lower):
            if part in split_map:
                detected_split = split_map[part]
                if idx + 1 < len(p.parts):
                    cls = p.parts[idx + 1].strip().upper()
                    if len(cls) == 1 and "A" <= cls <= "Z":
                        grouped[(detected_split, cls)].append(p)
                break

    # Deduplicate and cap per (split, class)
    seen_hashes: set[str] = set()
    duplicates = 0
    selected: list[tuple[str, str, str]] = []

    for (split, cls), file_list in sorted(grouped.items()):
        file_list = sorted(file_list)
        rng.shuffle(file_list)
        cap = max_map[split]
        kept = 0
        for fp in file_list:
            if cap > 0 and kept >= cap:
                break
            try:
                digest = file_md5(fp)
            except Exception:
                continue
            if digest in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(digest)
            selected.append((str(fp), cls, split))
            kept += 1
            if cls not in ref_images:
                ref_images[cls] = fp

    print(f"[REALSIGN] Discovered {len(selected)} unique images across {len(set(x[1] for x in selected))} classes (deduped {duplicates} duplicates).")
    return selected, ref_images


def prepare_static_dataset(args) -> dict:
    stats = {
        "status": "missing",
        "classes": [],
        "total_input_images": 0,
        "total_valid_samples": 0,
        "corrupted_skipped": 0,
        "no_hand_skipped": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "per_class_counts": {},
        "two_hand_ratio": 0.0,
        "library_images_saved": 0,
    }

    realsign_dir = RAW_DIR / "realsign"
    if not realsign_dir.exists():
        print("[WARN] RealSign dataset directory not found. Skipping static dataset prep.")
        return stats

    items, ref_images = discover_realsign_files(
        realsign_dir,
        max_train=args.max_train,
        max_val=args.max_val,
        max_test=args.max_test,
        seed=args.seed,
    )
    if not items:
        print("[WARN] No valid A-Z images found in data/raw/realsign.")
        return stats

    # Populate Gesture Library with verified authentic ISL Alphabet images
    alpha_lib_dir = LIBRARY_DIR / "alphabet"
    alpha_lib_dir.mkdir(parents=True, exist_ok=True)
    saved_lib = 0
    for letter, src_path in sorted(ref_images.items()):
        dest = alpha_lib_dir / f"{letter}.jpg"
        if save_library_image(src_path, dest):
            saved_lib += 1
    stats["library_images_saved"] = saved_lib
    print(f"[LIBRARY] Saved {saved_lib} authentic alphabet reference images -> {alpha_lib_dir}")

    # Extract landmarks in parallel batches
    stats["total_input_images"] = len(items)
    n_workers = max(1, min(args.workers, (os.cpu_count() or 2)))
    batch_size = max(50, len(items) // (n_workers * 4) + 1)
    batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]

    print(f"[STATIC] Extracting 2-hand MediaPipe landmarks from {len(items)} images using {n_workers} worker(s)...")
    all_feats, all_labels, all_splits, all_hc = [], [], [], []
    corrupted, no_hand = 0, 0

    if n_workers == 1:
        _init_worker()
        for b in tqdm(batches, desc="Static landmarks"):
            res = _process_image_batch(b)
            all_feats.extend(res["feats"])
            all_labels.extend(res["labels"])
            all_splits.extend(res["splits"])
            all_hc.extend(res["hand_counts"])
            corrupted += res["corrupted"]
            no_hand += res["no_hand"]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
            futures = [ex.submit(_process_image_batch, b) for b in batches]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Static batches"):
                res = fut.result()
                all_feats.extend(res["feats"])
                all_labels.extend(res["labels"])
                all_splits.extend(res["splits"])
                all_hc.extend(res["hand_counts"])
                corrupted += res["corrupted"]
                no_hand += res["no_hand"]

    if not all_feats:
        print("[ERROR] Zero static landmarks were extracted.")
        return stats

    X = np.asarray(all_feats, dtype=np.float32)
    y_str = np.asarray(all_labels)
    splits = np.asarray(all_splits)
    hc = np.asarray(all_hc, dtype=np.int32)

    classes = sorted(set(all_labels))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.asarray([label_to_idx[c] for c in all_labels], dtype=np.int32)

    # Save processed dataset
    out_npz = PROCESSED_DIR / "static_landmarks.npz"
    np.savez_compressed(
        out_npz,
        X=X,
        y=y,
        splits=splits,
        hand_counts=hc,
        classes=np.asarray(classes),
    )

    split_counts = Counter(all_splits)
    per_cls = dict(sorted(Counter(all_labels).items()))
    stats.update(
        {
            "status": "ready",
            "classes": classes,
            "num_classes": len(classes),
            "total_valid_samples": int(len(X)),
            "corrupted_skipped": int(corrupted),
            "no_hand_skipped": int(no_hand),
            "detection_rate": round(len(X) / max(1, len(items)), 4),
            "splits": {
                "train": int(split_counts.get("train", 0)),
                "val": int(split_counts.get("val", 0)),
                "test": int(split_counts.get("test", 0)),
            },
            "per_class_counts": per_cls,
            "two_hand_ratio": round(float(np.mean(hc == 2)), 4),
            "feature_dim": int(X.shape[1]),
            "file": out_npz.relative_to(PROJECT_ROOT).as_posix(),
        }
    )
    print(
        f"[STATIC OK] Saved {len(X)} valid samples across {len(classes)} classes "
        f"(detection rate {stats['detection_rate']*100:.1f}%, 2-hand {stats['two_hand_ratio']*100:.1f}%)."
    )
    return stats


def _extract_video_sequence(
    video_path: Path,
    tracker: HandTracker,
    seq_len: int = SEQUENCE_LENGTH,
    save_keyframe_to: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """Extract a (seq_len, 128) MediaPipe landmark sequence from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []

    if total_frames > 0 and total_frames >= seq_len:
        indices = np.linspace(0, total_frames - 1, seq_len, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
    else:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    cap.release()

    if len(frames) < 5:
        return None

    # Uniformly resample to seq_len frames
    if len(frames) != seq_len:
        idxs = np.linspace(0, len(frames) - 1, seq_len, dtype=int)
        frames = [frames[i] for i in idxs]

    seq = np.zeros((seq_len, HAND_FEATURE_DIM), dtype=np.float32)
    detected_count = 0
    best_frame_for_lib = None
    best_hands = 0

    for t, frame in enumerate(frames):
        h, w = frame.shape[:2]
        max_side = max(h, w)
        if max_side > 512:
            s = 512.0 / max_side
            frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        vec, _, n_hands = tracker.extract(frame)
        if vec is not None:
            seq[t] = vec
            detected_count += 1
            # Prefer a frame near the middle with max hands for Gesture Library thumbnail
            dist_mid = abs(t - seq_len // 2)
            if n_hands > best_hands or (n_hands == best_hands and dist_mid <= 4 and best_frame_for_lib is None):
                best_hands = n_hands
                best_frame_for_lib = frame.copy()

    # Require at least 35% of frames to have detected hands
    if detected_count < max(5, int(seq_len * 0.35)):
        return None

    # Linearly interpolate short gaps where MediaPipe temporarily missed the hand
    valid_idxs = [i for i in range(seq_len) if seq[i, 126] > 0.5]
    if valid_idxs:
        for i in range(seq_len):
            if seq[i, 126] < 0.5:
                nearest = min(valid_idxs, key=lambda v: abs(v - i))
                seq[i] = seq[nearest]

    if save_keyframe_to is not None and not save_keyframe_to.exists() and best_frame_for_lib is not None:
        save_keyframe_to.parent.mkdir(parents=True, exist_ok=True)
        rgb = cv2.cvtColor(best_frame_for_lib, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
        im.save(save_keyframe_to, format="JPEG", quality=90)

    return seq


def prepare_dynamic_dataset(args) -> dict:
    stats = {
        "status": "missing",
        "classes": [],
        "total_videos_found": 0,
        "total_valid_sequences": 0,
        "skipped_videos": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "per_class_counts": {},
        "sequence_length": SEQUENCE_LENGTH,
        "library_images_saved": 0,
    }

    emerg_dir = RAW_DIR / "mendeley_emergency"
    if not emerg_dir.exists():
        print("[WARN] Mendeley emergency directory not found. Skipping dynamic dataset prep.")
        return stats

    class_dirs = [d for d in sorted(emerg_dir.iterdir()) if d.is_dir()]
    video_items: list[tuple[Path, str]] = []
    for cdir in class_dirs:
        cls = cdir.name.strip().upper()
        for p in sorted(cdir.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                video_items.append((p, cls))

    stats["total_videos_found"] = len(video_items)
    if not video_items:
        print("[WARN] No emergency video files found in data/raw/mendeley_emergency.")
        return stats

    print(f"\n[DYNAMIC] Processing {len(video_items)} emergency ISL videos (seq_len={SEQUENCE_LENGTH})...")
    tracker = HandTracker(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.35,
        min_tracking_confidence=0.35,
        model_complexity=1,
    )

    seqs, labels = [], []
    skipped = 0
    emerg_lib_dir = LIBRARY_DIR / "emergency"
    emerg_lib_dir.mkdir(parents=True, exist_ok=True)
    saved_lib: set[str] = set()

    for vpath, cls in tqdm(video_items, desc="Dynamic videos"):
        keyframe_path = (emerg_lib_dir / f"{cls}.jpg") if cls not in saved_lib else None
        seq = _extract_video_sequence(vpath, tracker, SEQUENCE_LENGTH, save_keyframe_to=keyframe_path)
        if seq is None:
            skipped += 1
            continue
        if keyframe_path is not None and keyframe_path.exists():
            saved_lib.add(cls)
        seqs.append(seq)
        labels.append(cls)

    tracker.close()

    if not seqs:
        print("[WARN] No valid dynamic landmark sequences extracted.")
        stats["skipped_videos"] = skipped
        return stats

    # Only keep classes with sufficient labeled samples (>= 10 videos)
    counts = Counter(labels)
    kept_classes = sorted(c for c, n in counts.items() if n >= args.min_dynamic_samples)
    filtered_seqs = [s for s, l in zip(seqs, labels) if l in kept_classes]
    filtered_labels = [l for l in labels if l in kept_classes]

    if len(kept_classes) < 2:
        print("[WARN] Fewer than 2 dynamic classes met minimum sample requirement.")
        return stats

    X = np.asarray(filtered_seqs, dtype=np.float32)  # (N, T, 128)
    label_to_idx = {c: i for i, c in enumerate(kept_classes)}
    y = np.asarray([label_to_idx[l] for l in filtered_labels], dtype=np.int32)

    # Video-level stratified split: 70% train / 15% val / 15% test
    indices = np.arange(len(X))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.30, stratify=y, random_state=args.seed
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=y_temp, random_state=args.seed
    )

    splits = np.empty(len(X), dtype=object)
    splits[idx_train] = "train"
    splits[idx_val] = "val"
    splits[idx_test] = "test"

    out_npz = PROCESSED_DIR / "dynamic_landmarks.npz"
    np.savez_compressed(
        out_npz,
        X=X,
        y=y,
        splits=np.asarray(splits, dtype=str),
        classes=np.asarray(kept_classes),
    )

    stats.update(
        {
            "status": "ready",
            "classes": kept_classes,
            "num_classes": len(kept_classes),
            "total_valid_sequences": int(len(X)),
            "skipped_videos": int(skipped),
            "splits": {
                "train": int(len(idx_train)),
                "val": int(len(idx_val)),
                "test": int(len(idx_test)),
            },
            "per_class_counts": {c: int(counts[c]) for c in kept_classes},
            "library_images_saved": len(saved_lib),
            "feature_dim": int(X.shape[2]),
            "file": out_npz.relative_to(PROJECT_ROOT).as_posix(),
        }
    )
    print(f"[DYNAMIC OK] Saved {len(X)} sequences across {len(kept_classes)} emergency classes -> {out_npz}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare ISL datasets and extract MediaPipe landmarks.")
    parser.add_argument("--skip-static", action="store_true")
    parser.add_argument("--skip-dynamic", action="store_true")
    parser.add_argument("--max-train", type=int, default=350, help="Max training images per A-Z class (0=all).")
    parser.add_argument("--max-val", type=int, default=100, help="Max validation images per A-Z class (0=all).")
    parser.add_argument("--max-test", type=int, default=120, help="Max test images per A-Z class (0=all).")
    parser.add_argument("--min-dynamic-samples", type=int, default=10, help="Min videos per dynamic class.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes for static extraction.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

    stats_path = PROCESSED_DIR / "dataset_stats.json"
    all_stats = {}
    if stats_path.exists():
        try:
            all_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            all_stats = {}

    if not args.skip_static:
        all_stats["static"] = prepare_static_dataset(args)
    if not args.skip_dynamic:
        all_stats["dynamic"] = prepare_dynamic_dataset(args)

    stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    print(f"\n[OK] Wrote dataset statistics -> {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
