"""
TomatoCare AI — Dataset Preparation & Splitting
===============================================
1. Inspects all class folders in data/raw/
2. Detects and skips corrupted/unreadable images
3. Removes exact duplicate images (via MD5 hash) to prevent data leakage
4. Splits images into 70% train, 15% val, 15% test in data/processed/
5. Saves a summary report to data/processed/dataset_summary.json
"""

import hashlib
import json
import random
import shutil
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def prepare_dataset(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> dict:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    class_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {raw_dir}")

    # Clean existing processed directory if present
    for split in ("train", "val", "test"):
        split_dir = processed_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    corrupted_count = 0
    duplicate_count = 0
    total_valid = 0
    summary_classes = {}

    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )

        valid_files = []
        for f in files:
            if not is_valid_image(f):
                corrupted_count += 1
                continue
            file_hash = md5_file(f)
            if file_hash in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(file_hash)
            valid_files.append(f)

        rng.shuffle(valid_files)
        n = len(valid_files)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits = {
            "train": valid_files[:n_train],
            "val": valid_files[n_train : n_train + n_val],
            "test": valid_files[n_train + n_val :],
        }

        for split_name, split_files in splits.items():
            target_dir = processed_dir / split_name / cls_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                shutil.copy2(src, target_dir / src.name)

        total_valid += n
        summary_classes[cls_name] = {
            "raw_count": len(files),
            "valid_unique": n,
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        }
        print(
            f"  {cls_name}: raw={len(files)}, unique_valid={n} "
            f"(train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})"
        )

    summary = {
        "total_valid_unique": total_valid,
        "corrupted_removed": corrupted_count,
        "duplicates_removed": duplicate_count,
        "num_classes": len(summary_classes),
        "classes": summary_classes,
    }
    summary_path = processed_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nDone! Total unique valid: {total_valid}, "
        f"corrupted removed: {corrupted_count}, duplicates removed: {duplicate_count}"
    )
    return summary


if __name__ == "__main__":
    prepare_dataset()
