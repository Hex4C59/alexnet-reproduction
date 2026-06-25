#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import os
from io import BytesIO
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


IMAGE_SUFFIXES = {".JPEG", ".JPG", ".PNG", ".jpeg", ".jpg", ".png"}
GZIP_MAGIC = b"\x1f\x8b"
BACKUP_SUFFIX = ".bak-gzipwrapped"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Find image files whose names look like images but whose bytes are "
            "gzip-compressed, then optionally replace them with decompressed images."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/alexnet_imagenet.yaml",
        help="YAML config containing data.train_dir, data.val_dir, and data.test_dir.",
    )
    parser.add_argument(
        "--root",
        action="append",
        type=Path,
        help="Directory to scan. Can be repeated. Overrides --config data dirs.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Replace candidate files. Without this flag, only report candidates.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help=f"Do not keep backup files with suffix {BACKUP_SUFFIX}.",
    )
    parser.add_argument(
        "--overwrite-backup",
        action="store_true",
        help="Overwrite existing backup files if they already exist.",
    )
    return parser.parse_args()


def load_roots(args):
    if args.root:
        return [path.expanduser().resolve() for path in args.root]

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data_config = config["data"]
    return [
        Path(data_config["train_dir"]).expanduser().resolve(),
        Path(data_config["val_dir"]).expanduser().resolve(),
        Path(data_config["test_dir"]).expanduser().resolve(),
    ]


def iter_image_paths(root):
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in IMAGE_SUFFIXES:
            yield path


def print_progress(message):
    tqdm.write(message)


def is_gzip_wrapped(path):
    try:
        with path.open("rb") as f:
            return f.read(2) == GZIP_MAGIC
    except OSError:
        return False


def validate_image_bytes(data):
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            return image.format, image.size, image.mode
    except (OSError, UnidentifiedImageError):
        return None


def fix_one(path, apply_changes, keep_backup, overwrite_backup):
    compressed = path.read_bytes()
    try:
        decompressed = gzip.decompress(compressed)
    except OSError as exc:
        return "bad_gzip", f"{type(exc).__name__}: {exc}"

    image_info = validate_image_bytes(decompressed)
    if image_info is None:
        return "not_image_after_gzip", "decompressed bytes are not a valid PIL image"

    image_format, image_size, image_mode = image_info
    detail = (
        f"{path} | {len(compressed)} bytes gzip -> {len(decompressed)} bytes "
        f"{image_format} {image_size} {image_mode}"
    )

    if not apply_changes:
        return "candidate", detail

    backup_path = path.with_name(path.name + BACKUP_SUFFIX)
    if keep_backup:
        if backup_path.exists() and not overwrite_backup:
            return "skipped_backup_exists", f"{backup_path} already exists"
        backup_path.write_bytes(compressed)

    tmp_path = path.with_name(path.name + ".tmp-fix-gzipwrapped")
    tmp_path.write_bytes(decompressed)
    os.replace(tmp_path, path)
    return "fixed", detail


def main():
    args = parse_args()
    roots = load_roots(args)
    keep_backup = not args.no_backup
    totals = {
        "scanned": 0,
        "candidate": 0,
        "fixed": 0,
        "bad_gzip": 0,
        "not_image_after_gzip": 0,
        "skipped_backup_exists": 0,
    }

    for root in roots:
        if not root.exists():
            print(f"missing root: {root}")
            continue

        image_paths = list(iter_image_paths(root))
        print(f"scanning: {root} ({len(image_paths)} image files)")
        progress = tqdm(image_paths, desc=root.name, unit="file")
        for path in progress:
            totals["scanned"] += 1
            if not is_gzip_wrapped(path):
                continue

            status, detail = fix_one(
                path=path,
                apply_changes=args.apply,
                keep_backup=keep_backup,
                overwrite_backup=args.overwrite_backup,
            )
            totals[status] = totals.get(status, 0) + 1
            print_progress(f"{status}: {detail}")

    print("summary:")
    for key, value in totals.items():
        print(f"  {key}: {value}")

    if not args.apply and totals["candidate"]:
        print("dry run only; re-run with --apply to replace candidate files.")


if __name__ == "__main__":
    main()
