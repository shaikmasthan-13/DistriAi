"""Validation and indexing for the binary APTOS DR / No DR folder dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from models.dataset import SUPPORTED_EXTENSIONS, create_stratified_splits
from models.image_quality import assess_image_quality
from models.preprocessing import load_rgb_image
from utils.image_quality import MAX_EYE_IMAGE_UPLOAD_BYTES

BINARY_CLASS_NAMES = {0: "No DR", 1: "DR"}
_FOLDER_LABELS = {"no dr": 0, "dr": 1}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_and_index_binary(
    data_dir: Path,
    check_decode: bool = True,
    subset: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate class-folder images and return rows compatible with APTOSDataset."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Binary dataset folder not found: '{data_dir}'.")

    folders = {
        child.name.casefold(): child
        for child in data_dir.iterdir()
        if child.is_dir()
    }
    missing = [name for name in _FOLDER_LABELS if name not in folders]
    if missing:
        raise FileNotFoundError(
            "Binary dataset must contain class folders named 'DR' and 'No DR'; "
            f"missing: {', '.join(missing)}."
        )

    rows: list[dict[str, Any]] = []
    corrupt_images = 0
    unsupported_files = 0
    candidate_images = 0

    for folder_name, label in _FOLDER_LABELS.items():
        folder = folders[folder_name]
        for image_path in sorted(folder.iterdir()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                unsupported_files += 1
                continue
            candidate_images += 1

            if check_decode:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except (OSError, ValueError):
                    corrupt_images += 1
                    continue

            rows.append(
                {
                    "id_code": f"{folder.name}/{image_path.name}",
                    "diagnosis": label,
                    "image_path": str(image_path),
                    "image_hash": _sha256(image_path),
                }
            )

    if not rows:
        raise ValueError(f"No valid image files found in '{data_dir}'.")

    df = pd.DataFrame(rows)
    labels_per_hash = df.groupby("image_hash")["diagnosis"].nunique()
    conflicting_hashes = set(labels_per_hash[labels_per_hash > 1].index)
    conflicting_images = int(df["image_hash"].isin(conflicting_hashes).sum())
    df = df.loc[~df["image_hash"].isin(conflicting_hashes)].reset_index(drop=True)
    if df.empty:
        raise ValueError("No images remain after excluding images with conflicting folder labels.")

    class_counts = df["diagnosis"].value_counts().to_dict()
    if set(class_counts) != set(BINARY_CLASS_NAMES):
        raise ValueError("Both DR and No DR folders must contain at least one valid image.")

    if subset is not None and subset > 0 and len(df) > subset:
        if subset < 4:
            raise ValueError("A binary subset must contain at least 4 images.")
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=subset, random_state=42)
        selected_indices, _ = next(splitter.split(df, df["diagnosis"]))
        df = df.iloc[selected_indices].reset_index(drop=True)

    hash_counts = df["image_hash"].value_counts()
    duplicate_groups = int((hash_counts > 1).sum())
    duplicate_images = int(hash_counts[hash_counts > 1].sum() - duplicate_groups)
    selected_counts = {
        BINARY_CLASS_NAMES[int(label)]: int(count)
        for label, count in df["diagnosis"].value_counts().sort_index().items()
    }
    report = {
        "total_candidate_images": candidate_images,
        "valid_images": int(len(df)),
        "corrupt_images": corrupt_images,
        "unsupported_files": unsupported_files,
        "conflicting_label_duplicate_groups": len(conflicting_hashes),
        "excluded_conflicting_label_images": conflicting_images,
        "duplicate_hash_groups": duplicate_groups,
        "duplicate_extra_copies": duplicate_images,
        "class_counts": selected_counts,
        "label_mapping": {"0": "No DR", "1": "DR"},
        "subset": subset,
        "limitation": (
            "Labels are binary folder labels (DR vs No DR), not the original five APTOS grades. "
            "No patient IDs are provided, so splitting is image-level; exact duplicate images "
            "are kept in the same split. Images with exact duplicate content under conflicting "
            "labels are excluded."
        ),
    }
    return df, report


def load_heldout_binary_demo_image(
    data_dir: Path,
    seed: int = 42,
) -> tuple[bytes, str]:
    """Return one technical-quality-passing image from the reproducible test split."""
    indexed_df, _ = validate_and_index_binary(data_dir, check_decode=True)
    split_df = create_stratified_splits(indexed_df, seed=seed)
    test_rows = split_df.loc[split_df["split"] == "test"].sort_values("id_code")

    for row in test_rows.itertuples(index=False):
        image_path = Path(row.image_path)
        image_bytes = image_path.read_bytes()
        if len(image_bytes) > MAX_EYE_IMAGE_UPLOAD_BYTES:
            continue
        image_rgb = load_rgb_image(image_path)
        if assess_image_quality(image_rgb).passed:
            label = BINARY_CLASS_NAMES[int(row.diagnosis)]
            return image_bytes, label

    raise ValueError(
        "No readable, quality-passing image was found in the local held-out test split."
    )
