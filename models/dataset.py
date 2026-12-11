"""APTOS 2019 dataset indexing, validation, hash-leakage checks, splitting, and PyTorch Dataset."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import Dataset

import config
from models.preprocessing import (
    apply_train_augmentation_uint8,
    build_train_augmentation,
    load_rgb_image,
    preprocess_image_array,
    to_model_tensor,
)

APTOS_LIMITATION_NOTE = (
    "APTOS 2019 does not include patient IDs. Splits are stratified at the image level, "
    "with exact duplicate images (by SHA-256 hash) grouped into the same split to reduce leakage; "
    "however, left/right eye pairs from the same patient cannot be identified."
)

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_image_path(images_dir: Path, id_code: str) -> Path | None:
    direct = images_dir / id_code
    if direct.is_file():
        return direct
    for ext in SUPPORTED_EXTENSIONS:
        candidate = images_dir / f"{id_code}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _locate_aptos_files(data_dir: Path) -> tuple[Path, Path]:
    csv_path = data_dir / "train.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"APTOS train.csv not found at '{csv_path}'. "
            "Download APTOS 2019 Blindness Detection from Kaggle (after accepting terms) "
            f"and place train.csv and train_images/ inside '{data_dir}'."
        )

    for candidate in (data_dir / "train_images", data_dir / "images", data_dir):
        if candidate.is_dir() and any(
            p.suffix.lower() in SUPPORTED_EXTENSIONS for p in candidate.iterdir() if p.is_file()
        ):
            return csv_path, candidate

    raise FileNotFoundError(
        f"No training images found under '{data_dir / 'train_images'}' or '{data_dir}'."
    )


def validate_and_index_aptos(
    data_dir: Path = config.APTOS_DIR,
    check_decode: bool = True,
    subset: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load APTOS train.csv, verify labels/files/corruptions, and detect hash duplicates."""
    csv_path, images_dir = _locate_aptos_files(data_dir)
    raw_df = pd.read_csv(csv_path)

    required_cols = {"id_code", "diagnosis"}
    if not required_cols.issubset(raw_df.columns):
        raise ValueError(f"train.csv must contain columns {sorted(required_cols)}.")

    if subset is not None and subset > 0 and len(raw_df) > subset:
        # Stratified subsample so smoke runs keep all available classes represented
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=subset, random_state=42)
        idx, _ = next(splitter.split(raw_df, raw_df["diagnosis"]))
        raw_df = raw_df.iloc[idx].reset_index(drop=True)

    valid_rows: list[dict[str, Any]] = []
    invalid_labels = 0
    missing_files = 0
    corrupt_files = 0

    for row in raw_df.itertuples(index=False):
        id_code = str(row.id_code).strip()
        try:
            label = int(row.diagnosis)
        except (TypeError, ValueError):
            invalid_labels += 1
            continue

        if label < 0 or label >= config.NUM_CLASSES:
            invalid_labels += 1
            continue

        img_path = _resolve_image_path(images_dir, id_code)
        if img_path is None:
            missing_files += 1
            continue

        if check_decode:
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except Exception:
                corrupt_files += 1
                continue

        file_hash = _compute_file_sha256(img_path)
        valid_rows.append(
            {
                "id_code": id_code,
                "diagnosis": label,
                "image_path": str(img_path),
                "image_hash": file_hash,
            }
        )

    df = pd.DataFrame(valid_rows)
    if df.empty:
        raise ValueError("No valid APTOS images remained after validation.")

    hash_counts = df["image_hash"].value_counts()
    duplicate_groups = int((hash_counts > 1).sum())
    duplicate_images = int(hash_counts[hash_counts > 1].sum() - duplicate_groups)

    class_counts = {
        int(k): int(v) for k, v in df["diagnosis"].value_counts().sort_index().items()
    }
    report = {
        "total_csv_rows": int(len(raw_df)),
        "valid_images": int(len(df)),
        "invalid_labels": invalid_labels,
        "missing_files": missing_files,
        "corrupt_files": corrupt_files,
        "duplicate_hash_groups": duplicate_groups,
        "duplicate_extra_copies": duplicate_images,
        "class_counts": class_counts,
        "limitation": APTOS_LIMITATION_NOTE,
    }
    return df, report


def create_stratified_splits(
    df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> pd.DataFrame:
    """Create a 70/15/15 stratified split grouped by SHA-256 hash to prevent duplicate leakage."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-4):
        raise ValueError("Split ratios must sum to 1.0.")

    # Group by image_hash so identical images never appear in two different splits.
    grouped = (
        df.groupby("image_hash", as_index=False)
        .agg({"diagnosis": "first", "id_code": "count"})
        .rename(columns={"id_code": "group_size"})
    )

    if len(grouped) < 10 or grouped["diagnosis"].value_counts().min() < 3:
        # Fallback for tiny unit-test datasets while staying deterministic
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(grouped))
        n_train = max(1, int(round(len(grouped) * train_ratio)))
        n_val = max(1, int(round(len(grouped) * val_ratio)))
        split_map: dict[str, str] = {}
        for pos, idx in enumerate(perm):
            h = grouped.iloc[idx]["image_hash"]
            if pos < n_train:
                split_map[h] = "train"
            elif pos < n_train + n_val:
                split_map[h] = "val"
            else:
                split_map[h] = "test"
    else:
        splitter1 = StratifiedShuffleSplit(
            n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
        )
        train_idx, temp_idx = next(splitter1.split(grouped, grouped["diagnosis"]))
        temp_df = grouped.iloc[temp_idx].reset_index(drop=True)

        val_share_of_temp = val_ratio / (val_ratio + test_ratio)
        if temp_df["diagnosis"].value_counts().min() >= 2 and len(temp_df) >= 4:
            splitter2 = StratifiedShuffleSplit(
                n_splits=1, train_size=val_share_of_temp, random_state=seed
            )
            val_rel_idx, test_rel_idx = next(splitter2.split(temp_df, temp_df["diagnosis"]))
        else:
            # Stratified per-class fallback when a rare class has 1 item in temp_df
            rng = np.random.default_rng(seed)
            val_list: list[int] = []
            test_list: list[int] = []
            for _, cls_group in temp_df.groupby("diagnosis", sort=True):
                cls_indices = rng.permutation(cls_group.index.to_numpy())
                split_pt = int(round(len(cls_indices) * val_share_of_temp))
                if len(cls_indices) == 1:
                    split_pt = 1 if len(val_list) <= len(test_list) else 0
                val_list.extend(cls_indices[:split_pt].tolist())
                test_list.extend(cls_indices[split_pt:].tolist())
            val_rel_idx = np.array(val_list, dtype=int)
            test_rel_idx = np.array(test_list, dtype=int)

        split_map = {}
        for idx in train_idx:
            split_map[grouped.iloc[idx]["image_hash"]] = "train"
        for idx in val_rel_idx:
            split_map[temp_df.iloc[idx]["image_hash"]] = "val"
        for idx in test_rel_idx:
            split_map[temp_df.iloc[idx]["image_hash"]] = "test"

    out = df.copy()
    out["split"] = out["image_hash"].map(split_map)
    return out


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int = config.NUM_CLASSES,
) -> torch.Tensor:
    """Compute smoothed inverse-frequency class weights for imbalanced DR classes."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(
        np.float64
    )
    total = float(counts.sum())
    weights = np.ones(num_classes, dtype=np.float32)
    nonzero = counts > 0
    if np.any(nonzero):
        raw = total / (num_classes * np.maximum(counts, 1.0))
        # Mild square-root damping prevents extreme gradient spikes on rare grades (3 & 4)
        damped = np.sqrt(raw)
        damped[~nonzero] = 1.0
        weights = (damped / damped[nonzero].mean()).astype(np.float32)
    return torch.tensor(weights, dtype=torch.float32)


def get_split_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return a pivot table of sample counts per split and DR grade."""
    table = pd.crosstab(df["split"], df["diagnosis"]).reindex(
        index=["train", "val", "test"],
        columns=list(range(config.NUM_CLASSES)),
        fill_value=0,
    )
    table["total"] = table.sum(axis=1)
    return table


class APTOSDataset(Dataset):
    """PyTorch Dataset using identical base preprocessing for train/val/test."""

    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = config.IMG_SIZE,
        use_ben_graham: bool = True,
        crop_borders: bool = True,
        augment: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.use_ben_graham = use_ben_graham
        self.crop_borders = crop_borders
        self.augment = augment
        self.augmenter = build_train_augmentation(img_size) if augment else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        raw_rgb = load_rgb_image(row["image_path"])
        preprocessed = preprocess_image_array(
            raw_rgb,
            img_size=self.img_size,
            crop_borders=self.crop_borders,
            use_ben_graham=self.use_ben_graham,
        )
        if self.augment and self.augmenter is not None:
            preprocessed = apply_train_augmentation_uint8(preprocessed, self.augmenter)

        tensor = to_model_tensor(preprocessed)
        label = int(row["diagnosis"])
        return tensor, label


def save_augmentation_grid(
    df: pd.DataFrame,
    output_path: Path,
    img_size: int = config.IMG_SIZE,
    use_ben_graham: bool = True,
    n_samples: int = 4,
    n_augs: int = 3,
) -> Path:
    """Save a visual grid showing deterministic preprocessing vs. training augmentations."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df = df.head(min(n_samples, len(df)))
    augmenter = build_train_augmentation(img_size)

    rows = len(sample_df)
    cols = 1 + n_augs
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, row in enumerate(sample_df.itertuples(index=False)):
        raw_rgb = load_rgb_image(row.image_path)
        base = preprocess_image_array(
            raw_rgb, img_size=img_size, crop_borders=True, use_ben_graham=use_ben_graham
        )
        axes[r, 0].imshow(base)
        axes[r, 0].set_title(f"Preprocessed\nGrade {row.diagnosis}")
        axes[r, 0].axis("off")

        for c in range(1, cols):
            aug = apply_train_augmentation_uint8(base, augmenter)
            axes[r, c].imshow(aug)
            axes[r, c].set_title(f"Train Aug {c}")
            axes[r, c].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate APTOS dataset and inspect splits.")
    parser.add_argument("--data-dir", type=Path, default=config.APTOS_DIR)
    parser.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    parser.add_argument(
        "--grid-out",
        type=Path,
        default=config.DOCS_DIR / "sample_augmentation_grid.png",
    )
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--no-ben-graham", action="store_true")
    args = parser.parse_args()

    df, report = validate_and_index_aptos(args.data_dir, check_decode=True, subset=args.subset)
    split_df = create_stratified_splits(df, seed=42)
    dist = get_split_distribution(split_df)

    print("APTOS Validation Summary:")
    for key, value in report.items():
        print(f"  {key}: {value}")
    print("\nClass Distribution per Split (0=No DR .. 4=Proliferative):")
    print(dist.to_string())

    train_df = split_df[split_df["split"] == "train"]
    grid_path = save_augmentation_grid(
        train_df,
        output_path=args.grid_out,
        img_size=args.img_size,
        use_ben_graham=not args.no_ben_graham,
    )
    print(f"\nSaved sample augmentation grid to: {grid_path}")


if __name__ == "__main__":
    main()
