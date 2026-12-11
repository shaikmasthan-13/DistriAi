"""Shared image preprocessing and training augmentations for DrishtiAI.

Both training and inference MUST call the same preprocessing pipeline
(`preprocess_image_array` -> `to_model_tensor`) so there is zero
train/inference preprocessing skew.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.transforms import v2 as T

import config

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def load_rgb_image(source: Path | str | Image.Image) -> np.ndarray:
    """Load an image path or PIL Image safely as an EXIF-corrected uint8 RGB array."""
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source).convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as pil_img:
        pil_img.load()
        rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def crop_black_borders(image_rgb: np.ndarray, tol: int = 7) -> np.ndarray:
    """Trim uninformative dark borders around the retinal fundus circle."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not np.any(mask):
        return image_rgb

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Avoid degenerate micro-crops if only a few noisy pixels exceed tolerance.
    h, w = gray.shape
    if (rmax - rmin + 1) < max(16, int(0.15 * h)) or (cmax - cmin + 1) < max(16, int(0.15 * w)):
        return image_rgb

    return image_rgb[rmin : rmax + 1, cmin : cmax + 1]


def apply_ben_graham(
    image_rgb: np.ndarray,
    sigma_ratio: float = 0.045,
    mask_outer_circle: bool = True,
) -> np.ndarray:
    """Apply Ben Graham-style local contrast normalization to highlight retinal lesions."""
    h, w = image_rgb.shape[:2]
    sigma_x = max(1.0, float(min(h, w)) * sigma_ratio)
    blurred = cv2.GaussianBlur(image_rgb, (0, 0), sigmaX=sigma_x)
    enhanced = cv2.addWeighted(image_rgb, 4.0, blurred, -4.0, 128.0)
    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

    if mask_outer_circle:
        cy, cx = h // 2, w // 2
        radius = int(0.48 * min(h, w))
        circle_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(circle_mask, (cx, cy), radius, 1, thickness=-1)
        enhanced = enhanced * circle_mask[:, :, None]

    return enhanced


def preprocess_image_array(
    image_rgb: np.ndarray,
    img_size: int = config.IMG_SIZE,
    crop_borders: bool = True,
    use_ben_graham: bool = True,
) -> np.ndarray:
    """Run deterministic preprocessing returning a uint8 RGB image of size (img_size, img_size, 3)."""
    processed = image_rgb
    if crop_borders:
        processed = crop_black_borders(processed)

    interpolation = (
        cv2.INTER_AREA
        if (processed.shape[0] > img_size or processed.shape[1] > img_size)
        else cv2.INTER_CUBIC
    )
    processed = cv2.resize(processed, (img_size, img_size), interpolation=interpolation)

    if use_ben_graham:
        processed = apply_ben_graham(processed, mask_outer_circle=True)

    return np.ascontiguousarray(processed, dtype=np.uint8)


def to_model_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    """Convert a preprocessed uint8 RGB image (H, W, 3) into a normalized (3, H, W) tensor."""
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def preprocess_for_model(
    source: Path | str | Image.Image | np.ndarray,
    img_size: int = config.IMG_SIZE,
    crop_borders: bool = True,
    use_ben_graham: bool = True,
) -> torch.Tensor:
    """Shared deterministic entrypoint used identically for validation, testing, and inference."""
    image_rgb = source if isinstance(source, np.ndarray) else load_rgb_image(source)
    processed = preprocess_image_array(
        image_rgb,
        img_size=img_size,
        crop_borders=crop_borders,
        use_ben_graham=use_ben_graham,
    )
    return to_model_tensor(processed)


def build_train_augmentation(img_size: int = config.IMG_SIZE) -> T.Compose:
    """Build training-only data augmentations operating on preprocessed PIL/uint8 images."""
    return T.Compose(
        [
            T.ToImage(),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=20),
            T.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.9, 1.0),
                ratio=(0.95, 1.05),
                antialias=True,
            ),
            T.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    )


def apply_train_augmentation_uint8(
    preprocessed_rgb: np.ndarray,
    augmenter: T.Compose,
) -> np.ndarray:
    """Apply training augmentation to a uint8 RGB array and return uint8 (H, W, 3)."""
    aug_tensor = augmenter(Image.fromarray(preprocessed_rgb))
    return aug_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
