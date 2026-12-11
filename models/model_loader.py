"""Shared EfficientNet-B0 model definition and checkpoint loader for DrishtiAI."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

import config


def build_efficientnet_b0(
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build EfficientNet-B0 with a 5-class diabetic retinopathy classifier head."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = int(model.classifier[1].in_features)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_resnet50(
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build ResNet50 with a configurable classifier head."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = int(model.fc.in_features)
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_classifier_model(
    architecture: str = "efficientnet_b0",
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Build a supported transfer-learning architecture by its stable config name."""
    if architecture == "efficientnet_b0":
        return build_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)
    if architecture == "resnet50":
        return build_resnet50(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(
        f"Unsupported model architecture '{architecture}'. "
        "Choose 'efficientnet_b0' or 'resnet50'."
    )


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional block for supported CNN architectures."""
    features = getattr(model, "features", None)
    if features is not None and len(features) > 0:
        return features[-1]
    layer4 = getattr(model, "layer4", None)
    if layer4 is not None and len(layer4) > 0:
        return layer4[-1]
    raise ValueError("The model architecture has no supported Grad-CAM target layer.")


def _checkpoint_version(model_path: Path, architecture: str) -> str:
    digest = hashlib.sha256()
    with model_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{architecture}:{digest.hexdigest()[:12]}"


def save_model_checkpoint(
    output_path: Path,
    model: nn.Module,
    metadata: dict[str, Any],
) -> Path:
    """Persist model weights and inference/calibration metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        **metadata,
    }
    torch.save(payload, output_path)
    return output_path


def load_trained_model(
    model_path: Path = config.MODEL_PATH,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load trained EfficientNet-B0 weights and metadata from disk."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Train a model using `python -m models.train` or copy `best_model.pt` into `saved_models/`."
        )

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    num_classes = int(checkpoint.get("num_classes", config.NUM_CLASSES))
    architecture = str(checkpoint.get("architecture", "efficientnet_b0"))
    model = build_classifier_model(
        architecture=architecture,
        num_classes=num_classes,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    meta = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    meta.setdefault("architecture", architecture)
    meta.setdefault("model_version", _checkpoint_version(model_path, architecture))
    return model, meta
