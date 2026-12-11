"""Research-only binary DR inference and Grad-CAM visualization."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import streamlit as st
import torch
from torch import nn

import config
from models.image_quality import assess_image_quality
from models.explainability import generate_gradcam_overlays
from models.model_loader import load_trained_model
from models.predict import compute_uncertainty
from models.preprocessing import preprocess_for_model


@st.cache_resource(max_entries=2)
def get_cached_binary_model(
    model_path_str: str = str(config.BINARY_MODEL_PATH),
) -> tuple[nn.Module, dict[str, Any]]:
    """Load the binary evaluation checkpoint without enabling screening inference."""
    model, metadata = load_trained_model(Path(model_path_str), device="cpu")
    if metadata.get("task") != "binary_dr_vs_no_dr" or int(
        metadata.get("num_classes", 0)
    ) != 2:
        raise ValueError("The selected checkpoint is not a binary DR vs No DR model.")
    return model, metadata


def predict_binary_image(
    image_rgb: np.ndarray,
    model: nn.Module | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a quality-gated, binary research prediction with a Grad-CAM overlay."""
    started = time.perf_counter()
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image with shape (height, width, 3).")

    quality_report = assess_image_quality(image_rgb)
    if not quality_report.passed:
        return {
            "class_name": None,
            "probabilities": None,
            "uncertainty": None,
            "quality_report": quality_report.to_dict(),
            "gradcam_overlay_png": None,
            "inference_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    if model is None and metadata is None:
        model, metadata = get_cached_binary_model()
    elif model is None or metadata is None:
        raise ValueError("Provide both a model and its checkpoint metadata.")

    if metadata.get("task") != "binary_dr_vs_no_dr" or int(
        metadata.get("num_classes", 0)
    ) != 2:
        raise ValueError("Only a binary DR vs No DR checkpoint can be used here.")
    class_names_meta = metadata.get("class_names", {"0": "No DR", "1": "DR"})
    class_names = {
        str(index): str(class_names_meta.get(str(index), f"Class {index}"))
        for index in range(2)
    }
    if set(class_names.values()) != {"No DR", "DR"}:
        raise ValueError("The checkpoint must define the classes as No DR and DR.")

    temperature = float(metadata.get("temperature", 1.0))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("The checkpoint temperature must be a positive finite number.")

    image_size = int(metadata.get("img_size", config.IMG_SIZE))
    model.eval()
    input_tensor = preprocess_for_model(
        image_rgb,
        img_size=image_size,
        crop_borders=bool(metadata.get("crop_borders", True)),
        use_ben_graham=bool(metadata.get("use_ben_graham", True)),
    ).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)
    if logits.ndim != 2 or logits.shape != (1, 2):
        raise ValueError("The selected model must return two class scores.")
    probabilities_tensor = torch.softmax(logits[0] / temperature, dim=0)
    predicted_index = int(torch.argmax(probabilities_tensor).item())

    gradcam_by_index = generate_gradcam_overlays(
        image_rgb,
        model,
        metadata,
        class_indices=[0, 1],
    )

    probabilities = probabilities_tensor.cpu().numpy()
    named_probabilities = {
        class_names[str(index)]: round(float(probabilities[index]), 6)
        for index in range(2)
    }
    gradcam_by_class = {
        class_names[str(index)]: gradcam_by_index[index] for index in range(2)
    }
    return {
        "class_name": class_names[str(predicted_index)],
        "probabilities": named_probabilities,
        "uncertainty": compute_uncertainty(probabilities),
        "quality_report": quality_report.to_dict(),
        "gradcam_overlay_png": gradcam_by_class[class_names[str(predicted_index)]],
        "gradcam_by_class_png": gradcam_by_class,
        "inference_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "temperature": temperature,
        "image_size": image_size,
        "architecture": str(metadata.get("architecture", "efficientnet_b0")),
    }
