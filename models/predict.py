"""CPU inference, uncertainty estimation, and referral decision logic for DrishtiAI."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import streamlit as st
import torch

import config
from models.image_quality import QualityReport, assess_image_quality
from models.model_loader import load_trained_model
from models.preprocessing import load_rgb_image, preprocess_for_model


@st.cache_resource(max_entries=2)
def get_cached_model(model_path_str: str = str(config.MODEL_PATH)) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load and cache the trained PyTorch model once across Streamlit reruns."""
    return load_trained_model(Path(model_path_str), device="cpu")


def compute_uncertainty(probs: np.ndarray) -> dict[str, float]:
    """Compute normalized Shannon entropy and top-2 probability margin."""
    clipped = np.clip(probs.astype(np.float64), 1e-8, 1.0)
    clipped = clipped / clipped.sum()
    entropy = float(-np.sum(clipped * np.log(clipped)) / math.log(len(clipped)))
    sorted_p = np.sort(clipped)
    top2_margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) >= 2 else 1.0
    return {
        "normalized_entropy": round(entropy, 4),
        "top2_margin": round(top2_margin, 4),
        "max_confidence": round(float(sorted_p[-1]), 4),
    }


def decide_referral(
    probs: np.ndarray,
    referable_threshold: float = config.DEFAULT_REFERABLE_THRESHOLD,
    max_entropy: float = 0.82,
    min_confidence: float = 0.45,
    min_margin: float = 0.10,
) -> dict[str, Any]:
    """Derive referral-first clinical decision from calibrated 5-class probabilities."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    probs_arr = probs_arr / max(float(probs_arr.sum()), 1e-8)

    grade = int(np.argmax(probs_arr))
    referable_prob = float(probs_arr[config.REFERABLE_MIN_GRADE :].sum())
    uncertainty = compute_uncertainty(probs_arr)

    high_uncertainty = (
        uncertainty["normalized_entropy"] > max_entropy
        or uncertainty["max_confidence"] < min_confidence
        or uncertainty["top2_margin"] < min_margin
    )

    if referable_prob >= max(referable_threshold + 0.20, 0.55):
        decision = "Refer"
        reason = (
            f"Suspected referable DR ({config.DR_CLASSES[grade]}, referable probability {referable_prob:.0%})."
        )
    elif referable_prob >= referable_threshold:
        if high_uncertainty:
            decision = "Unsure: refer"
            reason = (
                f"Referable DR probability ({referable_prob:.0%}) is near threshold with high model "
                "uncertainty; refer to an ophthalmologist to avoid missing disease."
            )
        else:
            decision = "Refer"
            reason = (
                f"Suspected referable DR ({config.DR_CLASSES[grade]}, referable probability {referable_prob:.0%})."
            )
    else:
        if high_uncertainty:
            decision = "Unsure: refer"
            reason = (
                "Model confidence is low or ambiguous across grades; "
                "refer to an ophthalmologist for safe verification."
            )
        else:
            decision = "Do not refer"
            reason = (
                f"No referable DR detected ({config.DR_CLASSES[grade]}, referable probability {referable_prob:.0%}). "
                "Continue routine annual eye screening."
            )

    return {
        "decision": decision,
        "grade": grade,
        "grade_name": config.DR_CLASSES[grade],
        "referable_prob": round(referable_prob, 4),
        "referable_threshold": round(float(referable_threshold), 4),
        "uncertainty": uncertainty,
        "reason": reason,
    }


def predict_image(
    source: Path | str | Image.Image | np.ndarray,
    model: torch.nn.Module | None = None,
    meta: dict[str, Any] | None = None,
    model_path: Path = config.MODEL_PATH,
    run_quality_gate: bool = True,
) -> dict[str, Any]:
    """Run quality gating, deterministic preprocessing, CPU inference, and referral decision."""
    t0 = time.perf_counter()
    image_rgb = source if isinstance(source, np.ndarray) else load_rgb_image(source)

    quality_report: QualityReport | None = None
    if run_quality_gate:
        quality_report = assess_image_quality(image_rgb)
        if not quality_report.passed:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "decision": "Retake image",
                "grade": None,
                "grade_name": None,
                "probabilities": None,
                "referable_prob": None,
                "uncertainty": None,
                "reason": quality_report.summary,
                "retake_reasons": quality_report.retake_reasons,
                "quality_report": quality_report.to_dict(),
                "inference_ms": round(elapsed_ms, 2),
            }

    if model is None or meta is None:
        model, meta = get_cached_model(str(model_path))

    img_size = int(meta.get("img_size", config.IMG_SIZE))
    use_ben_graham = bool(meta.get("use_ben_graham", True))
    crop_borders = bool(meta.get("crop_borders", True))
    temperature = float(meta.get("temperature", 1.0))
    threshold = float(meta.get("referable_threshold", config.DEFAULT_REFERABLE_THRESHOLD))

    tensor = preprocess_for_model(
        image_rgb,
        img_size=img_size,
        crop_borders=crop_borders,
        use_ben_graham=use_ben_graham,
    ).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        logits = model(tensor).squeeze(0)
        scaled_logits = logits / max(temperature, 1e-4)
        probs = torch.softmax(scaled_logits, dim=0).cpu().numpy()

    decision_info = decide_referral(probs, referable_threshold=threshold)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        **decision_info,
        "probabilities": {
            config.DR_CLASSES[i]: round(float(probs[i]), 4) for i in range(config.NUM_CLASSES)
        },
        "retake_reasons": [],
        "quality_report": quality_report.to_dict() if quality_report else None,
        "inference_ms": round(elapsed_ms, 2),
        "temperature": temperature,
    }
