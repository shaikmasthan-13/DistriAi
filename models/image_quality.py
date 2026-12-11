"""Explainable pre-inference image quality gate for retinal fundus photos."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from models.preprocessing import load_rgb_image


@dataclass
class QualityCheckResult:
    name: str
    passed: bool
    value: float | str
    threshold: str
    fix_message: str


@dataclass
class QualityReport:
    passed: bool
    checks: list[QualityCheckResult]
    retake_reasons: list[str]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
            "retake_reasons": list(self.retake_reasons),
            "summary": self.summary,
        }


def _extract_corner_and_center_masks(
    h: int, w: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build boolean masks for the central retinal disk and outer 4 corners."""
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    r_center = 0.32 * min(h, w)
    center_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r_center**2

    patch_h = max(4, int(0.12 * h))
    patch_w = max(4, int(0.12 * w))
    corner_mask = np.zeros((h, w), dtype=bool)
    corner_mask[:patch_h, :patch_w] = True
    corner_mask[:patch_h, -patch_w:] = True
    corner_mask[-patch_h:, :patch_w] = True
    corner_mask[-patch_h:, -patch_w:] = True
    return center_mask, corner_mask


def assess_image_quality(
    image_rgb: np.ndarray,
    min_resolution: int = 224,
    min_laplacian_var: float = 40.0,
    min_brightness: float = 40.0,
    max_brightness: float = 225.0,
    max_overexposed_ratio: float = 0.35,
) -> QualityReport:
    """Run deterministic, explainable quality and fundus-sanity checks before DR inference."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 image with shape (H, W, 3).")

    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    center_mask, corner_mask = _extract_corner_and_center_masks(h, w)

    checks: list[QualityCheckResult] = []

    # 1. Resolution check
    min_dim = min(h, w)
    res_ok = min_dim >= min_resolution
    checks.append(
        QualityCheckResult(
            name="resolution",
            passed=res_ok,
            value=f"{w}x{h}",
            threshold=f">={min_resolution}x{min_resolution}",
            fix_message=(
                "OK"
                if res_ok
                else f"Image resolution is too low ({w}x{h}). Capture at least {min_resolution}x{min_resolution} px and retake."
            ),
        )
    )

    # Active ROI mask: pixels brighter than black vignette border, falling back to center disk
    roi_mask = gray > 15
    if int(roi_mask.sum()) < int(0.10 * h * w):
        roi_mask = center_mask

    # 2. Brightness & exposure check inside retinal ROI
    roi_gray = gray[roi_mask]
    mean_luma = float(roi_gray.mean()) if roi_gray.size > 0 else 0.0
    overexposed_ratio = float((roi_gray >= 245).mean()) if roi_gray.size > 0 else 0.0

    if mean_luma < min_brightness:
        bright_ok = False
        bright_msg = (
            f"Image is too dark (brightness {mean_luma:.0f}/255): "
            "increase illumination or camera flash and retake."
        )
    elif mean_luma > max_brightness or overexposed_ratio > max_overexposed_ratio:
        bright_ok = False
        bright_msg = (
            f"Image is overexposed/washed out (brightness {mean_luma:.0f}/255): "
            "reduce flash glare or align away from bright reflection and retake."
        )
    else:
        bright_ok = True
        bright_msg = "OK"

    checks.append(
        QualityCheckResult(
            name="brightness",
            passed=bright_ok,
            value=round(mean_luma, 1),
            threshold=f"{min_brightness:.0f}-{max_brightness:.0f}",
            fix_message=bright_msg,
        )
    )

    # 3. Blur check (variance of Laplacian within central/active retinal ROI)
    # Resize to standard 224x224 for scale-consistent Laplacian variance across camera resolutions
    roi_eval_img = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    eval_center, _ = _extract_corner_and_center_masks(224, 224)
    lap = cv2.Laplacian(roi_eval_img, cv2.CV_64F)
    blur_var = float(lap[eval_center].var())
    blur_ok = blur_var >= min_laplacian_var
    checks.append(
        QualityCheckResult(
            name="blur",
            passed=blur_ok,
            value=round(blur_var, 1),
            threshold=f">={min_laplacian_var:.1f}",
            fix_message=(
                "OK"
                if blur_ok
                else f"Image is blurry (focus score {blur_var:.1f}): clean the lens, steady the camera, refocus and retake."
            ),
        )
    )

    # 4. Field-of-view / circular aperture mask check
    center_luma = float(gray[center_mask].mean())
    corner_luma = float(gray[corner_mask].mean())
    active_fraction = float((gray > 15).mean())
    has_dark_vignette = (corner_luma <= 65.0) and (center_luma - corner_luma >= 20.0)
    fov_ok = has_dark_vignette and (0.20 <= active_fraction <= 0.94) and (center_luma >= 35.0)
    checks.append(
        QualityCheckResult(
            name="field_of_view",
            passed=fov_ok,
            value=f"center={center_luma:.0f}, corner={corner_luma:.0f}, area={active_fraction:.2f}",
            threshold="centered disk with dark corners",
            fix_message=(
                "OK"
                if fov_ok
                else "Retinal circle is not properly framed (missing circular dark border or off-center): center the eye in the frame and retake."
            ),
        )
    )

    # 5. Fundus color/appearance sanity check (red/orange dominance in central ROI)
    roi_rgb = image_rgb[center_mask]
    mean_r = float(roi_rgb[:, 0].mean())
    mean_g = float(roi_rgb[:, 1].mean())
    mean_b = float(roi_rgb[:, 2].mean())
    warm_red_dominant = (mean_r > mean_g * 1.15) and (mean_r > mean_b * 1.40) and (mean_r >= 60.0)
    fundus_ok = warm_red_dominant and has_dark_vignette
    checks.append(
        QualityCheckResult(
            name="fundus_appearance",
            passed=fundus_ok,
            value=f"R={mean_r:.0f}, G={mean_g:.0f}, B={mean_b:.0f}",
            threshold="R > 1.15*G and R > 1.40*B with circular border",
            fix_message=(
                "OK"
                if fundus_ok
                else "This does not look like a retinal fundus photo (unexpected color or non-fundus scene): capture an aligned fundus image and retake."
            ),
        )
    )

    retake_reasons = [c.fix_message for c in checks if not c.passed]
    passed = len(retake_reasons) == 0
    summary = (
        "Image quality passed all checks."
        if passed
        else "Retake recommended: " + " ".join(retake_reasons)
    )
    return QualityReport(
        passed=passed,
        checks=checks,
        retake_reasons=retake_reasons,
        summary=summary,
    )


def measure_quality_gate_rate(image_paths: Sequence[str | Path]) -> dict[str, Any]:
    """Measure heuristic quality-gate rejection on a labeled test-image set."""
    checked = 0
    ungradable = 0
    for image_path in image_paths:
        checked += 1
        try:
            image_rgb = load_rgb_image(image_path)
        except (OSError, ValueError):
            ungradable += 1
            continue
        if not assess_image_quality(image_rgb).passed:
            ungradable += 1

    return {
        "checked_images": checked,
        "ungradable_images": ungradable,
        "ungradable_rate": round(ungradable / checked, 4) if checked else None,
        "definition": (
            "Share of held-out test images rejected by the project's technical heuristic "
            "quality gate; this is not a clinically validated gradability metric."
        ),
    }
