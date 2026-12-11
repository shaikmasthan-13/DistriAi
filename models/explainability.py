"""Class-specific Grad-CAM overlays for supported DrishtiAI CNN backbones."""

from __future__ import annotations

from io import BytesIO
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

from models.model_loader import get_gradcam_target_layer
from models.preprocessing import preprocess_for_model, preprocess_image_array


def generate_gradcam_overlays(
    image_rgb: np.ndarray,
    model: nn.Module,
    metadata: dict[str, Any],
    class_indices: Sequence[int],
) -> dict[int, bytes]:
    """Generate actual gradient-weighted CAM overlays for selected class indices."""
    if not class_indices:
        raise ValueError("Select at least one class for the Grad-CAM explanation.")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image with shape (height, width, 3).")

    image_size = int(metadata.get("img_size", 224))
    crop_borders = bool(metadata.get("crop_borders", True))
    use_ben_graham = bool(metadata.get("use_ben_graham", True))
    processed_rgb = preprocess_image_array(
        image_rgb,
        img_size=image_size,
        crop_borders=crop_borders,
        use_ben_graham=use_ben_graham,
    )
    input_tensor = preprocess_for_model(
        image_rgb,
        img_size=image_size,
        crop_borders=crop_borders,
        use_ben_graham=use_ben_graham,
    ).unsqueeze(0)
    try:
        device = next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("The selected model has no parameters.") from exc
    input_tensor = input_tensor.to(device).requires_grad_(True)

    activations: list[torch.Tensor] = []

    def capture_activation(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        del _module, _inputs
        activations.append(output)

    hook = get_gradcam_target_layer(model).register_forward_hook(capture_activation)
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(input_tensor)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise ValueError("The model must return one row of class scores.")
            if not activations:
                raise RuntimeError("The model feature hook did not capture activations.")
            unique_indices = list(dict.fromkeys(int(index) for index in class_indices))
            if any(index < 0 or index >= logits.shape[1] for index in unique_indices):
                raise ValueError("A Grad-CAM class index is outside the model output range.")

            class_cams: dict[int, torch.Tensor] = {}
            for position, class_index in enumerate(unique_indices):
                gradients = torch.autograd.grad(
                    logits[0, class_index],
                    activations[0],
                    retain_graph=position < len(unique_indices) - 1,
                    create_graph=False,
                )[0]
                weights = gradients.mean(dim=(2, 3), keepdim=True)
                class_cams[class_index] = torch.relu(
                    (weights * activations[0]).sum(dim=1, keepdim=True)
                )
    finally:
        hook.remove()

    overlays: dict[int, bytes] = {}
    for class_index, cam in class_cams.items():
        heatmap = cam[0, 0].detach().cpu().numpy()
        heatmap_max = float(heatmap.max())
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max
        heatmap = cv2.resize(
            heatmap.astype(np.float32),
            (processed_rgb.shape[1], processed_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        colored_heatmap = cv2.applyColorMap(
            np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0),
            cv2.COLORMAP_JET,
        )
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        overlay = np.clip(
            processed_rgb.astype(np.float32) * 0.55
            + colored_heatmap.astype(np.float32) * 0.45,
            0,
            255,
        ).astype(np.uint8)
        output = BytesIO()
        Image.fromarray(overlay).save(output, format="PNG")
        overlays[class_index] = output.getvalue()
    return overlays
