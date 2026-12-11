from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

import config
from models.binary_inference import predict_binary_image
from models.case_report import build_binary_case_report_pdf
from models.model_loader import (
    build_classifier_model,
    build_efficientnet_b0,
    get_gradcam_target_layer,
    load_trained_model,
    save_model_checkpoint,
)
from tests.test_phase4_inference import make_sharp_fundus_rgb


def _binary_metadata() -> dict[str, object]:
    return {
        "task": "binary_dr_vs_no_dr",
        "num_classes": 2,
        "class_names": {"0": "No DR", "1": "DR"},
        "img_size": 224,
        "use_ben_graham": True,
        "crop_borders": True,
        "temperature": 1.0,
    }


def test_quality_gate_withholds_output_for_low_resolution_image() -> None:
    image = np.zeros((120, 120, 3), dtype=np.uint8)

    result = predict_binary_image(image)

    assert result["class_name"] is None
    assert result["probabilities"] is None
    assert result["gradcam_overlay_png"] is None
    assert result["quality_report"]["passed"] is False
    assert any(
        check["name"] == "resolution" and not check["passed"]
        for check in result["quality_report"]["checks"]
    )


def test_binary_prediction_generates_gradcam_and_in_memory_pdf() -> None:
    model = build_efficientnet_b0(num_classes=2, pretrained=False).eval()
    image = make_sharp_fundus_rgb(448)

    result = predict_binary_image(image, model=model, metadata=_binary_metadata())

    assert result["quality_report"]["passed"] is True
    assert result["class_name"] in {"DR", "No DR"}
    assert set(result["probabilities"]) == {"DR", "No DR"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert result["uncertainty"]["normalized_entropy"] >= 0

    with Image.open(BytesIO(result["gradcam_overlay_png"])) as overlay:
        assert overlay.format == "PNG"
        assert overlay.size == (224, 224)

    image_buffer = BytesIO()
    Image.fromarray(image).save(image_buffer, format="PNG")
    pdf_report = build_binary_case_report_pdf(
        "DEMO-CASE-01",
        result,
        image_buffer.getvalue(),
    )
    assert pdf_report.startswith(b"%PDF-")


def test_resnet50_checkpoint_loads_and_generates_class_gradcam(
    tmp_path: Path,
) -> None:
    model = build_classifier_model(
        architecture="resnet50",
        num_classes=2,
        pretrained=False,
    )
    checkpoint_path = tmp_path / "resnet_binary.pt"
    save_model_checkpoint(
        checkpoint_path,
        model,
        {
            "task": "binary_dr_vs_no_dr",
            "architecture": "resnet50",
            "num_classes": 2,
            "class_names": {"0": "No DR", "1": "DR"},
            "img_size": 224,
            "use_ben_graham": True,
            "crop_borders": True,
            "temperature": 1.0,
        },
    )

    loaded, metadata = load_trained_model(checkpoint_path, device="cpu")
    assert get_gradcam_target_layer(loaded) is loaded.layer4[-1]
    result = predict_binary_image(
        make_sharp_fundus_rgb(448),
        model=loaded,
        metadata=metadata,
    )
    assert result["class_name"] in {"DR", "No DR"}
    assert set(result["gradcam_by_class_png"]) == {"DR", "No DR"}


def test_model_demo_page_explains_when_checkpoint_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "has_binary_model", lambda: False)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(app_path, default_timeout=10).run()
    app.switch_page("app_pages/model_demo.py").run()

    assert not app.exception
    assert any(
        "This experimental model predicts only DR vs No DR" in item.value
        for item in app.warning
    )
    assert any(
        "No binary evaluation checkpoint is available" in item.value
        for item in app.info
    )


def test_evaluation_page_shows_real_report_metadata_and_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "evaluation_report.json"
    report_path.write_text(
        json.dumps(
            {
                "task": "binary_dr_vs_no_dr",
                "architecture": "efficientnet_b0",
                "accuracy": 0.9,
                "macro_f1": 0.89,
                "dr_vs_no_dr": {
                    "sensitivity": 0.88,
                    "specificity": 0.92,
                    "roc_auc": 0.95,
                },
                "dataset_info": {
                    "valid_images": 120,
                    "test_count": 18,
                    "train_count": 84,
                    "val_count": 18,
                    "split_method": "70/15/15 image-level split",
                    "limitation": "No patient IDs are available.",
                },
                "evaluation_note": "Research evaluation only.",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "BINARY_EVAL_REPORT_PATH", report_path)
    monkeypatch.setattr(config, "BINARY_SAVED_MODELS_DIR", tmp_path)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(app_path, default_timeout=10).run()
    app.switch_page("app_pages/evaluation.py").run()

    assert not app.exception
    metric_values = {metric.label: metric.value for metric in app.metric}
    assert metric_values["Usable dataset images"] == "120"
    assert metric_values["Held-out test images"] == "18"
    assert metric_values["Split type"] == "Image-level"
    assert metric_values["Accuracy"] == "90.0%"
    assert any("not an external or clinical validation set" in item.value for item in app.caption)
    assert any("Patient-level separation and independent external validation were not performed" in item.value for item in app.warning)
