"""Tests for binary DR / No DR dataset validation and training reports."""

import json
from pathlib import Path

from PIL import Image
import torch

from models.binary_dataset import (
    load_heldout_binary_demo_image,
    validate_and_index_binary,
)
from models.train_binary import parse_args, train_pipeline
from tests.test_phase2_data import make_synthetic_fundus_rgb
from tests.test_phase4_inference import make_sharp_fundus_rgb


def build_mock_binary_dir(root: Path, count_per_class: int = 40) -> Path:
    for folder in ("No DR", "DR"):
        class_dir = root / folder
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count_per_class):
            image = make_synthetic_fundus_rgb(
                seed=1000 + index + (10000 if folder == "DR" else 0),
                size=96,
                border=8,
            )
            Image.fromarray(image).save(class_dir / f"{folder.replace(' ', '_')}_{index:03d}.png")
    return root


def test_binary_validation_excludes_corrupt_and_conflicting_images(tmp_path: Path) -> None:
    data_dir = build_mock_binary_dir(tmp_path / "binary", count_per_class=8)
    (data_dir / "DR" / "corrupt.png").write_bytes(b"not an image")
    (data_dir / "No DR" / "same_as_dr.png").write_bytes(
        (data_dir / "DR" / "DR_000.png").read_bytes()
    )

    df, report = validate_and_index_binary(data_dir)

    assert len(df) == 15
    assert set(df["diagnosis"]) == {0, 1}
    assert report["class_counts"] == {"No DR": 8, "DR": 7}
    assert report["corrupt_images"] == 1
    assert report["conflicting_label_duplicate_groups"] == 1
    assert report["excluded_conflicting_label_images"] == 2


def test_heldout_demo_example_comes_from_reproducible_test_split(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "binary_fundus"
    for folder in ("No DR", "DR"):
        class_dir = data_dir / folder
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in range(8):
            class_offset = 100 if folder == "DR" else 0
            image = make_sharp_fundus_rgb(size=448 + class_offset + index)
            Image.fromarray(image).save(class_dir / f"example_{index:02}.png")

    image_bytes, known_label = load_heldout_binary_demo_image(data_dir)
    assert image_bytes.startswith(b"\x89PNG")
    assert known_label in {"DR", "No DR"}


def test_binary_training_generates_two_class_report_and_artifacts(tmp_path: Path) -> None:
    data_dir = build_mock_binary_dir(tmp_path / "binary", count_per_class=40)
    output_dir = tmp_path / "saved_models" / "binary"
    args = parse_args(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--img-size",
            "64",
            "--batch-size",
            "16",
            "--epochs-head",
            "1",
            "--epochs-finetune",
            "0",
            "--no-pretrained",
            "--cpu",
        ]
    )

    progress_events: list[dict[str, object]] = []
    report = train_pipeline(args, progress_callback=progress_events.append)

    assert (output_dir / "best_model.pt").is_file()
    assert (output_dir / "evaluation_report.json").is_file()
    assert (output_dir / "confusion_matrix.png").is_file()
    assert (output_dir / "roc_curves.png").is_file()
    assert (output_dir / "reliability_curve.png").is_file()
    loaded = json.loads((output_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert loaded["task"] == "binary_dr_vs_no_dr"
    assert loaded["architecture"] == "efficientnet_b0"
    assert loaded["positive_class"] == "DR"
    assert len(loaded["confusion_matrix"]) == 2
    assert set(loaded["per_class"]) == {"0", "1"}
    assert report["dataset_info"]["valid_images"] == 80
    assert report["dataset_info"]["test_count"] > 0
    assert len(progress_events) == 1
    assert progress_events[0]["completed_epochs"] == 1
    assert progress_events[0]["validation_loss"] >= 0
    checkpoint = torch.load(
        output_dir / "best_model.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["num_classes"] == 2
