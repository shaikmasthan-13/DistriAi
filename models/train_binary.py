"""Two-stage EfficientNet-B0 training for binary DR vs No DR folders."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from models.binary_dataset import BINARY_CLASS_NAMES, validate_and_index_binary
from models.dataset import (
    APTOSDataset,
    compute_class_weights,
    create_stratified_splits,
)
from models.image_quality import measure_quality_gate_rate
from models.model_loader import build_classifier_model, load_trained_model, save_model_checkpoint
from models.train import (
    _collect_logits_and_labels,
    _run_epoch,
    _softmax,
    compute_ece,
    fit_temperature_scaling,
    freeze_backbone,
    unfreeze_top_blocks,
)


def _save_binary_plots(
    output_dir: Path,
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    bins_before: list[dict[str, float]],
    bins_after: list[dict[str, float]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = [BINARY_CLASS_NAMES[i] for i in range(2)]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], labels=class_names)
    ax.set_yticks([0, 1], labels=class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Held-out Test Confusion Matrix (Binary DR)")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    binary_labels = (labels == 1).astype(int)
    if len(np.unique(binary_labels)) == 2:
        fpr, tpr, _ = roc_curve(binary_labels, probabilities[:, 1])
        auc = roc_auc_score(binary_labels, probabilities[:, 1])
        ax.plot(fpr, tpr, label=f"DR vs No DR (AUC={auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (DR sensitivity)")
    ax.set_title("Held-out Test ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for bins, marker, label in (
        (bins_before, "o-", "Uncalibrated"),
        (bins_after, "s-", "Temperature scaled"),
    ):
        valid = [item for item in bins if item["count"] > 0]
        if valid:
            ax.plot(
                [item["avg_conf"] for item in valid],
                [item["avg_acc"] for item in valid],
                marker,
                label=label,
            )
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Fraction correct")
    ax.set_title("Held-out Test Reliability")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "reliability_curve.png", dpi=150)
    plt.close(fig)


def _evaluate_binary(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    temperature: float,
    timing_info: dict[str, Any],
    dataset_info: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    logits, labels = _collect_logits_and_labels(model, test_loader, device)
    inference_seconds = time.perf_counter() - started

    raw_probabilities = _softmax(logits)
    probabilities = _softmax(logits, temperature=temperature)
    predictions = np.argmax(probabilities, axis=1)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    macro_f1 = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )[2]
    weighted_f1 = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )[2]
    auc = (
        float(roc_auc_score(labels, probabilities[:, 1]))
        if len(np.unique(labels)) == 2
        else None
    )
    specificity = float(matrix[0, 0] / max(matrix[0, 0] + matrix[0, 1], 1))
    sensitivity = float(recall[1])
    ece_before, bins_before = compute_ece(raw_probabilities, labels)
    ece_after, bins_after = compute_ece(probabilities, labels)
    brier_before = float(brier_score_loss(labels, raw_probabilities[:, 1]))
    brier_after = float(brier_score_loss(labels, probabilities[:, 1]))

    _save_binary_plots(
        output_dir,
        labels,
        predictions,
        probabilities,
        bins_before,
        bins_after,
    )

    report = {
        "task": "binary_dr_vs_no_dr",
        "positive_class": "DR",
        "decision_threshold": 0.5,
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predictions)), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            str(index): {
                "name": BINARY_CLASS_NAMES[index],
                "precision": round(float(precision[index]), 4),
                "recall_sensitivity": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index in range(2)
        },
        "dr_vs_no_dr": {
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "precision": round(float(precision[1]), 4),
            "f1": round(float(f1[1]), 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "true_positive": int(matrix[1, 1]),
            "false_positive": int(matrix[0, 1]),
            "true_negative": int(matrix[0, 0]),
            "false_negative": int(matrix[1, 0]),
        },
        "calibration": {
            "temperature": temperature,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "brier_dr_before": round(brier_before, 4),
            "brier_dr_after": round(brier_after, 4),
            "reliability_bins_after": bins_after,
        },
        "timing": {
            **timing_info,
            "avg_inference_ms_per_image": round(
                inference_seconds / max(len(labels), 1) * 1000.0, 2
            ),
        },
        "dataset_info": dataset_info,
        "evaluation_note": (
            "Research/class-project evaluation only. The binary labels do not identify DR grade "
            "or establish a clinical referral threshold; results are not clinical validation."
        ),
    }
    return report


def train_pipeline(
    args: argparse.Namespace,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train, calibrate, and evaluate a binary classifier using class-folder labels."""
    if args.epochs_head < 0 or args.epochs_finetune < 0:
        raise ValueError("Epoch counts must be zero or greater.")
    if args.epochs_head + args.epochs_finetune == 0:
        raise ValueError("At least one training epoch is required.")

    data_df, validation_report = validate_and_index_binary(
        Path(args.data_dir), check_decode=True, subset=args.subset
    )
    split_df = create_stratified_splits(data_df, seed=args.seed)
    for split_name in ("train", "val", "test"):
        split_labels = set(
            split_df.loc[split_df["split"] == split_name, "diagnosis"].astype(int)
        )
        if split_labels != {0, 1}:
            raise ValueError(
                f"The {split_name} split must contain both DR and No DR images; "
                "provide more labeled images."
            )

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    use_ben_graham = not args.no_ben_graham

    train_ds = APTOSDataset(
        train_df,
        img_size=args.img_size,
        use_ben_graham=use_ben_graham,
        augment=True,
    )
    val_ds = APTOSDataset(
        val_df,
        img_size=args.img_size,
        use_ben_graham=use_ben_graham,
        augment=False,
    )
    test_ds = APTOSDataset(
        test_df,
        img_size=args.img_size,
        use_ben_graham=use_ben_graham,
        augment=False,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.pt"
    resume_path = output_dir / "checkpoint.pt"
    class_weights = compute_class_weights(train_df["diagnosis"].tolist(), num_classes=2)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    pretrained = not args.no_pretrained
    architecture = str(getattr(args, "architecture", "efficientnet_b0"))
    model = build_classifier_model(
        architecture=architecture,
        num_classes=2,
        pretrained=pretrained,
    ).to(device)

    best_val_kappa = -1.0
    best_val_loss = float("inf")
    start_stage = 1
    start_epoch = 0
    history: list[dict[str, Any]] = []
    if args.resume and resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        best_val_kappa = float(checkpoint.get("best_val_kappa", -1.0))
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        start_stage = int(checkpoint.get("stage", 1))
        start_epoch = int(checkpoint.get("next_epoch", 0))
        history = list(checkpoint.get("history", []))
        print(f"Resumed binary training at stage={start_stage}, epoch={start_epoch}.")

    base_meta = {
        "task": "binary_dr_vs_no_dr",
        "architecture": architecture,
        "num_classes": 2,
        "class_names": {"0": "No DR", "1": "DR"},
        "positive_class": "DR",
        "decision_threshold": 0.5,
        "img_size": args.img_size,
        "use_ben_graham": use_ben_graham,
        "crop_borders": True,
        "is_pretrained_backbone": pretrained,
        "trained_on": str(args.data_dir),
    }
    training_started = time.perf_counter()
    samples_processed = 0

    def run_stage(
        stage: int,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None = None,
    ) -> None:
        nonlocal best_val_kappa, best_val_loss, samples_processed, history
        max_epochs = args.epochs_head if stage == 1 else args.epochs_finetune
        for current_epoch in range(epoch, max_epochs):
            train_loss, train_kappa = _run_epoch(
                model, train_loader, criterion, optimizer, device, keep_bn_frozen=True
            )
            val_loss, val_kappa = _run_epoch(model, val_loader, criterion, None, device)
            samples_processed += len(train_ds)
            history.append(
                {
                    "stage": stage,
                    "epoch": current_epoch + 1,
                    "train_loss": round(train_loss, 4),
                    "train_kappa": round(train_kappa, 4),
                    "val_loss": round(val_loss, 4),
                    "val_kappa": round(val_kappa, 4),
                }
            )
            if progress_callback is not None:
                progress_callback(
                    {
                        "stage": "classifier head" if stage == 1 else "fine-tuning",
                        "epoch": current_epoch + 1,
                        "completed_epochs": len(history),
                        "total_epochs": args.epochs_head + args.epochs_finetune,
                        "train_loss": round(train_loss, 4),
                        "validation_loss": round(val_loss, 4),
                        "validation_kappa": round(val_kappa, 4),
                    }
                )
            print(
                f"[Binary stage {stage} epoch {current_epoch + 1}/{max_epochs}] "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_kappa={val_kappa:.4f}"
            )

            if (val_kappa > best_val_kappa) or (
                np.isclose(val_kappa, best_val_kappa) and val_loss < best_val_loss
            ):
                best_val_kappa = val_kappa
                best_val_loss = val_loss
                save_model_checkpoint(
                    best_model_path,
                    model,
                    {
                        **base_meta,
                        "best_val_kappa": best_val_kappa,
                        "best_val_loss": best_val_loss,
                    },
                )

            torch.save(
                {
                    "stage": stage if current_epoch + 1 < max_epochs else stage + 1,
                    "next_epoch": current_epoch + 1 if current_epoch + 1 < max_epochs else 0,
                    "model_state_dict": model.state_dict(),
                    "best_val_kappa": best_val_kappa,
                    "best_val_loss": best_val_loss,
                    "history": history,
                },
                resume_path,
            )
            if scheduler is not None:
                scheduler.step()

    if start_stage == 1 and args.epochs_head > 0:
        freeze_backbone(model)
        head_optimizer = torch.optim.AdamW(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=args.lr_head,
            weight_decay=1e-4,
        )
        run_stage(1, start_epoch, head_optimizer)
        start_stage = 2
        start_epoch = 0
    elif start_stage == 1 and args.epochs_head == 0:
        start_stage = 2

    if start_stage == 2 and args.epochs_finetune > 0:
        if start_epoch == 0 and best_model_path.is_file():
            best_checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
            model.load_state_dict(best_checkpoint["model_state_dict"])
        unfreeze_top_blocks(model, from_block=6)
        fine_tune_optimizer = torch.optim.AdamW(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=args.lr_finetune,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            fine_tune_optimizer, T_max=max(args.epochs_finetune, 1)
        )
        run_stage(2, start_epoch, fine_tune_optimizer, scheduler)

    training_seconds = time.perf_counter() - training_started
    best_model, _ = load_trained_model(best_model_path, device=device)
    val_logits, val_labels = _collect_logits_and_labels(best_model, val_loader, device)
    temperature = fit_temperature_scaling(val_logits, val_labels)
    save_model_checkpoint(
        best_model_path,
        best_model,
        {
            **base_meta,
            "best_val_kappa": best_val_kappa,
            "best_val_loss": best_val_loss,
            "temperature": temperature,
        },
    )

    dataset_info = {
        **validation_report,
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "seed": args.seed,
        "quality_gate": measure_quality_gate_rate(test_df["image_path"].tolist()),
        "split_method": "70/15/15 stratified image-level split grouped by exact image hash",
    }
    timing_info = {
        "total_train_seconds": round(training_seconds, 2),
        "observed_train_samples_per_second": round(
            samples_processed / max(training_seconds, 1e-3), 2
        ),
        "device": str(device),
    }
    report = _evaluate_binary(
        best_model,
        test_loader,
        device,
        output_dir,
        temperature,
        timing_info,
        dataset_info,
    )
    report["architecture"] = architecture
    report["training_history"] = history
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 for binary DR vs No DR classification."
    )
    parser.add_argument("--data-dir", type=Path, default=config.BINARY_APTOS_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.BINARY_SAVED_MODELS_DIR)
    parser.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    parser.add_argument(
        "--architecture",
        choices=("efficientnet_b0", "resnet50"),
        default="efficientnet_b0",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-head", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=10)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-ben-graham", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    report = train_pipeline(args)
    print("\nHeld-out binary test evaluation:")
    print(f"  Accuracy: {report['accuracy']:.4f}")
    print(f"  Balanced accuracy: {report['balanced_accuracy']:.4f}")
    print(f"  DR sensitivity: {report['dr_vs_no_dr']['sensitivity']:.4f}")
    print(f"  No DR specificity: {report['dr_vs_no_dr']['specificity']:.4f}")
    print(f"  DR ROC-AUC: {report['dr_vs_no_dr']['roc_auc']}")
    print(f"  Report: {Path(args.output_dir) / 'evaluation_report.json'}")


if __name__ == "__main__":
    main()
