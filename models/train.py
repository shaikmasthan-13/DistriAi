"""Two-stage EfficientNet-B0 training, calibration, evaluation, and resume CLI for DrishtiAI."""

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
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from models.image_quality import measure_quality_gate_rate
from models.dataset import (
    APTOSDataset,
    compute_class_weights,
    create_stratified_splits,
    get_split_distribution,
    validate_and_index_aptos,
)
from models.model_loader import (
    build_classifier_model,
    load_trained_model,
    save_model_checkpoint,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all convolutional backbone parameters and BN running stats for Stage 1."""
    classifier = getattr(model, "classifier", None)
    if classifier is None:
        classifier = getattr(model, "fc", None)
    if classifier is None:
        raise ValueError("Unsupported model: expected an EfficientNet classifier or ResNet fc.")
    for param in model.parameters():
        param.requires_grad = False
    for param in classifier.parameters():
        param.requires_grad = True
    model.eval()


def unfreeze_top_blocks(model: nn.Module, from_block: int = 6) -> None:
    """Unfreeze top EfficientNet blocks for Stage 2 while keeping BatchNorm frozen."""
    features = getattr(model, "features", None)
    if features is not None:
        for idx, block in enumerate(features):
            trainable = idx >= from_block
            for param in block.parameters():
                param.requires_grad = trainable
    else:
        layer3 = getattr(model, "layer3", None)
        layer4 = getattr(model, "layer4", None)
        if layer3 is None or layer4 is None:
            raise ValueError("Unsupported model for fine-tuning.")
        for block in (layer3, layer4):
            for param in block.parameters():
                param.requires_grad = True

    classifier = getattr(model, "classifier", None)
    if classifier is None:
        classifier = getattr(model, "fc", None)
    if classifier is None:
        raise ValueError("Unsupported model classifier.")
    for param in classifier.parameters():
        param.requires_grad = True
    freeze_batchnorm_layers(model)


def freeze_batchnorm_layers(model: nn.Module) -> None:
    """Keep all BatchNorm2d layers in eval mode with frozen affine weights during fine-tuning."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad = False


def _collect_logits_and_labels(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            logits_list.append(logits.cpu().numpy())
            labels_list.append(targets.numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit a scalar temperature T > 0 on validation logits to minimize NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.clamp(torch.exp(log_temp), min=0.2, max=5.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted = float(torch.clamp(torch.exp(log_temp.detach()), min=0.2, max=5.0).item())
    return round(fitted, 4)


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute multiclass Expected Calibration Error and reliability curve bin stats."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = len(labels)

    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"bin_mid": round((lo + hi) / 2, 3), "avg_conf": 0.0, "avg_acc": 0.0, "count": 0})
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(accuracies[mask].mean())
        ece += (count / max(n, 1)) * abs(avg_acc - avg_conf)
        bins.append(
            {
                "bin_mid": round((lo + hi) / 2, 3),
                "avg_conf": round(avg_conf, 4),
                "avg_acc": round(avg_acc, 4),
                "count": count,
            }
        )
    return round(float(ece), 4), bins


def choose_referable_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    target_sensitivity: float = 0.90,
) -> float:
    """Select sensitivity-prioritizing binary threshold for Referable DR (grade >= 2)."""
    y_bin = (val_labels >= config.REFERABLE_MIN_GRADE).astype(int)
    p_ref = val_probs[:, config.REFERABLE_MIN_GRADE :].sum(axis=1)

    if len(np.unique(y_bin)) < 2:
        return config.DEFAULT_REFERABLE_THRESHOLD

    best_thresh = config.DEFAULT_REFERABLE_THRESHOLD
    best_spec_at_target = -1.0
    best_youden = -2.0
    best_youden_thresh = config.DEFAULT_REFERABLE_THRESHOLD

    for thresh in np.linspace(0.10, 0.85, 76):
        preds = (p_ref >= thresh).astype(int)
        tp = int(((preds == 1) & (y_bin == 1)).sum())
        fn = int(((preds == 0) & (y_bin == 1)).sum())
        tn = int(((preds == 0) & (y_bin == 0)).sum())
        fp = int(((preds == 1) & (y_bin == 0)).sum())

        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        youden = sens + spec - 1.0

        if youden > best_youden:
            best_youden = youden
            best_youden_thresh = float(thresh)

        if sens >= target_sensitivity and spec >= best_spec_at_target:
            best_spec_at_target = spec
            best_thresh = float(thresh)

    chosen = best_thresh if best_spec_at_target >= 0.0 else float(np.clip(best_youden_thresh, 0.20, 0.60))
    return round(chosen, 3)


def _save_evaluation_plots(
    output_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs_cal: np.ndarray,
    bins_before: list[dict[str, float]],
    bins_after: list[dict[str, float]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    class_labels = [config.DR_CLASSES[i] for i in range(config.NUM_CLASSES)]

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(config.NUM_CLASSES))
    ax.set_yticks(range(config.NUM_CLASSES))
    ax.set_xticklabels(class_labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(class_labels, fontsize=8)
    ax.set_xlabel("Predicted Grade")
    ax.set_ylabel("True Grade")
    ax.set_title("Test Set Confusion Matrix (5-Class DR)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curves (One-vs-Rest + Referable DR)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for c in range(config.NUM_CLASSES):
        y_c = (y_true == c).astype(int)
        if len(np.unique(y_c)) == 2:
            fpr, tpr, _ = roc_curve(y_c, probs_cal[:, c])
            auc_val = roc_auc_score(y_c, probs_cal[:, c])
            ax.plot(fpr, tpr, label=f"{config.DR_CLASSES[c]} (AUC={auc_val:.3f})", linewidth=1.4)

    y_ref = (y_true >= config.REFERABLE_MIN_GRADE).astype(int)
    p_ref = probs_cal[:, config.REFERABLE_MIN_GRADE :].sum(axis=1)
    if len(np.unique(y_ref)) == 2:
        fpr_r, tpr_r, _ = roc_curve(y_ref, p_ref)
        auc_r = roc_auc_score(y_ref, p_ref)
        ax.plot(fpr_r, tpr_r, label=f"Referable DR >=2 (AUC={auc_r:.3f})", color="black", linewidth=2.2, linestyle="--")

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Test Set ROC Curves (Calibrated)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 3. Reliability Curve (Calibration)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")

    valid_b = [b for b in bins_before if b["count"] > 0]
    valid_a = [b for b in bins_after if b["count"] > 0]
    if valid_b:
        ax.plot(
            [b["avg_conf"] for b in valid_b],
            [b["avg_acc"] for b in valid_b],
            "o-",
            label="Uncalibrated",
            alpha=0.75,
        )
    if valid_a:
        ax.plot(
            [b["avg_conf"] for b in valid_a],
            [b["avg_acc"] for b in valid_a],
            "s-",
            label="Temperature scaled",
            linewidth=2,
        )
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Fraction of Positives (Accuracy)")
    ax.set_title("Reliability Diagram (Test Set)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "reliability_curve.png", dpi=150)
    plt.close(fig)


def evaluate_and_save_report(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    temperature: float,
    referable_threshold: float,
    timing_info: dict[str, Any],
    dataset_info: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate calibrated model on held-out test set and write evaluation_report.json + PNGs."""
    t_inf0 = time.perf_counter()
    test_logits, test_labels = _collect_logits_and_labels(model, test_loader, device)
    inf_elapsed = time.perf_counter() - t_inf0

    probs_raw = _softmax(test_logits, temperature=1.0)
    probs_cal = _softmax(test_logits, temperature=temperature)
    y_pred = np.argmax(probs_cal, axis=1)

    accuracy = float(accuracy_score(test_labels, y_pred))
    try:
        qwk = float(cohen_kappa_score(test_labels, y_pred, weights="quadratic"))
        if np.isnan(qwk):
            qwk = 0.0
    except Exception:
        qwk = 0.0

    prec, rec, f1, supp = precision_recall_fscore_support(
        test_labels, y_pred, labels=list(range(config.NUM_CLASSES)), zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        test_labels, y_pred, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        test_labels, y_pred, average="weighted", zero_division=0
    )

    per_class: dict[str, Any] = {}
    for c in range(config.NUM_CLASSES):
        y_c = (test_labels == c).astype(int)
        auc_ovr = (
            round(float(roc_auc_score(y_c, probs_cal[:, c])), 4)
            if len(np.unique(y_c)) == 2
            else None
        )
        per_class[str(c)] = {
            "name": config.DR_CLASSES[c],
            "precision": round(float(prec[c]), 4),
            "recall_sensitivity": round(float(rec[c]), 4),
            "f1": round(float(f1[c]), 4),
            "support": int(supp[c]),
            "roc_auc_ovr": auc_ovr,
        }

    cm = confusion_matrix(test_labels, y_pred, labels=list(range(config.NUM_CLASSES)))

    # Referable DR (grade >= 2) evaluation
    y_ref = (test_labels >= config.REFERABLE_MIN_GRADE).astype(int)
    p_ref_raw = probs_raw[:, config.REFERABLE_MIN_GRADE :].sum(axis=1)
    p_ref_cal = probs_cal[:, config.REFERABLE_MIN_GRADE :].sum(axis=1)
    ref_pred = (p_ref_cal >= referable_threshold).astype(int)

    tp = int(((ref_pred == 1) & (y_ref == 1)).sum())
    fn = int(((ref_pred == 0) & (y_ref == 1)).sum())
    tn = int(((ref_pred == 0) & (y_ref == 0)).sum())
    fp = int(((ref_pred == 1) & (y_ref == 0)).sum())

    ref_sens = tp / max(tp + fn, 1)
    ref_spec = tn / max(tn + fp, 1)
    ref_prec = tp / max(tp + fp, 1)
    ref_auc = (
        round(float(roc_auc_score(y_ref, p_ref_cal)), 4)
        if len(np.unique(y_ref)) == 2
        else None
    )

    ece_before, bins_before = compute_ece(probs_raw, test_labels)
    ece_after, bins_after = compute_ece(probs_cal, test_labels)
    brier_before = (
        round(float(brier_score_loss(y_ref, p_ref_raw)), 4)
        if len(np.unique(y_ref)) == 2
        else None
    )
    brier_after = (
        round(float(brier_score_loss(y_ref, p_ref_cal)), 4)
        if len(np.unique(y_ref)) == 2
        else None
    )

    _save_evaluation_plots(output_dir, test_labels, y_pred, probs_cal, bins_before, bins_after)

    avg_ms = (inf_elapsed / max(len(test_labels), 1)) * 1000.0
    report = {
        "accuracy": round(accuracy, 4),
        "quadratic_weighted_kappa": round(qwk, 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "referable_dr": {
            "definition": f"grade >= {config.REFERABLE_MIN_GRADE} (Moderate NPDR or worse)",
            "threshold": referable_threshold,
            "sensitivity": round(float(ref_sens), 4),
            "specificity": round(float(ref_spec), 4),
            "precision": round(float(ref_prec), 4),
            "roc_auc": ref_auc,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        },
        "calibration": {
            "temperature": temperature,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "brier_referable_before": brier_before,
            "brier_referable_after": brier_after,
            "reliability_bins_after": bins_after,
        },
        "timing": {
            **timing_info,
            "avg_inference_ms_per_image": round(avg_ms, 2),
        },
        "dataset_info": dataset_info,
    }

    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    keep_bn_frozen: bool = False,
) -> tuple[float, float]:
    is_train = optimizer is not None
    if is_train:
        model.train()
        if keep_bn_frozen:
            freeze_batchnorm_layers(model)
    else:
        model.eval()

    total_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.set_grad_enabled(is_train):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(targets.cpu().numpy())

    n_samples = max(sum(len(arr) for arr in all_labels), 1)
    avg_loss = total_loss / n_samples
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    try:
        qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
        if np.isnan(qwk):
            qwk = 0.0
    except Exception:
        qwk = 0.0
    return avg_loss, qwk


def train_pipeline(
    args: argparse.Namespace,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 + Stage 2 training, validation calibration, and test evaluation."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.pt"
    resume_ckpt_path = output_dir / "checkpoint.pt"

    df, val_report = validate_and_index_aptos(
        Path(args.data_dir), check_decode=True, subset=args.subset
    )
    split_df = create_stratified_splits(df, seed=args.seed)
    split_dist = get_split_distribution(split_df)
    print("Split distribution:\n", split_dist.to_string())

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    use_ben_graham = not args.no_ben_graham
    train_ds = APTOSDataset(train_df, img_size=args.img_size, use_ben_graham=use_ben_graham, augment=True)
    val_ds = APTOSDataset(val_df, img_size=args.img_size, use_ben_graham=use_ben_graham, augment=False)
    test_ds = APTOSDataset(test_df, img_size=args.img_size, use_ben_graham=use_ben_graham, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    class_weights = compute_class_weights(train_df["diagnosis"].tolist()).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    pretrained = not args.no_pretrained
    architecture = str(getattr(args, "architecture", "efficientnet_b0"))
    model = build_classifier_model(
        architecture=architecture,
        num_classes=config.NUM_CLASSES,
        pretrained=pretrained,
    ).to(device)

    best_val_qwk = -1.0
    best_val_loss = float("inf")
    start_stage = 1
    start_epoch = 0
    history: list[dict[str, Any]] = []

    if args.resume and resume_ckpt_path.is_file():
        ckpt = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        best_val_qwk = float(ckpt.get("best_val_qwk", -1.0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        start_stage = int(ckpt.get("stage", 1))
        start_epoch = int(ckpt.get("next_epoch", 0))
        history = list(ckpt.get("history", []))
        print(f"Resumed from checkpoint at stage={start_stage}, epoch={start_epoch}.")

    base_meta = {
        "num_classes": config.NUM_CLASSES,
        "architecture": architecture,
        "img_size": args.img_size,
        "use_ben_graham": use_ben_graham,
        "crop_borders": True,
        "temperature": 1.0,
        "referable_threshold": config.DEFAULT_REFERABLE_THRESHOLD,
        "class_names": config.DR_CLASSES,
        "is_pretrained_backbone": pretrained,
        "trained_on": str(args.data_dir),
    }

    t_train0 = time.perf_counter()
    samples_processed = 0

    # Stage 1: Head only
    if start_stage == 1 and args.epochs_head > 0:
        freeze_backbone(model)
        opt_head = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr_head,
            weight_decay=1e-4,
        )
        for epoch in range(start_epoch, args.epochs_head):
            tr_loss, tr_qwk = _run_epoch(
                model, train_loader, criterion, opt_head, device, keep_bn_frozen=True
            )
            va_loss, va_qwk = _run_epoch(model, val_loader, criterion, None, device)
            samples_processed += len(train_ds)
            history.append(
                {
                    "stage": 1,
                    "epoch": epoch + 1,
                    "train_loss": round(tr_loss, 4),
                    "train_qwk": round(tr_qwk, 4),
                    "val_loss": round(va_loss, 4),
                    "val_qwk": round(va_qwk, 4),
                }
            )
            if progress_callback is not None:
                progress_callback(
                    {
                        "stage": "classifier head",
                        "epoch": epoch + 1,
                        "completed_epochs": len(history),
                        "total_epochs": args.epochs_head + args.epochs_finetune,
                        "train_loss": round(tr_loss, 4),
                        "validation_loss": round(va_loss, 4),
                        "validation_qwk": round(va_qwk, 4),
                    }
                )
            print(f"[Stage 1 Epoch {epoch + 1}/{args.epochs_head}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} va_qwk={va_qwk:.4f}")

            if (va_qwk > best_val_qwk) or (np.isclose(va_qwk, best_val_qwk) and va_loss < best_val_loss):
                best_val_qwk = va_qwk
                best_val_loss = va_loss
                save_model_checkpoint(
                    best_model_path,
                    model,
                    {**base_meta, "best_val_qwk": best_val_qwk, "best_val_loss": best_val_loss},
                )

            torch.save(
                {
                    "stage": 1 if (epoch + 1) < args.epochs_head else 2,
                    "next_epoch": (epoch + 1) if (epoch + 1) < args.epochs_head else 0,
                    "model_state_dict": model.state_dict(),
                    "best_val_qwk": best_val_qwk,
                    "best_val_loss": best_val_loss,
                    "history": history,
                },
                resume_ckpt_path,
            )
        start_epoch = 0
        start_stage = 2

    # Stage 2: Fine-tune top blocks with frozen BatchNorm layers
    if start_stage == 2 and args.epochs_finetune > 0:
        if best_model_path.is_file() and start_epoch == 0:
            best_ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
            model.load_state_dict(best_ckpt["model_state_dict"])

        unfreeze_top_blocks(model, from_block=6)
        opt_ft = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr_finetune,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_ft, T_max=max(args.epochs_finetune, 1)
        )
        for epoch in range(start_epoch, args.epochs_finetune):
            tr_loss, tr_qwk = _run_epoch(
                model, train_loader, criterion, opt_ft, device, keep_bn_frozen=True
            )
            scheduler.step()
            va_loss, va_qwk = _run_epoch(model, val_loader, criterion, None, device)
            samples_processed += len(train_ds)
            history.append(
                {
                    "stage": 2,
                    "epoch": epoch + 1,
                    "train_loss": round(tr_loss, 4),
                    "train_qwk": round(tr_qwk, 4),
                    "val_loss": round(va_loss, 4),
                    "val_qwk": round(va_qwk, 4),
                }
            )
            if progress_callback is not None:
                progress_callback(
                    {
                        "stage": "fine-tuning",
                        "epoch": epoch + 1,
                        "completed_epochs": len(history),
                        "total_epochs": args.epochs_head + args.epochs_finetune,
                        "train_loss": round(tr_loss, 4),
                        "validation_loss": round(va_loss, 4),
                        "validation_qwk": round(va_qwk, 4),
                    }
                )
            print(f"[Stage 2 Epoch {epoch + 1}/{args.epochs_finetune}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} va_qwk={va_qwk:.4f}")

            if (va_qwk > best_val_qwk) or (np.isclose(va_qwk, best_val_qwk) and va_loss < best_val_loss):
                best_val_qwk = va_qwk
                best_val_loss = va_loss
                save_model_checkpoint(
                    best_model_path,
                    model,
                    {**base_meta, "best_val_qwk": best_val_qwk, "best_val_loss": best_val_loss},
                )

            torch.save(
                {
                    "stage": 2,
                    "next_epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "best_val_qwk": best_val_qwk,
                    "best_val_loss": best_val_loss,
                    "history": history,
                },
                resume_ckpt_path,
            )

    total_train_seconds = time.perf_counter() - t_train0

    # Ensure best_model.pt exists even if epochs_head==0 and epochs_finetune==0
    if not best_model_path.is_file():
        save_model_checkpoint(
            best_model_path,
            model,
            {**base_meta, "best_val_qwk": best_val_qwk, "best_val_loss": best_val_loss},
        )

    best_model, _ = load_trained_model(best_model_path, device=device)
    val_logits, val_labels = _collect_logits_and_labels(best_model, val_loader, device)
    temperature = fit_temperature_scaling(val_logits, val_labels)
    val_probs_cal = _softmax(val_logits, temperature=temperature)
    referable_threshold = choose_referable_threshold(val_probs_cal, val_labels, target_sensitivity=0.90)

    # Persist calibrated parameters into best_model.pt
    save_model_checkpoint(
        best_model_path,
        best_model,
        {
            **base_meta,
            "best_val_qwk": best_val_qwk,
            "best_val_loss": best_val_loss,
            "temperature": temperature,
            "referable_threshold": referable_threshold,
        },
    )

    samples_per_sec = samples_processed / max(total_train_seconds, 1e-3)
    # Full APTOS has ~3,662 images (~2,563 in 70% train split) for 5 head + 10 finetune epochs
    est_full_epochs = 15
    est_full_cpu_hours = (2563 * est_full_epochs / max(samples_per_sec, 0.1)) / 3600.0

    timing_info = {
        "total_train_seconds": round(total_train_seconds, 2),
        "observed_train_samples_per_sec": round(samples_per_sec, 2),
        "estimated_full_aptos_15ep_hours": round(est_full_cpu_hours, 2),
        "device": str(device),
    }
    dataset_info = {
        "total_valid_images": int(len(split_df)),
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "duplicate_hash_groups": val_report["duplicate_hash_groups"],
        "subset": args.subset,
        "pretrained_backbone": pretrained,
        "architecture": architecture,
        "seed": args.seed,
        "quality_gate": measure_quality_gate_rate(test_df["image_path"].tolist()),
        "limitation": val_report["limitation"],
        "domain_shift_warning": config.APTOS_DOMAIN_DISCLAIMER,
    }

    report = evaluate_and_save_report(
        model=best_model,
        test_loader=test_loader,
        device=device,
        output_dir=output_dir,
        temperature=temperature,
        referable_threshold=referable_threshold,
        timing_info=timing_info,
        dataset_info=dataset_info,
    )

    if args.export_onnx:
        onnx_path = output_dir / "best_model.onnx"
        try:
            dummy = torch.randn(1, 3, args.img_size, args.img_size, device=device)
            torch.onnx.export(
                best_model,
                dummy,
                str(onnx_path),
                input_names=["image"],
                output_names=["logits"],
                opset_version=17,
            )
            print(f"Exported ONNX model to {onnx_path}")
        except Exception as exc:
            print(f"ONNX export skipped ({exc})")

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 for DrishtiAI.")
    parser.add_argument("--data-dir", type=Path, default=config.APTOS_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.SAVED_MODELS_DIR)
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
    parser.add_argument("--export-onnx", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    report = train_pipeline(args)
    print("\nHeld-out Test Evaluation Summary:")
    print(f"  Accuracy: {report['accuracy']}")
    print(f"  Quadratic Weighted Kappa: {report['quadratic_weighted_kappa']}")
    print(
        "  Referable DR (grade >= 2): "
        f"Sens={report['referable_dr']['sensitivity']}, "
        f"Spec={report['referable_dr']['specificity']}, "
        f"AUC={report['referable_dr']['roc_auc']} @ threshold={report['referable_dr']['threshold']}"
    )
    print(
        f"  Calibration ECE: before={report['calibration']['ece_before']} -> "
        f"after={report['calibration']['ece_after']} (T={report['calibration']['temperature']})"
    )
    print(
        f"  Timing: {report['timing']['total_train_seconds']}s | "
        f"Est. full APTOS 15-epoch run on {report['timing']['device']}: "
        f"{report['timing']['estimated_full_aptos_15ep_hours']} hours"
    )


if __name__ == "__main__":
    main()
