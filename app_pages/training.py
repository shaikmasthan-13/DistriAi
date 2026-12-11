"""Configure and run the project's real CPU/GPU model training pipelines."""

import json
from pathlib import Path
from typing import Any

import streamlit as st
import torch

import config
from models.train import parse_args as parse_five_grade_args
from models.train import train_pipeline as train_five_grade_model
from models.train_binary import parse_args as parse_binary_args
from models.train_binary import train_pipeline as train_binary_model

st.caption("Train an actual CNN from labeled local fundus images.")

st.warning(
    "The available local dataset has binary DR/No DR folder labels. It cannot train "
    "a five-grade model. A five-grade run requires the original labeled APTOS-style "
    "CSV and images; no model or metric is fabricated when data is missing.",
    title="Choose the task that matches your labels",
    icon=":material/science:",
)

task_label = st.segmented_control(
    "Training task",
    options=["Binary DR vs No DR", "Five-grade DR severity"],
    default="Binary DR vs No DR",
    key="training_task",
)
is_binary = task_label == "Binary DR vs No DR"
default_data_dir = config.BINARY_APTOS_DIR if is_binary else config.APTOS_DIR
dataset_path = st.text_input(
    "Dataset directory",
    value=str(default_data_dir),
    help=(
        "Binary format: folders named DR and No DR. "
        "Five-grade format: train.csv with id_code and diagnosis plus image files."
    ),
)
output_dir = config.BINARY_SAVED_MODELS_DIR if is_binary else config.SAVED_MODELS_DIR
st.caption(f"Checkpoints and reports will be written to `{output_dir}`.")

cuda_available = torch.cuda.is_available()
device_options = ["CPU"] + (["CUDA GPU"] if cuda_available else [])

with st.container(border=True):
    st.subheader("Training configuration")
    with st.form("model_training_form"):
        first_row_col, second_row_col = st.columns(2)
        with first_row_col:
            architecture_label = st.selectbox(
                "CNN architecture",
                options=["EfficientNet-B0", "ResNet50"],
                key="training_architecture",
            )
            image_size = st.selectbox(
                "Input image size",
                options=[128, 160, 224, 256, 320],
                index=2,
                key="training_img_size",
            )
            batch_size = st.number_input(
                "Batch size",
                min_value=1,
                max_value=128,
                value=8,
                step=1,
                key="training_batch_size",
            )
            device_label = st.selectbox(
                "Training device",
                options=device_options,
                key="training_device",
            )
        with second_row_col:
            head_epochs = st.number_input(
                "Classifier-head epochs",
                min_value=0,
                max_value=100,
                value=1,
                step=1,
                key="training_head_epochs",
            )
            finetune_epochs = st.number_input(
                "Fine-tuning epochs",
                min_value=0,
                max_value=100,
                value=0,
                step=1,
                key="training_finetune_epochs",
            )
            learning_rate = st.number_input(
                "Classifier-head learning rate",
                min_value=0.000001,
                max_value=0.1,
                value=0.001,
                step=0.0001,
                format="%.6f",
                key="training_learning_rate",
            )
            finetune_learning_rate = st.number_input(
                "Fine-tuning learning rate",
                min_value=0.000001,
                max_value=0.1,
                value=0.0001,
                step=0.0001,
                format="%.6f",
                key="training_finetune_learning_rate",
            )
            subset_size = st.number_input(
                "Optional image subset (0 = use all)",
                min_value=0,
                max_value=1000000,
                value=256,
                step=64,
                key="training_subset",
            )
        use_pretrained = st.checkbox(
            "Use ImageNet-pretrained backbone",
            value=True,
            help="The first use may need to download torchvision weights if they are not cached.",
            key="training_pretrained",
        )
        use_local_contrast = st.checkbox(
            "Use Ben Graham local-contrast preprocessing",
            value=True,
            key="training_ben_graham",
        )
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2147483647,
            value=42,
            step=1,
            key="training_seed",
        )
        resume_training = st.checkbox(
            "Resume from an existing training checkpoint",
            value=False,
            key="training_resume",
        )
        start_training = st.form_submit_button(
            "Start model training",
            type="primary",
            width="stretch",
            icon=":material/model_training:",
        )

if not cuda_available:
    st.caption("CUDA is not available in this environment; CPU training is enabled.")

if start_training:
    data_dir = Path(dataset_path).expanduser()
    if not data_dir.is_dir():
        st.error(
            f"Dataset directory does not exist: `{data_dir}`.",
            title="Dataset not found",
        )
    elif int(head_epochs) + int(finetune_epochs) < 1:
        st.error(
            "Choose at least one classifier-head or fine-tuning epoch.",
            title="Training duration required",
        )
    else:
        architecture = (
            "efficientnet_b0"
            if architecture_label == "EfficientNet-B0"
            else "resnet50"
        )
        cli_args = [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--architecture",
            architecture,
            "--img-size",
            str(int(image_size)),
            "--batch-size",
            str(int(batch_size)),
            "--epochs-head",
            str(int(head_epochs)),
            "--epochs-finetune",
            str(int(finetune_epochs)),
            "--lr-head",
            str(float(learning_rate)),
            "--lr-finetune",
            str(float(finetune_learning_rate)),
            "--seed",
            str(int(seed)),
        ]
        if int(subset_size) > 0:
            cli_args.extend(["--subset", str(int(subset_size))])
        if not use_pretrained:
            cli_args.append("--no-pretrained")
        if not use_local_contrast:
            cli_args.append("--no-ben-graham")
        if device_label == "CPU":
            cli_args.append("--cpu")
        if resume_training:
            cli_args.append("--resume")

        args = (
            parse_binary_args(cli_args)
            if is_binary
            else parse_five_grade_args(cli_args)
        )
        progress_bar = st.progress(0.0, text="Validating dataset and starting training.")
        training_status = st.status(
            "Training started; progress updates are emitted after completed epochs.",
            expanded=True,
        )
        epoch_log: list[str] = []

        def update_training_progress(event: dict[str, Any]) -> None:
            total_epochs = max(int(event["total_epochs"]), 1)
            completed = min(int(event["completed_epochs"]), total_epochs)
            progress_bar.progress(
                completed / total_epochs,
                text=(
                    f"{event['stage'].title()} · epoch {event['epoch']} · "
                    f"validation loss {event['validation_loss']:.4f}"
                ),
            )
            epoch_log.append(
                f"{event['stage']} epoch {event['epoch']}: "
                f"train loss={event['train_loss']:.4f}, "
                f"validation loss={event['validation_loss']:.4f}"
            )
            training_status.write(epoch_log[-1])

        try:
            report = (
                train_binary_model(args, progress_callback=update_training_progress)
                if is_binary
                else train_five_grade_model(
                    args,
                    progress_callback=update_training_progress,
                )
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            training_status.update(label="Training failed", state="error")
            st.error(str(exc), title="Training could not be completed")
        else:
            training_status.update(label="Training and held-out evaluation complete", state="complete")
            progress_bar.progress(1.0, text="Training and evaluation complete.")
            st.success(
                f"Checkpoint and held-out evaluation report saved under `{output_dir}`.",
                title="Training completed",
                icon=":material/check_circle:",
            )
            summary_col1, summary_col2, summary_col3 = st.columns(3)
            with summary_col1:
                st.metric("Held-out accuracy", f"{report['accuracy']:.1%}")
            with summary_col2:
                sensitivity = (
                    report["dr_vs_no_dr"]["sensitivity"]
                    if is_binary
                    else report["referable_dr"]["sensitivity"]
                )
                st.metric(
                    "DR sensitivity" if is_binary else "Referable DR sensitivity",
                    f"{sensitivity:.1%}",
                )
            with summary_col3:
                st.metric("Macro F1", f"{report['macro_f1']:.1%}")
            st.warning(
                report.get(
                    "evaluation_note",
                    "Internal public-dataset testing only; this is not external or clinical validation.",
                ),
                title="Interpret evaluation cautiously",
            )
            st.download_button(
                "Download held-out evaluation report (JSON)",
                data=json.dumps(report, indent=2),
                file_name="evaluation_report.json",
                mime="application/json",
            )
            st.cache_resource.clear()
