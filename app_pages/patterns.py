"""Exploratory analysis of actual local dataset images and labels."""

from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st

import config
from models.binary_dataset import BINARY_CLASS_NAMES, validate_and_index_binary
from models.dataset import (
    create_stratified_splits,
    validate_and_index_aptos,
)
from models.image_quality import assess_image_quality
from models.preprocessing import load_rgb_image


@st.cache_data(ttl=300, max_entries=4)
def _load_dataset_index(task: str, data_dir: str) -> tuple[pd.DataFrame, dict]:
    if task == "binary":
        return validate_and_index_binary(Path(data_dir), check_decode=True)
    return validate_and_index_aptos(Path(data_dir), check_decode=True)


st.caption("Explore local dataset labels and image properties; no patient demographics are inferred.")
dataset_type = st.segmented_control(
    "Dataset format",
    options=["Binary class folders", "Five-grade APTOS CSV"],
    default="Binary class folders",
    key="patterns_dataset_type",
)
is_binary = dataset_type == "Binary class folders"
default_path = config.BINARY_APTOS_DIR if is_binary else config.APTOS_DIR

with st.form("dataset_pattern_form"):
    data_dir = st.text_input("Dataset directory", value=str(default_path))
    quality_sample_size = st.number_input(
        "Images to sample for dimensions and heuristic quality checks",
        min_value=10,
        max_value=1000,
        value=50,
        step=10,
    )
    analyze_dataset = st.form_submit_button(
        "Analyze local dataset",
        type="primary",
        width="stretch",
        icon=":material/analytics:",
    )

if analyze_dataset:
    task = "binary" if is_binary else "five_grade"
    try:
        with st.spinner("Validating local labels and image files…"):
            indexed_df, validation_report = _load_dataset_index(task, data_dir)
            split_df = create_stratified_splits(indexed_df, seed=42)
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(str(exc), title="Dataset could not be analyzed")
    else:
        diagnosis_names = BINARY_CLASS_NAMES if is_binary else config.DR_CLASSES
        class_counts = (
            indexed_df["diagnosis"]
            .value_counts()
            .sort_index()
            .rename_axis("label")
            .reset_index(name="images")
        )
        class_counts["class"] = class_counts["label"].map(
            lambda value: diagnosis_names[int(value)]
        )
        class_counts = class_counts[["class", "images"]]

        selected_images = indexed_df.sample(
            n=min(int(quality_sample_size), len(indexed_df)),
            random_state=42,
        )
        dimension_rows = []
        quality_pass_count = 0
        unreadable_count = 0
        with st.spinner(
            f"Checking dimensions and technical image heuristics for "
            f"{len(selected_images)} sampled images…"
        ):
            for row in selected_images.itertuples(index=False):
                image_path = Path(row.image_path)
                try:
                    with Image.open(image_path) as pil_image:
                        width, height = pil_image.size
                    quality = assess_image_quality(load_rgb_image(image_path))
                except (OSError, ValueError):
                    unreadable_count += 1
                    continue
                quality_pass_count += int(quality.passed)
                min_side = min(width, height)
                dimension_group = (
                    "<512 px"
                    if min_side < 512
                    else "512–1023 px"
                    if min_side < 1024
                    else "1024–2047 px"
                    if min_side < 2048
                    else "≥2048 px"
                )
                dimension_rows.append(
                    {
                        "class": diagnosis_names[int(row.diagnosis)],
                        "width": width,
                        "height": height,
                        "short_side_group": dimension_group,
                        "quality_gate": "Pass" if quality.passed else "Review/retake",
                    }
                )

        st.subheader("Observed dataset")
        st.caption(
            f"Source: `{data_dir}` · Valid images indexed: {len(indexed_df)} · "
            f"Sample checked: {len(dimension_rows) + unreadable_count}"
        )
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        with summary_col1:
            st.metric("Valid images", len(indexed_df))
        with summary_col2:
            st.metric("Sampled images", len(dimension_rows) + unreadable_count)
        with summary_col3:
            sampled_total = len(dimension_rows) + unreadable_count
            reject_rate = (
                1.0 - quality_pass_count / sampled_total if sampled_total else 0.0
            )
            st.metric("Heuristic reject rate (sample)", f"{reject_rate:.1%}")

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": class_counts},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "minInterval": 1},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "class", "y": "images"},
                            "label": {"show": True, "position": "top"},
                        }
                    ],
                },
                height=300,
                alt="Observed image counts by available dataset label",
            )
        with chart_col2:
            dimensions_df = pd.DataFrame(dimension_rows)
            if not dimensions_df.empty:
                dimension_counts = (
                    dimensions_df["short_side_group"]
                    .value_counts()
                    .rename_axis("minimum image side")
                    .reset_index(name="sampled images")
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": dimension_counts},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "minInterval": 1},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {
                                    "x": "minimum image side",
                                    "y": "sampled images",
                                },
                            }
                        ],
                    },
                    height=300,
                    alt="Observed minimum image-side dimensions in the deterministic sample",
                )
            else:
                st.info("No readable image dimensions were available in the sample.")

        st.subheader("Split and integrity summary")
        split_counts = (
            split_df.groupby(["split", "diagnosis"])
            .size()
            .rename("images")
            .reset_index()
        )
        split_counts["class"] = split_counts["diagnosis"].map(
            lambda value: diagnosis_names[int(value)]
        )
        st.dataframe(
            split_counts[["split", "class", "images"]],
            width="stretch",
            hide_index=True,
            alt="Actual image counts by reproducible train, validation, and test split",
        )
        st.json(validation_report)
        st.caption(
            f"Sample heuristic passed {quality_pass_count} of "
            f"{len(dimension_rows) + unreadable_count} images; "
            f"{unreadable_count} could not be decoded. This is not a clinical ungradable rate."
        )
        st.warning(
            "The local quality checks are technical heuristics only; they are not "
            "a clinically validated gradability model.",
            title="Quality-check limitation",
        )

st.warning(
    "Camera/device, patient age, and sex subgroup analyses are unavailable unless "
    "those fields exist in the source dataset. This app does not infer or fabricate them.",
    title="Unavailable subgroup metadata",
    icon=":material/data_alert:",
)
