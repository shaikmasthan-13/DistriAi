"""Standalone binary research demo; never writes screening outcomes."""

from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageOps
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from models.binary_dataset import load_heldout_binary_demo_image
from models.binary_inference import predict_binary_image
from models.case_report import build_binary_case_report_pdf
from utils.image_quality import SUPPORTED_EYE_IMAGE_EXTENSIONS, inspect_eye_image_upload


def _retinal_findings_figure() -> go.Figure:
    figure = go.Figure()

    def add_vessel(points: list[tuple[int, int]], color: str, width: float) -> None:
        figure.add_trace(
            go.Scatter(
                x=[x for x, _ in points],
                y=[670 - y for _, y in points],
                mode="lines",
                line={"color": color, "width": width},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for radius, color in (
        (155, "#D66B22"),
        (140, "#E47D28"),
        (120, "#F39A32"),
        (92, "#F8B849"),
        (58, "#FFD66B"),
    ):
        figure.add_shape(
            type="circle",
            x0=500 - radius,
            x1=500 + radius,
            y0=335 - radius,
            y1=335 + radius,
            fillcolor=color,
            line={"color": color, "width": 1},
            layer="below",
        )

    vessels = [
        ([(450, 337), (416, 310), (395, 270), (348, 235)], "#8D3025", 4),
        ([(450, 337), (414, 340), (384, 360), (345, 370)], "#8D3025", 4),
        ([(450, 337), (423, 366), (399, 409), (365, 452)], "#8D3025", 4),
        ([(450, 337), (471, 301), (474, 245), (491, 177)], "#8D3025", 4),
        ([(450, 337), (494, 327), (543, 331), (582, 312)], "#8D3025", 4),
        ([(450, 337), (481, 359), (506, 401), (520, 490)], "#8D3025", 4),
        ([(450, 337), (510, 292), (574, 243), (651, 208)], "#8D3025", 4),
        ([(450, 337), (523, 367), (583, 411), (650, 464)], "#8D3025", 4),
        ([(402, 291), (384, 278), (371, 262), (359, 246)], "#A84230", 2),
        ([(388, 355), (369, 356), (356, 362), (343, 375)], "#A84230", 2),
        ([(419, 375), (401, 397), (391, 416), (386, 435)], "#A84230", 2),
        ([(466, 285), (461, 259), (465, 235), (472, 211)], "#A84230", 2),
        ([(517, 329), (538, 313), (551, 298), (559, 280)], "#A84230", 2),
        ([(491, 373), (500, 397), (507, 421), (507, 445)], "#A84230", 2),
        ([(548, 288), (577, 274), (601, 255), (618, 238)], "#A84230", 2),
        ([(557, 385), (586, 400), (610, 420), (628, 441)], "#A84230", 2),
    ]
    for points, color, width in vessels:
        add_vessel(points, color, width)

    figure.add_shape(
        type="circle",
        x0=423,
        x1=477,
        y0=308,
        y1=362,
        fillcolor="#FFE7A0",
        line={"color": "#FFE7A0", "width": 1},
    )
    figure.add_trace(
        go.Scatter(
            x=[570, 581, 575, 589],
            y=[405, 400, 390, 410],
            mode="markers",
            marker={"size": [10, 8, 7, 6], "color": "#F6D624"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[541, 552, 560, 532, 474, 488, 462, 613, 621],
            y=[351, 355, 345, 342, 272, 263, 256, 333, 325],
            mode="markers",
            marker={
                "size": [7, 6, 6, 5, 17, 13, 11, 24, 15],
                "color": [
                    "#7B1728",
                    "#7B1728",
                    "#7B1728",
                    "#7B1728",
                    "#9E2430",
                    "#9E2430",
                    "#9E2430",
                    "#FFF2D6",
                    "#FFF2D6",
                ],
                "line": {"color": "#E9C681", "width": 1},
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for points in (
        [(465, 286), (455, 278), (458, 269), (450, 263)],
        [(465, 286), (477, 278), (472, 268), (482, 263)],
        [(465, 286), (466, 274), (462, 269), (466, 258)],
        [(465, 286), (451, 288), (445, 281), (438, 279)],
    ):
        add_vessel(points, "#A32B36", 2.5)
    figure.add_trace(
        go.Scatter(
            x=[617, 635, 625, 603, 641],
            y=[259, 250, 237, 246, 270],
            mode="markers",
            marker={
                "size": 12,
                "symbol": "circle-open",
                "color": "#FFF0B7",
                "line": {"color": "#FFF0B7", "width": 2},
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )

    callouts = [
        (
            145, 556, 570, 405,
            "<b>Hard exudates</b><br>Yellow lipid deposits near<br>leaking retinal vessels.",
        ),
        (
            145, 335, 541, 351,
            "<b>Microaneurysms</b><br>Tiny bulges in small vessels;<br>often an early visible change.",
        ),
        (
            145, 114, 474, 272,
            "<b>Retinal hemorrhages</b><br>Bleeding within retinal layers;<br>appearance can vary.",
        ),
        (
            855, 556, 613, 333,
            "<b>Cotton-wool spots</b><br>Pale, fluffy lesions associated<br>with localized changes.",
        ),
        (
            855, 335, 465, 384,
            "<b>Neovascularization</b><br>Abnormal new vessels needing<br>eye-clinician assessment.",
        ),
        (
            855, 114, 625, 250,
            "<b>Laser scars</b><br>Marks from prior treatment;<br>not interpreted on their own.",
        ),
    ]
    for box_x, box_y, target_x, target_y, text in callouts:
        figure.add_annotation(
            x=target_x,
            y=target_y,
            ax=box_x,
            ay=box_y,
            axref="x",
            ayref="y",
            text=text,
            showarrow=True,
            arrowhead=0,
            arrowwidth=1.5,
            arrowcolor="#7D35A8",
            bgcolor="#FFFFFF",
            bordercolor="#7D35A8",
            borderwidth=2,
            borderpad=8,
            width=235,
            align="left",
            font={
                "family": "Arial, sans-serif",
                "size": 12,
                "color": "#332A38",
            },
        )
        figure.add_trace(
            go.Scatter(
                x=[target_x],
                y=[target_y],
                mode="markers",
                marker={
                    "size": 10,
                    "color": "#FFFFFF",
                    "line": {"color": "#7D35A8", "width": 2},
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for y, text, size, color in (
        (647, "<b>Common diabetic-retinopathy findings</b>", 20, "#261338"),
        (625, "Educational schematic · Appearance varies between people", 12, "#675A70"),
        (18, "Not to scale · Not a screening result or diagnostic guide", 12, "#675A70"),
    ):
        figure.add_annotation(
            x=500,
            y=y,
            text=text,
            showarrow=False,
            font={"family": "Arial, sans-serif", "size": size, "color": color},
        )

    figure.update_layout(
        height=650,
        margin={"l": 8, "r": 8, "t": 4, "b": 4},
        paper_bgcolor="#FCFAFE",
        plot_bgcolor="#FCFAFE",
        showlegend=False,
        xaxis={"range": [0, 1000], "visible": False, "fixedrange": True},
        yaxis={
            "range": [0, 670],
            "visible": False,
            "fixedrange": True,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
    )
    return figure


st.caption("Research-only binary model demonstration · separate from screening records")

with st.container(border=True):
    st.subheader("Presentation walkthrough")
    st.markdown(
        "1. Upload a retinal fundus photo you are authorized to process.\n"
        "2. Run the analysis and explain the technical quality checks first.\n"
        "3. Review the DR / No DR scores, then show the class-specific Grad-CAM.\n"
        "4. Download the research report and finish with the limitations on the Evaluation page."
    )
    st.caption(
        "The synthetic illustrations on the Screening page are not retinal photos "
        "and are not suitable for this model demonstration."
    )

st.warning(
    "This experimental model predicts only DR vs No DR. It does not grade severity, "
    "recommend referrals, or diagnose disease. It has not been validated on arbitrary "
    "downloaded images, rural cameras, or representative local populations.",
    title="Not for clinical decisions",
    icon=":material/health_and_safety:",
)

with st.expander("Educational guide: common retinal findings"):
    st.caption(
        "Original schematic for general education. It is not a retinal photograph, "
        "does not show findings in an uploaded image, and is not for diagnosis."
    )
    st.plotly_chart(
        _retinal_findings_figure(),
        width="stretch",
        config={"displayModeBar": False},
    )

    st.markdown(
        "- **Hard exudates:** bright yellow lipid deposits that may occur near leaking vessels.\n"
        "- **Microaneurysms:** tiny bulges in retinal capillaries.\n"
        "- **Retinal hemorrhages:** small areas of bleeding within retinal layers.\n"
        "- **Cotton-wool spots:** pale lesions associated with localized nerve-fiber changes.\n"
        "- **Neovascularization:** abnormal new vessels that need eye-clinician assessment.\n"
        "- **Laser scars:** marks from prior treatment; not interpreted on their own."
    )

run_heldout_example = False
if config.has_binary_model():
    with st.expander("Presentation example: run a held-out dataset image"):
        st.caption(
            "Loads the first readable, quality-passing image from the reproducible "
            "image-level test split of the local binary dataset. Its known dataset "
            "label is shown for demonstration; this is not new or external validation."
        )
        run_heldout_example = st.button(
            "Run the held-out example",
            key="binary_heldout_example",
            icon=":material/play_circle:",
        )

if not config.has_binary_model():
    st.info(
        "No binary evaluation checkpoint is available. Train the class-folder model "
        "with `python -m models.train_binary` before using this demonstration.",
        title="Binary model unavailable",
        icon=":material/model_training:",
    )
else:
    saved_report = (
        json.loads(config.BINARY_EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        if config.BINARY_EVAL_REPORT_PATH.is_file()
        else {}
    )
    architecture_label = {
        "efficientnet_b0": "EfficientNet-B0",
        "resnet50": "ResNet50",
    }.get(saved_report.get("architecture"), "EfficientNet-B0")
    model_col, task_col, class_col = st.columns(3)
    with model_col:
        st.metric("Trained architecture", architecture_label)
    with task_col:
        st.metric("Prediction task", "Binary classification")
    with class_col:
        st.metric("Output classes", "DR / No DR")
    st.info(
        "The model was trained on APTOS-derived fundus images. Uploaded images are "
        "processed in memory; no patient record, referral, or image file is created.",
        title="Session-only research demo",
        icon=":material/lock:",
    )
    st.page_link(
        "app_pages/evaluation.py",
        label="Review held-out evaluation",
        icon=":material/assessment:",
    )
    with st.container(border=True):
        st.subheader("Analyze one fundus image")
        with st.form("binary_research_demo_form"):
            case_code = st.text_input(
                "Optional pseudonymous report ID",
                max_chars=64,
                help="Do not enter a patient name, phone number, or other identifying information.",
            )
            uploaded_image = st.file_uploader(
                "Upload one retinal fundus photo",
                type=list(SUPPORTED_EYE_IMAGE_EXTENSIONS),
                max_upload_size=10,
                help="JPG/JPEG, PNG, WebP, BMP, or TIFF up to 10 MB.",
                key="binary_research_upload",
            )
            analyze_submitted = st.form_submit_button(
                "Run research-only analysis",
                type="primary",
                width="stretch",
            )

    if uploaded_image is not None:
        st.session_state.pop("binary_research_sample", None)
    sample = st.session_state.get("binary_research_sample")
    if run_heldout_example:
        try:
            with st.spinner("Finding a reproducible held-out dataset example…"):
                sample_bytes, sample_label = load_heldout_binary_demo_image(
                    config.BINARY_APTOS_DIR
                )
        except (FileNotFoundError, OSError, ValueError) as exc:
            st.error(str(exc), title="Held-out example unavailable")
            sample = None
        else:
            st.session_state["binary_research_sample"] = {
                "image_bytes": sample_bytes,
                "ground_truth_label": sample_label,
            }
            sample = st.session_state["binary_research_sample"]

    upload_bytes = (
        uploaded_image.getvalue()
        if uploaded_image is not None
        else sample["image_bytes"]
        if sample is not None
        else None
    )
    upload_hash = sha256(upload_bytes).hexdigest() if upload_bytes is not None else None
    current_analysis = st.session_state.get("binary_research_analysis")
    if current_analysis is not None and current_analysis["upload_hash"] != upload_hash:
        st.session_state.pop("binary_research_analysis", None)
        current_analysis = None

    preview_check = None
    if upload_bytes is not None:
        try:
            preview_check = inspect_eye_image_upload(upload_bytes)
        except ValueError as exc:
            st.error(str(exc), title="Unable to read uploaded image")
        else:
            st.image(
                preview_check["preview_png"],
                alt="Temporary preview of the uploaded retinal image",
                caption=(
                    f"{preview_check['format']} · {preview_check['width']} x "
                    f"{preview_check['height']} pixels"
                ),
            )
            for warning in preview_check["warnings"]:
                st.warning(warning, title="Basic upload check")

    if analyze_submitted or (run_heldout_example and sample is not None):
        if upload_bytes is None or preview_check is None:
            st.error(
                "Upload a readable image before running the research demonstration.",
                title="Image required",
            )
        else:
            try:
                with Image.open(BytesIO(upload_bytes)) as pil_image:
                    image_rgb = np.asarray(
                        ImageOps.exif_transpose(pil_image).convert("RGB"),
                        dtype=np.uint8,
                    )
                with st.spinner("Running the quality gate, binary model, and Grad-CAM…"):
                    result = predict_binary_image(image_rgb)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                st.error(str(exc), title="Research analysis could not be completed")
            else:
                st.session_state["binary_research_analysis"] = {
                    "upload_hash": upload_hash,
                    "case_code": case_code.strip()
                    or (
                        "APTOS-HELDOUT-EXAMPLE"
                        if uploaded_image is None and sample is not None
                        else ""
                    ),
                    "ground_truth_label": (
                        sample["ground_truth_label"]
                        if uploaded_image is None and sample is not None
                        else None
                    ),
                    "result": result,
                    "source_preview_png": preview_check["preview_png"],
                }
                current_analysis = st.session_state["binary_research_analysis"]

    if current_analysis is not None:
        result = current_analysis["result"]
        quality = result["quality_report"]
        if current_analysis.get("ground_truth_label"):
            st.info(
                f"Dataset label for this held-out example: "
                f"**{current_analysis['ground_truth_label']}**. "
                "This image belongs to the internal test split; showing one example "
                "does not establish generalization.",
                title="Local held-out example",
            )
        st.subheader("Image-quality checks")
        quality_rows = [
            {
                "check": check["name"].replace("_", " ").title(),
                "status": "Pass" if check["passed"] else "Retake suggested",
                "measured value": str(check["value"]),
                "threshold": check["threshold"],
                "guidance": check["fix_message"],
            }
            for check in quality["checks"]
        ]
        st.dataframe(
            pd.DataFrame(quality_rows),
            width="stretch",
            hide_index=True,
            alt="Technical image checks and capture guidance; not a clinical quality assessment",
        )
        if not quality["passed"]:
            st.warning(
                quality["summary"],
                title="Model output withheld",
                icon=":material/camera_alt:",
            )
        else:
            probabilities = result["probabilities"]
            top_col, dr_col, no_dr_col = st.columns(3)
            with top_col:
                st.metric("Binary model output", result["class_name"])
            with dr_col:
                st.metric("Model probability: DR", f"{probabilities['DR']:.1%}")
            with no_dr_col:
                st.metric("Model probability: No DR", f"{probabilities['No DR']:.1%}")
            entropy = result["uncertainty"]["normalized_entropy"]
            if entropy > 0.82:
                st.warning(
                    "The two class probabilities are close. Treat this demonstration output as ambiguous; "
                    "it is not a clinical uncertainty threshold.",
                    title="Model output is ambiguous",
                    icon=":material/help:",
                )
            st.caption(
                f"Exploratory normalized entropy: {entropy:.3f} · "
                f"Model processing time: {result['inference_ms']:.1f} ms"
            )
            alternative_class = next(
                name for name in probabilities if name != result["class_name"]
            )
            explain_col, target_col = st.columns(2)
            with explain_col:
                st.image(
                    current_analysis["source_preview_png"],
                    alt="Original uploaded fundus image shown before the model explanation",
                    caption="Uploaded image",
                    width="stretch",
                )
            with target_col:
                st.image(
                    result["gradcam_overlay_png"],
                    alt=(
                        f"Grad-CAM overlay for the predicted {result['class_name']} class; "
                        "highlighting image regions that influenced the score"
                    ),
                    caption=f"Grad-CAM for predicted class: {result['class_name']}",
                    width="stretch",
                )
            alternative_class = st.selectbox(
                "Alternative class to explain",
                options=list(probabilities),
                index=list(probabilities).index(alternative_class),
                key=f"binary_alternative_class_{current_analysis['upload_hash'][:10]}",
                help="Choose the class score whose influence map you want to inspect.",
            )
            st.image(
                result["gradcam_by_class_png"][alternative_class],
                alt=(
                    f"Grad-CAM overlay for the alternative {alternative_class} class; "
                    "highlighting image regions that influenced that class score"
                ),
                caption=f"Grad-CAM for alternative class: {alternative_class}",
                width="stretch",
            )
            st.caption(
                "Color scale: blue indicates lower activation and red indicates stronger activation. "
                "Grad-CAM is not a lesion map or clinically validated explanation."
            )
            report_payload = {
                "report_id": current_analysis["case_code"] or None,
                "task": "binary_dr_vs_no_dr",
                "model_output": result["class_name"],
                "held_out_example_label": current_analysis.get("ground_truth_label"),
                "probabilities": probabilities,
                "uncertainty": result["uncertainty"],
                "quality_checks": quality,
                "clinical_status": "research demonstration only; not a diagnosis or referral",
                "limitations": [
                    "Binary labels do not identify DR severity or referral urgency.",
                    "Patient identifiers were unavailable; evaluation used an image-level split.",
                    "No external validation on rural cameras or representative local populations.",
                ],
            }
            pdf_report = build_binary_case_report_pdf(
                current_analysis["case_code"],
                result,
                current_analysis["source_preview_png"],
            )
            preview_report = st.toggle(
                "Preview PDF report before downloading",
                key="binary_pdf_report_preview",
            )
            if preview_report:
                st.pdf(
                    pdf_report,
                    height=700,
                    alt="Binary research case report preview",
                )
            download_col, clear_col = st.columns(2)
            with download_col:
                st.download_button(
                    "Download case report (PDF)",
                    data=pdf_report,
                    file_name="drishti_research_case_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
                st.download_button(
                    "Download result data (JSON)",
                    data=json.dumps(report_payload, indent=2),
                    file_name="drishti_research_case_report.json",
                    mime="application/json",
                    width="stretch",
                )
            with clear_col:
                if st.button(
                    "Clear analysis result",
                    icon=":material/delete:",
                    width="stretch",
                ):
                    st.session_state.pop("binary_research_analysis", None)
                    st.session_state.pop("binary_research_sample", None)
                    st.rerun()
            st.caption(
                "The image and result remain only in this Streamlit session so the report can be downloaded. "
                "Remove the upload with its file-uploader control when finished; nothing is written to disk or the patient database."
            )
