"""System status, model metrics, disclaimers, and APTOS domain-shift documentation page."""

import json
from pathlib import Path
import pandas as pd
import streamlit as st

import config

db_path = Path(st.session_state.get("active_db_path", str(config.DB_PATH)))

st.caption("Runtime configuration, honest evaluation metrics, and offline readiness.")

col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("Model & inference status")
        if not config.is_demo_mode():
            st.success(
                f"Model artifact found at `{config.MODEL_PATH.name}`.",
                title="Model available",
                icon=":material/check_circle:",
            )
        elif config.has_binary_model():
            st.info(
                f"Binary model `{config.BINARY_MODEL_PATH.name}` is available for evaluation "
                "only; it is not integrated into screening predictions.",
                title="Binary model trained",
                icon=":material/analytics:",
            )
        elif config.is_demo_mode():
            st.warning(
                "No model is configured for screening predictions. "
                "The application is running in Demo Mode with AI predictions disabled.",
                title="Demo Mode",
                icon=":material/science:",
            )
        if config.is_demo_mode() and config.has_binary_model():
            model_details = (
                "- **Available model:** Binary DR vs No DR (evaluation only)\n"
                f"- **Input image size:** {config.IMG_SIZE} x {config.IMG_SIZE} px\n"
                "- **Screening predictions:** Disabled; binary results are not referral grades\n"
            )
        else:
            model_details = (
                "- **Model architecture:** EfficientNet-B0 (PyTorch CPU)\n"
                f"- **Input image size:** {config.IMG_SIZE} x {config.IMG_SIZE} px\n"
                f"- **Referable DR rule:** Grade >= {config.REFERABLE_MIN_GRADE} "
                "(Moderate NPDR or worse)\n"
            )
        st.markdown(f"{model_details}- **SQLite database:** `{db_path.name}`")

with col2:
    with st.container(border=True):
        st.subheader("Intended use & limitations")
        st.info(
            config.CLINICAL_DISCLAIMER,
            title="Screening decision support",
            icon=":material/health_and_safety:",
        )
        st.warning(
            config.APTOS_DOMAIN_DISCLAIMER,
            title="Dataset & camera domain-shift warning",
            icon=":material/warning:",
        )
        st.warning(
            "This prototype's local SQLite database does not provide encryption, "
            "user authentication, managed backups, or a full audit log. Use fictional "
            "records for demonstrations; do not enter identifiable patient data until "
            "approved privacy and security controls are in place.",
            title="Privacy and governance gap",
            icon=":material/lock:",
        )

st.space("small")

with st.container(border=True):
    st.subheader("Held-out test evaluation report")
    if not config.EVAL_REPORT_PATH.is_file():
        st.info(
            f"No evaluation report found at `{config.EVAL_REPORT_PATH.name}` yet. "
            "Run `python -m models.train` (or copy Colab GPU outputs into `saved_models/`) "
            "to populate real held-out test metrics here.",
            title="No evaluation report present",
            icon=":material/analytics:",
        )
    else:
        report = json.loads(config.EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        ref = report.get("referable_dr", {})
        cal = report.get("calibration", {})
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Referable DR Sensitivity", f"{ref.get('sensitivity', 0):.1%}")
        with m2:
            st.metric("Referable DR Specificity", f"{ref.get('specificity', 0):.1%}")
        with m3:
            st.metric("Quadratic Weighted Kappa", f"{report.get('quadratic_weighted_kappa', 0):.3f}")
        with m4:
            st.metric("Calibrated ECE", f"{cal.get('ece_after', 0):.3f}")

        per_class = report.get("per_class", {})
        if per_class:
            rows = [
                {"grade": int(k), **v}
                for k, v in sorted(per_class.items(), key=lambda kv: int(kv[0]))
            ]
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                alt="Per-class precision, sensitivity, F1 score, support, and ROC-AUC on test set",
            )

binary_report_path = config.BINARY_EVAL_REPORT_PATH
if binary_report_path.is_file():
    binary_report = json.loads(binary_report_path.read_text(encoding="utf-8"))
    binary_metrics = binary_report.get("dr_vs_no_dr", {})
    st.space("small")
    with st.container(border=True):
        st.subheader("Binary DR vs No DR evaluation")
        st.caption(
            "Separate binary experiment; it does not activate the five-grade screening model."
        )
        st.warning(
            binary_report.get(
                "evaluation_note",
                "Binary classification results are for research/class-project demonstration only.",
            ),
            icon=":material/warning:",
        )
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.metric("Accuracy", f"{binary_report.get('accuracy', 0):.1%}")
        with b2:
            st.metric("DR sensitivity", f"{binary_metrics.get('sensitivity', 0):.1%}")
        with b3:
            st.metric("No DR specificity", f"{binary_metrics.get('specificity', 0):.1%}")
        with b4:
            auc = binary_metrics.get("roc_auc")
            st.metric("DR ROC-AUC", f"{auc:.3f}" if auc is not None else "N/A")

        b5, b6, b7 = st.columns(3)
        with b5:
            st.metric("Balanced accuracy", f"{binary_report.get('balanced_accuracy', 0):.1%}")
        with b6:
            st.metric("Macro F1", f"{binary_report.get('macro_f1', 0):.1%}")
        with b7:
            ece = binary_report.get("calibration", {}).get("ece_after")
            st.metric("Calibrated ECE", f"{ece:.3f}" if ece is not None else "N/A")

        dataset_info = binary_report.get("dataset_info", {})
        st.caption(
            f"Held-out image-level split: {dataset_info.get('test_count', 'N/A')} test images "
            f"out of {dataset_info.get('valid_images', 'N/A')} usable images. "
            "No patient IDs were available for patient-level separation."
        )
        if dataset_info.get("limitation"):
            st.warning(
                dataset_info["limitation"],
                title="Dataset limitation",
            )

        matrix = binary_report.get("confusion_matrix")
        if matrix:
            st.dataframe(
                pd.DataFrame(
                    matrix,
                    index=["True No DR", "True DR"],
                    columns=["Predicted No DR", "Predicted DR"],
                ),
                width="stretch",
                alt="Held-out binary test confusion matrix",
            )
        report_download_col, _ = st.columns([1, 2])
        with report_download_col:
            st.download_button(
                "Download full evaluation report (JSON)",
                data=json.dumps(binary_report, indent=2),
                file_name="binary_evaluation_report.json",
                mime="application/json",
            )

        plot_paths = (
            (
                config.BINARY_SAVED_MODELS_DIR / "confusion_matrix.png",
                "Held-out binary test confusion matrix plot",
                "Confusion matrix",
            ),
            (
                config.BINARY_SAVED_MODELS_DIR / "roc_curves.png",
                "Held-out ROC curve comparing DR sensitivity with false-positive rate",
                "ROC curve",
            ),
            (
                config.BINARY_SAVED_MODELS_DIR / "reliability_curve.png",
                "Held-out reliability curve before and after temperature scaling",
                "Reliability curve",
            ),
        )
        available_plots = [plot for plot in plot_paths if plot[0].is_file()]
        if available_plots:
            st.subheader("Evaluation plots")
            for path, alt_text, caption in available_plots:
                st.image(path, alt=alt_text, caption=caption, width="stretch")

st.space("small")
with st.container(border=True):
    st.subheader("Project background and objective")
    st.markdown(
        "Diabetic retinopathy can threaten vision, while specialist access may be "
        "limited in rural communities. **DrishtiAI** is a B.Tech research prototype "
        "exploring how supervised learning and visual explanations could support "
        "retinal-image review. It is not a deployed healthcare service."
    )
    st.markdown(
        "**Research objective:** train CNNs on labeled fundus datasets, measure "
        "held-out performance, inspect class-specific Grad-CAM maps, and keep "
        "recapture, uncertainty, and clinician review visible in the workflow."
    )

with st.container(border=True):
    st.subheader("Architecture and explainability")
    st.markdown(
        "- **Backbones:** EfficientNet-B0 by default; ResNet50 is available as an alternative.\n"
        "- **Training:** transfer learning with a classifier-head stage, optional fine-tuning, "
        "validation-based calibration, checkpoint saving, and held-out evaluation.\n"
        "- **Preprocessing:** RGB decoding, optional black-border crop and Ben Graham "
        "local-contrast enhancement, consistent resize and ImageNet normalization.\n"
        "- **Grad-CAM:** gradients for a chosen class are spatially averaged to weight "
        "the final convolutional feature maps; ReLU and normalization produce a "
        "class-specific overlay.\n"
        "- **Interpretation:** Grad-CAM shows influential regions, not a lesion detector "
        "or proof of disease."
    )
    st.page_link(
        "app_pages/training.py",
        label="Open model training",
        icon=":material/model_training:",
    )
    st.page_link(
        "app_pages/evaluation.py",
        label="Open model evaluation",
        icon=":material/assessment:",
    )

with st.container(border=True):
    st.subheader("Ethics, limitations, and roadmap")
    st.markdown(
        "- Obtain organization-approved informed consent and local language review before field use.\n"
        "- Use pseudonymous IDs and collect only necessary data; uploaded images are session-only.\n"
        "- A failed quality gate requires recapture; an uncertain result requires clinician assessment.\n"
        "- The local database is not encrypted or authenticated, and the audit log is not tamper-proof.\n"
        "- Current binary labels do not contain five DR grades, and the available dataset has no patient IDs.\n"
        "- Future research needs patient-level splits, external validation on rural devices and populations, "
        "subgroup audits where appropriate metadata is consented and available, and formal privacy/security review."
    )
    st.warning(
        "The binary checkpoint supports only a separate research demonstration. "
        "The five-grade screening workflow remains unavailable until a compatible "
        "five-grade model is trained and locally present.",
        title="Current research boundary",
    )
