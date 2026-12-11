"""Consent-gated screening intake and clinician-directed referral follow-up."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

import config
from database.db import (
    create_screening_intake,
    list_patients,
    list_referrals,
    update_referral_status,
)
from models.explainability import generate_gradcam_overlays
from models.predict import get_cached_model, predict_image
from models.screening_workflow import combine_bilateral_results
from models.case_report import build_five_grade_screening_report_pdf
from models.preprocessing import load_rgb_image
from utils.image_quality import (
    SUPPORTED_EYE_IMAGE_EXTENSIONS,
    inspect_eye_image_upload,
    inspect_fundus_upload,
)

db_path = Path(st.session_state.get("active_db_path", str(config.DB_PATH)))
patients = list_patients(db_path=db_path)

st.caption("Record a screening intake and clinician-directed follow-up offline.")

if config.is_demo_mode() and config.has_binary_model():
    st.warning(
        "The binary DR vs No DR model is trained and available for evaluation, but it is "
        "not integrated into screening. This workflow records every intake as "
        "`No AI result` and does not produce a prediction.",
        title="Binary model trained — predictions disabled",
        icon=":material/analytics:",
    )
elif config.is_demo_mode():
    st.warning(
        "No model is configured for screening predictions. This workflow records every intake as "
        "`No AI result` and does not produce a prediction.",
        title="AI screening unavailable",
        icon=":material/science:",
    )
else:
    st.info(
        "A model checkpoint file is present. This page verifies that it is a "
        "compatible five-grade model before running research inference. "
        "A qualified clinician must review any model output; referrals are never automatic.",
        title="Check model compatibility before inference",
        icon=":material/analytics:",
    )

st.info(
    "Uploaded images are checked in memory only. They are not written to the "
    "project, database, or uploads folder.",
    title="Session-only image handling",
    icon=":material/lock:",
)
st.caption(
    "To try the upload flow, use the clearly labeled synthetic illustrations in "
    "`data/demo_images`. They are not real retinal photos or AI training data."
)

with st.container(border=True):
    st.subheader("Preview a downloaded eye image")
    st.caption(
        "Upload a JPG/JPEG, PNG, WebP, BMP, or TIFF image up to 10 MB. "
        "This preview does not identify whether the file contains an eye or assess disease."
    )
    preview_upload = st.file_uploader(
        "Choose an eye image (preview only)",
        type=list(SUPPORTED_EYE_IMAGE_EXTENSIONS),
        max_upload_size=10,
        help="The image is decoded in memory and is not saved to the project or database.",
        key="general_eye_image_preview",
    )
    if preview_upload is not None:
        try:
            preview_check = inspect_eye_image_upload(preview_upload.getvalue())
        except ValueError as exc:
            st.error(str(exc), title="Unable to preview image")
        else:
            preview_col, details_col = st.columns(2)
            with preview_col:
                st.image(
                    preview_check["preview_png"],
                    alt="Temporary eye image preview; not analyzed by AI",
                )
            with details_col:
                st.metric(
                    "Image dimensions",
                    f"{preview_check['width']} x {preview_check['height']}",
                )
                st.caption(f"Detected file format: {preview_check['format']}")
                for warning in preview_check["warnings"]:
                    st.warning(warning, title="Basic file check")
                if not preview_check["warnings"]:
                    st.caption("Readable image file; no basic upload flags.")
            st.info(
                "Preview only: this does not verify that the image is an eye photo, "
                "detect a condition, or provide a diagnosis. The upload is not retained."
            )

if not patients:
    st.info(
        "Register a patient before creating a screening intake.",
        title="No patients available",
        icon=":material/person_add:",
    )
else:
    patients_by_code = {str(patient["patient_code"]): patient for patient in patients}
    patient_codes = list(patients_by_code)

    with st.container(border=True):
        st.subheader("New screening intake")
        with st.form("screening_intake_form", clear_on_submit=True):
            patient_code = st.selectbox(
                "Select patient",
                options=patient_codes,
                format_func=lambda code: (
                    f"{code} · {patients_by_code[code]['full_name']} "
                    f"({patients_by_code[code]['village']})"
                ),
                help="Demo patient IDs begin with DEMO and represent fictional records.",
                key="screening_patient_code",
            )
            language_labels = {
                "English": "en",
                "Telugu": "te",
                "Hindi": "hi",
            }
            consent_language_label = st.selectbox(
                "Consent language",
                options=list(language_labels),
                key="screening_consent_language",
            )
            consent_given = st.checkbox(
                "I confirm that the patient has consented to this screening intake.",
                key="screening_consent",
            )
            fundus_images_confirmed = st.checkbox(
                "I confirm both images are retinal/fundus photos of the back of the eyes.",
                key="screening_fundus_confirmed",
            )

            left_col, right_col = st.columns(2)
            with left_col:
                left_image = st.file_uploader(
                    "Left-eye retinal/fundus image",
                    type=list(SUPPORTED_EYE_IMAGE_EXTENSIONS),
                    max_upload_size=10,
                    help=(
                        "JPG/JPEG, PNG, WebP, BMP, or TIFF up to 10 MB. "
                        "The upload is not saved to disk."
                    ),
                    key="screening_left_image",
                )
            with right_col:
                right_image = st.file_uploader(
                    "Right-eye retinal/fundus image",
                    type=list(SUPPORTED_EYE_IMAGE_EXTENSIONS),
                    max_upload_size=10,
                    help=(
                        "JPG/JPEG, PNG, WebP, BMP, or TIFF up to 10 MB. "
                        "The upload is not saved to disk."
                    ),
                    key="screening_right_image",
                )

            st.caption(
                "Basic upload checks confirm the file can be read and flag very small "
                "or nearly uniform images. They are not a validated clinical quality test."
            )
            st.markdown("**Optional clinician-directed referral**")
            clinician_referred = st.checkbox(
                "A qualified clinician has independently recommended a referral.",
                key="screening_clinician_referred",
            )
            referral_priority = st.selectbox(
                "Referral priority",
                options=config.REFERRAL_PRIORITIES,
                key="screening_referral_priority",
            )
            referral_reason = st.text_area(
                "Clinician's referral reason",
                placeholder="Required only when the clinician referral option is selected",
                key="screening_referral_reason",
            )
            referral_hospital = st.text_input(
                "Receiving clinic or hospital (optional)",
                key="screening_referral_hospital",
            )
            follow_up_date = st.date_input(
                "Follow-up date (optional)",
                value=None,
                format="YYYY-MM-DD",
                key="screening_follow_up_date",
            )
            submitted = st.form_submit_button(
                "Record screening intake",
                type="primary",
                width="stretch",
                key="screening_submit",
            )

        if submitted:
            if not consent_given:
                st.error(
                    "Obtain and confirm patient consent before recording this intake.",
                    title="Consent required",
                )
            elif not fundus_images_confirmed:
                st.error(
                    "Only retinal/fundus photos belong in a diabetic-retinopathy "
                    "screening record. Use the preview-only uploader for other eye images.",
                    title="Retinal images required",
                )
            elif left_image is None or right_image is None:
                st.error(
                    "Upload both left-eye and right-eye images before continuing.",
                    title="Both images are required",
                )
            else:
                try:
                    left_bytes = left_image.getvalue()
                    right_bytes = right_image.getvalue()
                    left_check = inspect_fundus_upload(left_bytes)
                    right_check = inspect_fundus_upload(right_bytes)
                    patient_id = int(patients_by_code[patient_code]["id"])
                    screening_data = {
                        "left_eye_grade": None,
                        "right_eye_grade": None,
                        "overall_grade": None,
                        "referable_prob": None,
                        "referral_decision": "No AI result",
                        "screening_tier": "No AI result",
                        "image_quality_status": "Not assessed",
                        "model_version": "",
                        "human_review_status": "Not reviewed",
                    }
                    left_result = None
                    right_result = None
                    left_gradcam = None
                    right_gradcam = None
                    model_meta = None
                    if not config.is_demo_mode():
                        model, model_meta = get_cached_model()
                        if int(model_meta.get("num_classes", 0)) != config.NUM_CLASSES:
                            raise ValueError(
                                "Screening requires a five-grade model checkpoint. "
                                "The separate binary model cannot be used for severity or referral."
                            )
                        with Image.open(BytesIO(left_bytes)) as left_pil:
                            left_rgb = load_rgb_image(ImageOps.exif_transpose(left_pil))
                        with Image.open(BytesIO(right_bytes)) as right_pil:
                            right_rgb = load_rgb_image(ImageOps.exif_transpose(right_pil))
                        left_result = predict_image(
                            left_rgb,
                            model=model,
                            meta=model_meta,
                            run_quality_gate=True,
                        )
                        right_result = predict_image(
                            right_rgb,
                            model=model,
                            meta=model_meta,
                            run_quality_gate=True,
                        )
                        bilateral_result = combine_bilateral_results(
                            left_result,
                            right_result,
                        )
                        screening_data.update(
                            {
                                "left_eye_grade": left_result["grade"],
                                "right_eye_grade": right_result["grade"],
                                "overall_grade": bilateral_result["overall_grade"],
                                "referable_prob": bilateral_result["referable_prob"],
                                "referral_decision": bilateral_result["referral_decision"],
                                "screening_tier": bilateral_result["screening_tier"],
                                "image_quality_status": bilateral_result[
                                    "image_quality_status"
                                ],
                                "model_version": str(
                                    model_meta.get("model_version", "unversioned checkpoint")
                                ),
                                "human_review_status": bilateral_result[
                                    "human_review_status"
                                ],
                            }
                        )
                        for eye_rgb, eye_result, target_name in (
                            (left_rgb, left_result, "left"),
                            (right_rgb, right_result, "right"),
                        ):
                            if eye_result["grade"] is not None:
                                heatmaps = generate_gradcam_overlays(
                                    eye_rgb,
                                    model,
                                    model_meta,
                                    class_indices=[int(eye_result["grade"])],
                                )
                                if target_name == "left":
                                    left_gradcam = heatmaps[int(eye_result["grade"])]
                                else:
                                    right_gradcam = heatmaps[int(eye_result["grade"])]

                    result = create_screening_intake(
                        patient_id=patient_id,
                        consent_given=consent_given,
                        consent_language=language_labels[consent_language_label],
                        referral_priority=(
                            referral_priority if clinician_referred else None
                        ),
                        referral_reason=referral_reason,
                        referral_hospital=referral_hospital,
                        follow_up_date=follow_up_date,
                        **screening_data,
                        db_path=db_path,
                    )
                except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                    st.error(str(exc), title="Unable to record intake")
                else:
                    if left_result is None or right_result is None:
                        st.success(
                            f"Recorded `{result['screening_code']}` for "
                            f"{result['full_name']}. AI result: **No AI result**.",
                            title="Screening intake recorded",
                            icon=":material/check_circle:",
                        )
                    else:
                        st.success(
                            f"Recorded `{result['screening_code']}`. Screening tier: "
                            f"**{screening_data['screening_tier']}**. Clinician review: "
                            f"**Pending**.",
                            title="Screening record saved",
                            icon=":material/check_circle:",
                        )
                        st.warning(
                            bilateral_result["recommendation"],
                            title="Research-model recommendation",
                            icon=":material/health_and_safety:",
                        )
                    if result["is_demo_patient"]:
                        st.info(
                            "This intake is linked to a fictional sample patient.",
                            title="SAMPLE / DEMO RECORD",
                        )
                    if result["referral_id"] is not None:
                        st.info(
                            "A pending referral was recorded from the clinician's "
                            "decision—not from an AI result.",
                            title="Clinician-directed referral recorded",
                        )

                    check_col1, check_col2 = st.columns(2)
                    for column, eye_name, image_bytes, check, eye_result, gradcam in (
                        (
                            check_col1,
                            "Left eye",
                            left_bytes,
                            left_check,
                            left_result,
                            left_gradcam,
                        ),
                        (
                            check_col2,
                            "Right eye",
                            right_bytes,
                            right_check,
                            right_result,
                            right_gradcam,
                        ),
                    ):
                        with column:
                            st.image(
                                check["preview_png"],
                                alt=f"Temporary {eye_name.lower()} fundus image preview",
                            )
                            st.caption(
                                f"{eye_name}: {check['format']}, "
                                f"{check['width']} x {check['height']} pixels"
                            )
                            for warning in check["warnings"]:
                                st.warning(warning, title=f"{eye_name} upload check")
                            if not check["warnings"]:
                                st.caption("Readable image file; no basic upload flags.")
                            if eye_result is not None:
                                if eye_result["grade"] is None:
                                    st.warning(
                                        eye_result["reason"],
                                        title=f"{eye_name} quality gate",
                                    )
                                else:
                                    st.metric(
                                        f"{eye_name} model grade",
                                        eye_result["grade_name"],
                                    )
                                    st.metric(
                                        f"{eye_name} referable probability",
                                        f"{eye_result['referable_prob']:.1%}",
                                    )
                                    if gradcam is not None:
                                        st.image(
                                            gradcam,
                                            alt=(
                                                f"Grad-CAM for the predicted "
                                                f"{eye_result['grade_name']} class in the {eye_name.lower()}"
                                            ),
                                            caption=(
                                                "Grad-CAM highlights influential image regions; "
                                                "it is not a lesion map."
                                            ),
                                        )
                                    st.dataframe(
                                        pd.DataFrame(
                                            [
                                                {
                                                    "DR grade": grade,
                                                    "Model probability": probability,
                                                }
                                                for grade, probability in eye_result[
                                                    "probabilities"
                                                ].items()
                                            ]
                                        ),
                                        hide_index=True,
                                        alt=f"Five-grade model probabilities for {eye_name.lower()}",
                                    )
                    st.caption(
                        "These checks do not confirm retinal image quality or provide "
                        "a diagnosis. Images remain in this session only."
                    )
                    if left_result is not None and right_result is not None:
                        report_pdf = build_five_grade_screening_report_pdf(
                            screening_code=result["screening_code"],
                            screening_tier=screening_data["screening_tier"],
                            left_result=left_result,
                            right_result=right_result,
                            left_preview_png=left_check["preview_png"],
                            right_preview_png=right_check["preview_png"],
                            left_gradcam_png=left_gradcam,
                            right_gradcam_png=right_gradcam,
                            model_version=screening_data["model_version"],
                            human_review_status=screening_data["human_review_status"],
                        )
                        st.download_button(
                            "Download screening report (PDF)",
                            data=report_pdf,
                            file_name=f"{result['screening_code']}_research_report.pdf",
                            mime="application/pdf",
                            type="primary",
                        )

    st.space("small")

with st.container(border=True):
    st.subheader("Referral follow-up")
    referrals = list_referrals(db_path=db_path)
    if not referrals:
        st.caption("No referrals are recorded in the local database.")
    else:
        referral_labels = {
            int(referral["referral_id"]): (
                f"{referral['screening_code']} · {referral['full_name']} "
                f"({referral['status']})"
            )
            for referral in referrals
        }
        with st.form("referral_status_form"):
            selected_referral_id = st.selectbox(
                "Select referral",
                options=list(referral_labels),
                format_func=lambda referral_id: referral_labels[referral_id],
                key="referral_status_id",
            )
            new_status = st.selectbox(
                "Updated follow-up status",
                options=config.REFERRAL_STATUSES,
                key="referral_new_status",
            )
            status_submitted = st.form_submit_button(
                "Update referral status",
                type="primary",
                key="referral_status_submit",
            )

        if status_submitted:
            try:
                updated = update_referral_status(
                    referral_id=int(selected_referral_id),
                    status=new_status,
                    db_path=db_path,
                )
            except ValueError as exc:
                st.error(str(exc), title="Unable to update referral")
            else:
                st.success(
                    f"{updated['screening_code']} is now marked {updated['status']}.",
                    title="Referral updated",
                )
                referrals = list_referrals(db_path=db_path)

        referral_df = pd.DataFrame(referrals)
        referral_df["data_source"] = referral_df.apply(
            lambda row: (
                "SAMPLE/DEMO DATA"
                if int(row["is_demo_result"]) == 1
                or str(row["patient_code"]).startswith("DEMO-")
                else "Local record"
            ),
            axis=1,
        )
        st.dataframe(
            referral_df[
                [
                    "screening_code",
                    "patient_code",
                    "full_name",
                    "village",
                    "priority",
                    "status",
                    "follow_up_date",
                    "data_source",
                ]
            ],
            width="stretch",
            hide_index=True,
            alt="Referral status and follow-up dates for registered patients",
        )
        st.caption(
            "Referral decisions in this page are entered by a clinician; no AI result "
            "is used to create or update them."
        )
