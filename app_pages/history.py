"""Pseudonymous screening history, review tracking, and local audit trail."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from database.db import (
    delete_screening_record,
    list_audit_history,
    list_screening_history,
    update_screening_review_status,
)

db_path = Path(st.session_state.get("active_db_path", str(config.DB_PATH)))
st.caption("Local screening history and follow-up review markers.")
st.warning(
    "This local app has no user authentication or role-based access control. "
    "Deletion confirmation is not proof of authorization; restrict access to this computer.",
    title="Local operator controls only",
    icon=":material/lock:",
)

history = list_screening_history(db_path=db_path)
if not history:
    st.info(
        "No screening records are stored in the local database.",
        title="History is empty",
        icon=":material/history:",
    )
else:
    history_df = pd.DataFrame(history)
    history_df["is_demo_result"] = history_df["is_demo_result"].map(
        {0: "Local record", 1: "SAMPLE/DEMO DATA"}
    )
    display_columns = [
        "screening_code",
        "patient_code",
        "created_at",
        "screening_tier",
        "referral_decision",
        "image_quality_status",
        "model_version",
        "human_review_status",
        "is_demo_result",
    ]
    st.dataframe(
        history_df[display_columns],
        width="stretch",
        hide_index=True,
        alt="Pseudonymous screening records with quality, model, and review status",
    )

    with st.container(border=True):
        st.subheader("Update clinician review marker")
        st.caption(
            "Marking a record reviewed is an administrative marker, not a medical sign-off or verified identity."
        )
        labels = {
            int(row["screening_id"]): (
                f"{row['screening_code']} · {row['screening_tier']} "
                f"({row['human_review_status']})"
            )
            for row in history
        }
        with st.form("screening_review_form"):
            selected_screening = st.selectbox(
                "Screening record",
                options=list(labels),
                format_func=lambda record_id: labels[record_id],
            )
            review_status = st.selectbox(
                "Review status",
                options=config.HUMAN_REVIEW_STATUSES,
                index=config.HUMAN_REVIEW_STATUSES.index("Reviewed"),
            )
            reviewer_code = st.text_input(
                "Local reviewer code",
                value="local_operator",
                max_chars=64,
                help="Do not enter patient data; the app does not authenticate this value.",
            )
            update_review = st.form_submit_button(
                "Save review status",
                type="primary",
            )
        if update_review:
            try:
                updated = update_screening_review_status(
                    screening_id=int(selected_screening),
                    status=review_status,
                    actor=reviewer_code,
                    db_path=db_path,
                )
            except ValueError as exc:
                st.error(str(exc), title="Unable to update review status")
            else:
                st.success(
                    f"{updated['screening_code']} review status is now "
                    f"{updated['human_review_status']}.",
                    title="Review marker saved",
                )

    with st.expander("Delete a screening record", icon=":material/delete:"):
        st.warning(
            "This permanently deletes the selected screening and linked referral. "
            "The audit event remains. There is no authentication or recovery function.",
            title="Permanent local deletion",
        )
        with st.form("screening_delete_form"):
            delete_id = st.selectbox(
                "Record to delete",
                options=list(labels),
                format_func=lambda record_id: labels[record_id],
            )
            confirmation_text = st.text_input(
                "Type DELETE to confirm",
                max_chars=6,
            )
            delete_confirmation = st.form_submit_button(
                "Delete screening record",
                type="primary",
            )
        if delete_confirmation:
            if confirmation_text != "DELETE":
                st.error(
                    "Type DELETE exactly to confirm record removal.",
                    title="Confirmation required",
                )
            else:
                try:
                    deleted_code = delete_screening_record(
                        int(delete_id),
                        db_path=db_path,
                    )
                except ValueError as exc:
                    st.error(str(exc), title="Unable to delete record")
                else:
                    st.success(
                        f"Deleted {deleted_code} and its linked referral.",
                        title="Screening record deleted",
                    )
                    st.rerun()

st.space("small")
with st.expander("Recent audit events", icon=":material/history:"):
    audit_rows = list_audit_history(db_path=db_path)
    if audit_rows:
        for row in audit_rows:
            row["details"] = json.loads(row.pop("details_json"))
        st.dataframe(
            pd.DataFrame(audit_rows),
            width="stretch",
            hide_index=True,
            alt="Recent local audit events for patient, screening, review, and referral actions",
        )
    else:
        st.caption("No audit events have been recorded.")

st.caption(
    "Uploaded fundus images are not stored in history. Patient registration may contain "
    "identifiers if entered; use fictional or pseudonymous data for this prototype."
)
