"""Patient registration and local directory page."""

from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

import config
from database.db import create_patient, list_patients

db_path = Path(st.session_state.get("active_db_path", str(config.DB_PATH)))

st.caption("Register camp patients offline into the local SQLite database.")

with st.container(border=True):
    st.subheader("Register new patient")
    use_pseudonym = st.checkbox(
        "Use a pseudonymous participant ID (recommended)",
        value=True,
        key="reg_use_pseudonym",
        help="Stores no name, phone number, or health notes; required fields use neutral values.",
    )
    if use_pseudonym:
        participant_code = st.session_state.setdefault(
            "reg_pseudonymous_code",
            f"DR-{uuid4().hex[:10].upper()}",
        )
        st.caption(
            "Only the participant ID, camp ID, and required neutral defaults are saved. "
            "Keep the participant ID-to-identity key outside this app, if one is needed."
        )
        st.code(participant_code)
        with st.form("patient_registration_form", clear_on_submit=True):
            camp_id = st.text_input(
                "Camp ID",
                value="CAMP-01",
                key="reg_camp_id_pseudonymous",
            )
            submitted = st.form_submit_button(
                "Save pseudonymous record",
                type="primary",
                width="stretch",
                key="reg_submit",
            )
        full_name = participant_code
        age = 0
        gender = "Other"
        phone = ""
        village = "Not recorded"
        diabetes_type = "Unknown"
        diabetes_years = 0.0
        has_hypertension = False
        notes = ""
    else:
        st.warning(
            "Identifiable details are stored locally in an unencrypted database. "
            "Use this option only when authorized and necessary.",
            title="Identifiable data",
        )
        with st.form("patient_registration_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            with col1:
                full_name = st.text_input(
                    "Patient full name",
                    placeholder="e.g., Ramesh Kumar",
                    key="reg_full_name",
                )
                age = st.number_input(
                    "Age (years)",
                    min_value=0,
                    max_value=120,
                    value=45,
                    step=1,
                    key="reg_age",
                )
                gender = st.selectbox(
                    "Gender",
                    options=["Female", "Male", "Other"],
                    key="reg_gender",
                )
                phone = st.text_input(
                    "Phone number (optional)",
                    placeholder="10-digit mobile",
                    key="reg_phone",
                )
            with col2:
                village = st.text_input(
                    "Village / locality",
                    placeholder="e.g., Narsapur",
                    key="reg_village",
                )
                camp_id = st.text_input(
                    "Camp ID",
                    value="CAMP-01",
                    key="reg_camp_id",
                )
                diabetes_type = st.selectbox(
                    "Diabetes type",
                    options=["Type 2", "Type 1", "Gestational", "Unknown"],
                    key="reg_diabetes_type",
                )
                diabetes_years = st.number_input(
                    "Years with diabetes",
                    min_value=0.0,
                    max_value=80.0,
                    value=2.0,
                    step=0.5,
                    key="reg_diabetes_years",
                )

            has_hypertension = st.checkbox(
                "History of hypertension (high blood pressure)",
                key="reg_hypertension",
            )
            notes = st.text_area(
                "Field notes (optional)",
                placeholder="Symptoms, blurred vision complaints, or camp observations",
                key="reg_notes",
            )
            submitted = st.form_submit_button(
                "Save patient record",
                type="primary",
                width="stretch",
                key="reg_submit",
            )

    if submitted:
        try:
            created = create_patient(
                full_name=full_name,
                age=int(age),
                gender=gender,
                village=village,
                phone=phone,
                camp_id=camp_id,
                diabetes_years=float(diabetes_years),
                diabetes_type=diabetes_type,
                has_hypertension=has_hypertension,
                notes=notes,
                db_path=db_path,
            )
            if use_pseudonym:
                st.session_state["reg_pseudonymous_code"] = (
                    f"DR-{uuid4().hex[:10].upper()}"
                )
            st.success(
                f"Registered {created['full_name']} with ID `{created['patient_code']}`.",
                title="Patient saved",
                icon=":material/check_circle:",
            )
        except ValueError as exc:
            st.error(str(exc), title="Validation error", icon=":material/error:")

st.space("small")

with st.container(border=True):
    st.subheader("Registered patients")
    search_query = st.text_input(
        "Search patients by name, ID, village, or phone",
        placeholder="Type to filter local records...",
        key="patient_search_query",
    )
    patients = list_patients(search=search_query, db_path=db_path)
    if not patients:
        st.info(
            "No matching patient records found in the local database.",
            title="No patients found",
            icon=":material/search_off:",
        )
    else:
        df_patients = pd.DataFrame(patients)[
            [
                "patient_code",
                "full_name",
                "age",
                "gender",
                "village",
                "camp_id",
                "diabetes_type",
                "diabetes_years",
                "created_at",
            ]
        ]
        st.dataframe(
            df_patients,
            width="stretch",
            hide_index=True,
            alt="Table of patients registered in the local SQLite database",
        )
