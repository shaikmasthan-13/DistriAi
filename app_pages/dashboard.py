"""Dashboard page displaying real SQLite screening and registration metrics."""

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from database.db import (
    get_dashboard_metrics,
    get_recent_screenings,
    get_referral_status_summary,
    get_screening_activity,
    get_screening_grade_distribution,
    get_village_summary,
)
from database.seed_demo import clear_demo_data, seed_demo_data

db_path = Path(st.session_state.get("active_db_path", str(config.DB_PATH)))

st.caption("Camp activity at a glance · Local database")

metrics = get_dashboard_metrics(db_path=db_path)

if config.is_demo_mode():
    if config.has_binary_model():
        ai_status = (
            "A binary DR vs No DR model is trained for evaluation only; screening "
            "predictions remain disabled."
        )
    else:
        ai_status = "No model is configured for screening predictions; AI predictions are disabled."
else:
    ai_status = (
        "A model checkpoint file is present. Screening checks whether it is a "
        "compatible five-grade model before enabling research inference; referrals "
        "remain clinician-directed."
    )

if metrics["demo_patients"] > 0 or metrics["demo_screenings"] > 0:
    demo_status = (
        f" This database also contains {metrics['demo_patients']} fictional patients "
        f"and {metrics['demo_screenings']} sample screenings—not real outcomes."
    )
else:
    demo_status = ""

st.warning(
    f"{ai_status}{demo_status}",
    title="Prototype status",
    icon=":material/science:",
)

with st.container(border=True):
    st.subheader("Start here: model demo")
    st.markdown(
        "For a short presentation, show the model first, then explain how it was "
        "evaluated. The available checkpoint is **EfficientNet-B0 for binary DR vs "
        "No DR**; it does not predict severity grades."
    )
    demo_col, evaluation_col, training_col = st.columns(3)
    with demo_col:
        st.markdown("**1. Analyze an image**")
        st.caption("Upload an authorized retinal photo; inspect quality checks, scores, and Grad-CAM.")
        st.page_link(
            "app_pages/model_demo.py",
            label="Open model demo",
            icon=":material/play_circle:",
            width="stretch",
        )
    with evaluation_col:
        st.markdown("**2. Explain the results**")
        st.caption("Review the actual held-out test metrics, class counts, and limitations.")
        st.page_link(
            "app_pages/evaluation.py",
            label="Open evaluation",
            icon=":material/assessment:",
            width="stretch",
        )
    with training_col:
        st.markdown("**3. Show the workflow**")
        st.caption("Screening intake and referral follow-up are separate from binary model predictions.")
        st.page_link(
            "app_pages/screening.py",
            label="Open screening workflow",
            icon=":material/visibility:",
            width="stretch",
        )

with st.container(horizontal=True, vertical_alignment="center"):
    st.page_link(
        "app_pages/patient_registration.py",
        label="Register a patient",
        icon=":material/person_add:",
    )
    st.page_link(
        "app_pages/screening.py",
        label="Start a screening intake",
        icon=":material/visibility:",
    )

patient_col, screening_col, referable_col, pending_col = st.columns(4, gap="small")
with patient_col:
    st.metric(
        "Patients",
        metrics["total_patients"],
        border=True,
        help="Patient records stored in this local camp database.",
    )
with screening_col:
    st.metric(
        "Screenings",
        metrics["total_screenings"],
        border=True,
        help="All recorded screenings, including entries without an AI grade.",
    )
with referable_col:
    st.metric(
        "Referable cases",
        metrics["referable_cases"],
        border=True,
        help="Screenings marked Refer or Unsure: refer.",
    )
with pending_col:
    st.metric(
        "Pending referrals",
        metrics["pending_referrals"],
        border=True,
        help="Referrals that have not yet been marked as seen or missed.",
    )

with st.container(border=True):
    st.subheader("Spatial operations lens", icon=":material/3d_rotation:")
    st.caption("Drag to rotate and hover to inspect the current camp volume.")

    spatial_labels = ["Patients", "Screenings", "Referable", "Pending"]
    spatial_x = [
        metrics["total_patients"],
        metrics["total_screenings"],
        metrics["referable_cases"],
        metrics["pending_referrals"],
    ]
    spatial_y = [
        metrics["total_screenings"],
        metrics["total_patients"],
        metrics["pending_referrals"],
        metrics["referable_cases"],
    ]
    spatial_z = [
        metrics["referable_cases"],
        metrics["pending_referrals"],
        metrics["total_patients"],
        metrics["total_screenings"],
    ]
    spatial_sizes = [
        max(14, value * 4)
        for value in (
            metrics["total_patients"],
            metrics["total_screenings"],
            metrics["referable_cases"],
            metrics["pending_referrals"],
        )
    ]

    spatial_figure = go.Figure(
        data=[
            go.Scatter3d(
                x=spatial_x,
                y=spatial_y,
                z=spatial_z,
                mode="markers+text",
                text=spatial_labels,
                textposition="top center",
                marker={
                    "size": spatial_sizes,
                    "color": ["#00E5FF", "#8C52CC", "#B68AF2", "#68F0FF"],
                    "colorscale": [
                        [0, "#00E5FF"],
                        [0.55, "#8C52CC"],
                        [1, "#3B0A6B"],
                    ],
                    "opacity": 0.92,
                    "line": {"width": 2, "color": "rgba(255,255,255,0.72)"},
                },
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Patient axis: %{x}<br>"
                    "Screening axis: %{y}<br>"
                    "Referral axis: %{z}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    spatial_figure.update_layout(
        height=430,
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        paper_bgcolor="rgba(9,33,55,0)",
        plot_bgcolor="rgba(9,33,55,0)",
        scene={
            "xaxis": {
                "title": "Volume",
                "color": "#D8EAF0",
                "gridcolor": "rgba(163,210,219,0.16)",
                "backgroundcolor": "rgba(9,33,55,0)",
            },
            "yaxis": {
                "title": "Activity",
                "color": "#D8EAF0",
                "gridcolor": "rgba(163,210,219,0.16)",
                "backgroundcolor": "rgba(9,33,55,0)",
            },
            "zaxis": {
                "title": "Referral",
                "color": "#D8EAF0",
                "gridcolor": "rgba(163,210,219,0.16)",
                "backgroundcolor": "rgba(9,33,55,0)",
            },
            "camera": {"eye": {"x": 1.35, "y": 1.35, "z": 0.95}},
            "aspectmode": "cube",
        },
        font={"color": "#D8EAF0"},
        showlegend=False,
    )
    st.plotly_chart(
        spatial_figure,
        width="stretch",
        config={
            "displayModeBar": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
    )

st.space("small")

grade_rows = get_screening_grade_distribution(db_path=db_path)
referral_rows = get_referral_status_summary(db_path=db_path)

with st.container(border=True):
    st.subheader("Recorded grades", icon=":material/monitor_heart:")
    st.caption(
        "Count of screenings by recorded outcome. Entries without an AI grade are shown separately."
    )
    if not grade_rows:
        st.info("Screening outcome charts will appear after the first screening.")
    else:
        grade_data = []
        for row in grade_rows:
            grade = row["overall_grade"]
            label = (
                f"{int(grade)} · {config.DR_CLASSES[int(grade)].replace(' NPDR', '')}"
                if grade is not None
                else "No AI result"
            )
            grade_data.append(
                {"grade": label, "screenings": int(row["screening_count"])}
            )
        grade_data.sort(
            key=lambda item: (
                item["grade"] == "No AI result",
                item["grade"],
            )
        )
        leading_grade = max(grade_data, key=lambda item: item["screenings"])
        max_grade_count = max(item["screenings"] for item in grade_data)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": pd.DataFrame(grade_data)},
                "grid": {
                    "left": 16,
                    "right": 52,
                    "top": 12,
                    "bottom": 28,
                    "containLabel": True,
                },
                "xAxis": {
                    "type": "value",
                    "min": 0,
                    "max": max_grade_count + max(2, int(max_grade_count * 0.25)),
                    "minInterval": 1,
                    "axisLine": {"show": False},
                    "splitLine": {"lineStyle": {"color": "#E2E8F0"}},
                },
                "yAxis": {
                    "type": "category",
                    "inverse": True,
                    "axisTick": {"show": False},
                    "axisLine": {"show": False},
                    "axisLabel": {"color": "#475569", "fontSize": 13},
                },
                "series": [
                    {
                        "type": "bar",
                        "barMaxWidth": 28,
                        "encode": {"x": "screenings", "y": "grade"},
                        "label": {
                            "show": True,
                            "position": "right",
                            "color": "#334155",
                            "fontSize": 13,
                            "fontWeight": 600,
                        },
                    }
                ],
            },
            height=330,
            alt=(
                f"{leading_grade['grade']} is the most frequent recorded outcome "
                f"with {leading_grade['screenings']} screenings."
            ),
        )

with st.container(border=True):
    st.subheader("Referral follow-up", icon=":material/event_available:")
    st.caption("Status of clinician-directed referrals in the local camp database.")
    st.metric(
        "Referral seen rate",
        f"{metrics['referral_completion_rate']:.1f}%",
        help="Seen referrals as a share of all recorded referrals.",
    )
    if not referral_rows:
        st.info("Referral follow-up will appear after a referral is recorded.")
    else:
        referral_data = [
            {"status": row["status"], "referrals": int(row["referral_count"])}
            for row in referral_rows
        ]
        status_summary = ", ".join(
            f"{item['status']}: {item['referrals']}" for item in referral_data
        )
        max_referral_count = max(item["referrals"] for item in referral_data)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": pd.DataFrame(referral_data)},
                "grid": {
                    "left": 16,
                    "right": 52,
                    "top": 12,
                    "bottom": 28,
                    "containLabel": True,
                },
                "xAxis": {
                    "type": "value",
                    "min": 0,
                    "max": max_referral_count + max(2, int(max_referral_count * 0.25)),
                    "minInterval": 1,
                    "axisLine": {"show": False},
                    "splitLine": {"lineStyle": {"color": "#E2E8F0"}},
                },
                "yAxis": {
                    "type": "category",
                    "inverse": True,
                    "axisTick": {"show": False},
                    "axisLine": {"show": False},
                    "axisLabel": {"color": "#475569", "fontSize": 13},
                },
                "series": [
                    {
                        "type": "bar",
                        "barMaxWidth": 32,
                        "encode": {
                            "x": "referrals",
                            "y": "status",
                            "tooltip": ["status", "referrals"],
                        },
                        "label": {
                            "show": True,
                            "position": "right",
                            "color": "#334155",
                            "fontSize": 13,
                            "fontWeight": 600,
                        },
                    }
                ],
            },
            height=240,
            alt=f"Referral follow-up counts: {status_summary}.",
        )

st.space("small")

activity_col, village_col = st.columns(2)
with activity_col:
    with st.container(border=True):
        st.subheader("Screening activity", icon=":material/trending_up:")
        st.caption("Daily screening volume over the past 14 days.")
        activity = get_screening_activity(db_path=db_path)
        if not activity:
            st.info("Screening activity will appear after the first screening.")
        else:
            busiest_day = max(activity, key=lambda row: row["screenings"])
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": pd.DataFrame(activity)},
                    "xAxis": {"type": "time"},
                    "yAxis": {"type": "value", "minInterval": 1},
                    "series": [
                        {
                            "type": "line",
                            "smooth": True,
                            "showSymbol": True,
                            "encode": {
                                "x": "screening_date",
                                "y": "screenings",
                            },
                        }
                    ],
                },
                height=280,
                alt=(
                    "Daily screening activity over the last 14 days. "
                    f"Peak: {busiest_day['screenings']} screenings on "
                    f"{busiest_day['screening_date']}."
                ),
            )

with village_col:
    with st.container(border=True):
        st.subheader("Village coverage", icon=":material/location_on:")
        villages = get_village_summary(db_path=db_path)
        if not villages:
            st.info(
                "No patients are registered yet. Register a patient or load fictional "
                "sample data to see village coverage.",
                title="Database is empty",
                icon=":material/person_add:",
            )
            if st.button(
                "Load fictional sample data",
                type="primary",
                icon=":material/download:",
                key="btn_load_demo_empty",
            ):
                result = seed_demo_data(db_path=db_path)
                st.success(
                    f"Loaded SAMPLE/DEMO DATA: {result['patients_added']} patients, "
                    f"{result['screenings_added']} screenings, {result['referrals_added']} referrals.",
                    title="Sample data loaded",
                    icon=":material/check_circle:",
                )
                st.rerun()
        else:
            df_villages = pd.DataFrame(villages)
            highest_patient_count = max(
                row["patients_registered"] for row in villages
            )
            leading_villages = [
                row["village"]
                for row in villages
                if row["patients_registered"] == highest_patient_count
            ]
            village_alt = (
                f"{leading_villages[0]} has the highest patient coverage with "
                f"{highest_patient_count} registrations."
                if len(leading_villages) == 1
                else f"{', '.join(leading_villages)} are tied for highest patient "
                f"coverage with {highest_patient_count} registrations each."
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "dataset": {"source": df_villages},
                    "grid": {"left": 132, "right": 24, "top": 36, "bottom": 20},
                    "xAxis": {"type": "value", "minInterval": 1},
                    "yAxis": {"type": "category", "inverse": True},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Patients",
                            "encode": {
                                "x": "patients_registered",
                                "y": "village",
                            },
                        },
                        {
                            "type": "bar",
                            "name": "Screenings",
                            "encode": {
                                "x": "screenings_completed",
                                "y": "village",
                            },
                        },
                    ],
                },
                height=280,
                alt=village_alt,
            )
            with st.expander("View village counts", icon=":material/table_chart:"):
                st.dataframe(
                    df_villages,
                    width="stretch",
                    hide_index=True,
                    alt="Registered patients and completed screenings grouped by village",
                )

st.space("small")

with st.container(border=True):
    st.subheader("Recent screenings & referrals", icon=":material/receipt_long:")
    recent = get_recent_screenings(limit=20, db_path=db_path)
    if not recent:
        st.caption("No screening records in the local database yet.")
    else:
        df_recent = pd.DataFrame(recent)
        df_recent["grade_label"] = df_recent["overall_grade"].map(
            lambda g: config.DR_CLASSES.get(int(g), "—") if pd.notna(g) else "—"
        )
        df_recent["data_source"] = [
            "SAMPLE/DEMO DATA"
            if int(is_demo_result) == 1 or str(patient_code).startswith("DEMO-")
            else "Local Record"
            for is_demo_result, patient_code in zip(
                df_recent["is_demo_result"], df_recent["patient_code"]
            )
        ]
        display_cols = [
            "screening_code",
            "patient_code",
            "full_name",
            "village",
            "grade_label",
            "referral_decision",
            "referral_priority",
            "referral_status",
            "data_source",
            "created_at",
        ]
        st.dataframe(
            df_recent[display_cols],
            width="stretch",
            hide_index=True,
            alt="Recent diabetic retinopathy screenings and referral statuses from SQLite",
        )

if metrics["demo_patients"] > 0:
    with st.container(horizontal=True):
        if st.button(
            "Clear fictional sample data",
            icon=":material/delete:",
            key="btn_clear_demo",
        ):
            removed = clear_demo_data(db_path=db_path)
            st.info(
                f"Removed {removed} fictional sample patient records.",
                title="Sample data cleared",
                icon=":material/check_circle:",
            )
            st.rerun()
else:
    if st.button(
        "Load fictional sample data",
        icon=":material/dataset:",
        key="btn_load_demo_footer",
    ):
        result = seed_demo_data(db_path=db_path)
        st.success(
            f"Loaded SAMPLE/DEMO DATA: {result['patients_added']} patients, "
            f"{result['screenings_added']} screenings, {result['referrals_added']} referrals.",
            title="Sample data loaded",
            icon=":material/check_circle:",
        )
        st.rerun()

st.info(
    config.CLINICAL_DISCLAIMER,
    title="Clinical decision-support notice",
    icon=":material/health_and_safety:",
)
