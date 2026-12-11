"""Main Streamlit entrypoint for DrishtiAI."""

from pathlib import Path
import streamlit as st
from google.genai.errors import APIError

import config
from database.db import init_db
from utils.app_assistant import (
    HISTORY_KEY,
    MAX_QUESTION_LENGTH,
    get_gemini_api_key,
    generate_answer,
    sensitive_input_reason,
)

config.ensure_directories()

styles = config.STYLES_PATH.read_text(encoding="utf-8")
st.html(f"<style>{styles}</style>")

if "active_db_path" not in st.session_state:
    st.session_state.active_db_path = str(config.DB_PATH)

init_db(Path(st.session_state.active_db_path))

pages = [
    st.Page(
        "app_pages/dashboard.py",
        title="Dashboard",
        icon=":material/dashboard:",
        help=(
            "Camp screening overview with real-time counts from the local SQLite "
            "database and village-level patient summaries."
        ),
    ),
    st.Page(
        "app_pages/patient_registration.py",
        title="Patient registration",
        icon=":material/person_add:",
        help=(
            "Register pseudonymous patients by default, optionally enter authorized "
            "details, and search existing local records."
        ),
    ),
    st.Page(
        "app_pages/screening.py",
        title="Screening & referrals",
        icon=":material/visibility:",
        help=(
            "Record consented screening intake, check uploaded image files in memory, "
            "run the five-grade research model when a compatible checkpoint exists, "
            "and track clinician-directed follow-up."
        ),
    ),
    st.Page(
        "app_pages/model_demo.py",
        title="Model demo & explanation",
        icon=":material/psychology:",
        help=(
            "Run the separate binary research model on one fundus image, inspect "
            "technical quality checks and Grad-CAM, and download a non-diagnostic report."
        ),
    ),
    st.Page(
        "app_pages/training.py",
        title="Model training",
        icon=":material/model_training:",
        help=(
            "Configure and run actual binary or five-grade model training with "
            "checkpointing and real epoch/validation updates."
        ),
    ),
    st.Page(
        "app_pages/evaluation.py",
        title="Model evaluation",
        icon=":material/assessment:",
        help="Inspect actual saved held-out evaluation reports, plots, and dataset limitations.",
    ),
    st.Page(
        "app_pages/patterns.py",
        title="Dataset patterns",
        icon=":material/query_stats:",
        help=(
            "Explore real class counts, image dimensions, split counts, and sampled "
            "technical quality-check patterns from local dataset files."
        ),
    ),
    st.Page(
        "app_pages/history.py",
        title="Screening history",
        icon=":material/history:",
        help=(
            "Review pseudonymous local screening records, update clinician-review "
            "markers, delete a record, and inspect local audit events."
        ),
    ),
    st.Page(
        "app_pages/about.py",
        title="About / research",
        icon=":material/info:",
        help=(
            "Review project background, architecture, offline status, ethical "
            "limitations, and the research roadmap."
        ),
    ),
    st.Page(
        "app_pages/assistant.py",
        title="App assistant",
        icon=":material/support_agent:",
        help=(
            "Ask a Gemini-powered assistant about app navigation and research "
            "terms. Do not enter patient or other sensitive information."
        ),
    ),
]

page = st.navigation(pages, position="sidebar")


@st.dialog(
    "DrishtiAI Assistant",
    width=440,
    position="right",
    icon=":material/support_agent:",
)
def floating_assistant_dialog() -> None:
    st.caption("App navigation and research terminology help.")
    st.caption("Chat is sent to Google Gemini. Do not enter patient or clinical details.")
    try:
        api_key = get_gemini_api_key()
    except ValueError as exc:
        st.error(str(exc))
        api_key = None

    if not api_key:
        st.info("Configure a Gemini key in `.streamlit\\secrets.toml` to send questions.")

    messages = st.session_state.setdefault(HISTORY_KEY, [])
    history = st.empty()

    with st.form("floating_assistant_form", clear_on_submit=True):
        question = st.text_area(
            "Your question",
            key="floating_assistant_question",
            placeholder="Ask about this app",
            max_chars=MAX_QUESTION_LENGTH,
            height=90,
        )
        submitted = st.form_submit_button(
            "Send",
            type="primary",
            icon=":material/send:",
            disabled=not api_key,
            key="floating_assistant_submit",
        )

    if submitted:
        if not question.strip():
            st.warning("Enter a question before sending.")
        else:
            safety_reason = sensitive_input_reason(question)
            if safety_reason:
                st.warning(safety_reason, icon=":material/privacy_tip:")
            else:
                messages.append({"role": "user", "content": question})
                try:
                    with st.spinner("Looking that up..."):
                        answer = generate_answer(messages, api_key)
                    messages.append({"role": "assistant", "content": answer})
                except APIError:
                    st.error(
                        "Gemini API request failed. Check the key, model access, "
                        "quota, and internet connection, then retry."
                    )
                except RuntimeError as exc:
                    st.error(str(exc))

    with history.container(height=440, border=False, autoscroll=True):
        if messages:
            for message in messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        else:
            st.markdown(
                "Ask me how to use DrishtiAI or what a research term means."
            )


def render_floating_assistant() -> None:
    with st.container(key="floating_assistant"):
        if st.button(
            "Ask assistant",
            icon=":material/support_agent:",
            type="primary",
            key="floating_assistant_button",
        ):
            floating_assistant_dialog()

with st.sidebar:
    st.markdown(f"### {config.APP_NAME}")
    st.caption(config.APP_SUBTITLE)
    st.divider()
    if not config.is_demo_mode():
        st.badge(
            "Five-grade model available",
            color="green",
            icon=":material/analytics:",
        )
        st.caption("Research inference only; clinician review remains required.")
    elif config.has_binary_model():
        st.badge(
            "Binary model trained",
            color="blue",
            icon=":material/analytics:",
        )
        st.caption("Evaluation only; screening predictions are disabled.")
    elif config.is_demo_mode():
        st.badge(
            "Demo mode",
            color="orange",
            icon=":material/science:",
        )
        st.caption("No model is configured for screening predictions.")
    else:
        st.badge(
            "Demo mode",
            color="orange",
            icon=":material/science:",
        )
        st.caption("No model is configured for screening predictions.")

render_floating_assistant()

st.title(page.title, icon=page.icon)
page.run()
