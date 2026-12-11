"""Gemini-powered help for navigating DrishtiAI and understanding its terms."""

import streamlit as st
from google.genai.errors import APIError

from utils.app_assistant import (
    HISTORY_KEY,
    MAX_QUESTION_LENGTH,
    get_gemini_api_key,
    generate_answer,
    sensitive_input_reason,
)

st.caption("App navigation and research terminology help.")
st.warning(
    "Chat text is sent to Google Gemini to generate answers. Do not enter patient "
    "identifiers, clinical details, or other sensitive information. This assistant "
    "cannot diagnose, interpret patient results, or recommend treatment.",
    icon=":material/privacy_tip:",
)

try:
    api_key = get_gemini_api_key()
except ValueError as exc:
    st.error(str(exc))
    api_key = None

if not api_key:
    st.info(
        "Add a Gemini API key to enable chat. The rest of DrishtiAI continues to "
        "work without it.",
        icon=":material/key:",
    )
    with st.expander("Configure Gemini"):
        st.markdown(
            "Copy `.streamlit/secrets.toml.example` to "
            "`.streamlit/secrets.toml`, then replace the placeholder with your Gemini "
            "key. Alternatively, set the `GEMINI_API_KEY` environment variable."
        )
        st.code('[gemini]\napi_key = "YOUR_GEMINI_API_KEY"', language="toml")
        st.caption("Restart Streamlit after changing the environment variable.")

with st.expander("Go to an app page"):
    link_columns = st.columns(3)
    page_links = (
        ("app_pages/dashboard.py", "Dashboard", ":material/dashboard:"),
        ("app_pages/patient_registration.py", "Patient registration", ":material/person_add:"),
        ("app_pages/screening.py", "Screening & referrals", ":material/visibility:"),
        ("app_pages/model_demo.py", "Model demo & explanation", ":material/psychology:"),
        ("app_pages/training.py", "Model training", ":material/model_training:"),
        ("app_pages/evaluation.py", "Model evaluation", ":material/assessment:"),
        ("app_pages/patterns.py", "Dataset patterns", ":material/query_stats:"),
        ("app_pages/history.py", "Screening history", ":material/history:"),
        ("app_pages/about.py", "About / research", ":material/info:"),
    )
    for index, (page, label, icon) in enumerate(page_links):
        with link_columns[index % len(link_columns)]:
            st.page_link(page, label=label, icon=icon)

if HISTORY_KEY not in st.session_state:
    st.session_state[HISTORY_KEY] = []

if st.session_state[HISTORY_KEY]:
    if st.button("Clear conversation", icon=":material/delete_sweep:"):
        st.session_state[HISTORY_KEY] = []
        st.rerun()

for message in st.session_state[HISTORY_KEY]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

with st.form("assistant_question_form", clear_on_submit=True):
    question = st.text_area(
        "Your question",
        key="assistant_question_input",
        placeholder="Ask about app navigation or a research term",
        max_chars=MAX_QUESTION_LENGTH,
        height=100,
    )
    submitted = st.form_submit_button(
        "Send question",
        type="primary",
        icon=":material/send:",
        disabled=not api_key,
        key="assistant_question_submit",
    )

if submitted and question.strip():
    safety_reason = sensitive_input_reason(question)
    if safety_reason:
        st.warning(safety_reason, icon=":material/privacy_tip:")
    else:
        st.session_state[HISTORY_KEY].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        try:
            with st.chat_message("assistant"):
                with st.spinner("Looking that up..."):
                    answer = generate_answer(
                        st.session_state[HISTORY_KEY],
                        api_key,
                    )
                st.markdown(answer)
            st.session_state[HISTORY_KEY].append(
                {"role": "assistant", "content": answer}
            )
        except APIError:
            st.error(
                "Gemini API request failed. Check the key, model access, quota, "
                "and internet connection, then retry."
            )
        except RuntimeError as exc:
            st.error(str(exc))
elif submitted:
    st.warning("Enter a question before sending.")
