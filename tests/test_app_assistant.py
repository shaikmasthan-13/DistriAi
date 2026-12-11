from pathlib import Path
from types import SimpleNamespace

import utils.app_assistant as assistant


def test_sensitive_input_guard_rejects_identifiers_and_patient_specific_questions():
    assert assistant.sensitive_input_reason("Email: person@example.com")
    assert assistant.sensitive_input_reason("Patient ID: ABC-123")
    assert assistant.sensitive_input_reason("Patient ID is ABC-123")
    assert assistant.sensitive_input_reason("Please interpret this image")


def test_sensitive_input_guard_allows_general_app_help():
    assert assistant.sensitive_input_reason("Where can I see the screening history?") is None
    assert assistant.sensitive_input_reason("What is Grad-CAM in the model demo?") is None


def test_generate_answer_sends_only_recent_chat_text_and_static_help(monkeypatch):
    captured = {}

    class FakeInteractions:
        @staticmethod
        def create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output_text="Open Model demo & explanation.")

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.interactions = FakeInteractions()

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(assistant.genai, "Client", FakeClient)
    messages = [
        {"role": "user", "content": f"message {index}"}
        for index in range(8)
    ]

    answer = assistant.generate_answer(messages, "test-key")

    assert answer == "Open Model demo & explanation."
    assert captured["input"] == "\n\n".join(
        f"User: message {index}" for index in range(2, 8)
    )
    assert captured["store"] is False
    assert captured["timeout"] == 30.0
    assert captured["closed"] is True
    assert captured["client"]["api_key"] == "test-key"
    assert "api_key" not in captured["input"]
    assert "patient records" in captured["system_instruction"]


def test_gemini_key_can_be_read_from_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "local-test-key")

    assert assistant.get_gemini_api_key() == "local-test-key"


def test_floating_assistant_keeps_chat_open_and_displays_reply(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(assistant, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(
        assistant,
        "generate_answer",
        lambda messages, api_key: "Open Screening history.",
    )
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(str(app_path)).run()
    app.button(key="floating_assistant_button").click().run()
    app.text_area(key="floating_assistant_question").set_value(
        "Where can I see the screening history?"
    )
    app.form_submit_button(key="floating_assistant_submit").click().run()

    assert not app.exception
    assert app.text_area(key="floating_assistant_question")
    assert any(
        "Where can I see the screening history?" in item.value for item in app.markdown
    )
    assert any("Open Screening history." in item.value for item in app.markdown)
