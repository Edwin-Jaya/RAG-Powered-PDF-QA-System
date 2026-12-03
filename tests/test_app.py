from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import configs.settings
import services.vectorstore

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(configs.settings, "LLM_API", "test-key")
    monkeypatch.setattr(services.vectorstore, "QDRANT_URL", None)  # always in-memory in tests
    return AppTest.from_file(APP, default_timeout=300)


def test_missing_api_key_shows_error_instead_of_crashing(monkeypatch):
    monkeypatch.setattr(configs.settings, "LLM_API", None)
    at = AppTest.from_file(APP, default_timeout=120).run()

    assert not at.exception
    assert "API key missing" in at.error[0].value


def test_start_screen_offers_upload_and_sample(app):
    at = app.run()

    assert not at.exception
    assert "Upload a PDF" in at.info[0].value
    assert any("sample" in b.label for b in at.button)


@pytest.mark.integration
def test_sample_pdf_end_to_end(app, fake_llm):
    at = app.run()
    next(b for b in at.button if "sample" in b.label).click().run()

    assert not at.exception
    assert at.session_state.doc["source"] == "sample"
    assert [t.label for t in at.tabs] == ["💬 Chat", "🔬 Inside the pipeline"]

    # click the first suggested question; the fake LLM answers
    fake_llm.parts = ["Pressure above 42.5 MPa ", "(p. 1)"]
    at.button(key="What triggers Limp-Home Telemetry Mode?").click().run()

    assert not at.exception
    user, assistant = at.session_state.messages
    assert user["content"] == "What triggers Limp-Home Telemetry Mode?"
    assert assistant["content"] == "Pressure above 42.5 MPa (p. 1)"
    assert assistant["trace"]["sources"]
    assert set(assistant["trace"]["timings"]) == {"embed", "search", "generate"}
