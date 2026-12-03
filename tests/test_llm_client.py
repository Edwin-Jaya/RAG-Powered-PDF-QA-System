import groq
import httpx
import pytest

from services.llm_client import LLMError, build_messages, stream_answer

REQUEST = httpx.Request("POST", "https://api.groq.com")


def test_context_is_sent_once_in_user_message():
    system, user = build_messages("Who?", "[Page 1]\nCTX")

    assert "CTX" not in system["content"]
    assert user["content"].count("CTX") == 1
    assert user["content"].endswith("Question: Who?")


def test_system_prompt_forbids_outside_knowledge():
    system, _ = build_messages("q", "c")
    assert "ONLY" in system["content"]
    assert "I don't know" in system["content"]


def test_stream_yields_text_and_skips_empty_pieces(fake_llm):
    assert list(stream_answer("q", "c")) == ["Guido ", "van Rossum ", "(p. 3)"]
    assert fake_llm.chat.completions.create.call_args.kwargs["stream"] is True


@pytest.mark.parametrize(
    "error, message",
    [
        (groq.RateLimitError("x", response=httpx.Response(429, request=REQUEST), body=None), "try again"),
        (groq.AuthenticationError("x", response=httpx.Response(401, request=REQUEST), body=None), "invalid"),
        (groq.APIConnectionError(request=REQUEST), "reach"),
    ],
)
def test_groq_errors_become_friendly_llm_errors(fake_llm, error, message):
    fake_llm.chat.completions.create.side_effect = error
    with pytest.raises(LLMError, match=message):
        list(stream_answer("q", "c"))
