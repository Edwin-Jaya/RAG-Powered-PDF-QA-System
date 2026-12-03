import logging
from collections.abc import Iterator

import groq
from groq import Groq

from configs.prompts import SYSTEM_PROMPT
from configs.settings import LLM_MODEL, require_llm_api

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """User-facing LLM failure (rate limit, bad key, network)."""


_client = None


def get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=require_llm_api())
    return _client


def build_messages(question: str, context: str) -> list[dict]:
    """The exact messages sent to the LLM (also shown in the UI)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def stream_answer(question: str, context: str) -> Iterator[str]:
    try:
        completion = get_client().chat.completions.create(
            model=LLM_MODEL,
            messages=build_messages(question, context),
            temperature=0.2,
            max_completion_tokens=1024,
            reasoning_effort="low",
            reasoning_format="hidden",
            stream=True,
        )
        for chunk in completion:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except groq.RateLimitError as e:
        logger.warning("Groq rate limit: %s", e)
        raise LLMError("The demo is getting a lot of traffic right now. Please try again in a minute.") from e
    except groq.AuthenticationError as e:
        logger.error("Groq auth failed: %s", e)
        raise LLMError("The LLM API key is invalid. Check LLM_API.") from e
    except groq.APIConnectionError as e:
        logger.error("Groq connection error: %s", e)
        raise LLMError("Couldn't reach the LLM service. Check your connection and try again.") from e
