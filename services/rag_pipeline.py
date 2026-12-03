import logging
from collections.abc import Iterator

from configs.settings import TOP_K

from .embeddings import embed_texts
from .llm_client import stream_answer
from .vectorstore import search

logger = logging.getLogger(__name__)


def embed_query(query: str) -> list[float]:
    return embed_texts([f"search_query: {query}"])[0]


def retrieve(query_vec: list[float], client, collection: str, top_k: int = TOP_K) -> list[dict]:
    """Return the top_k chunks as [{"page", "text", "score"}]."""
    hits = search(client, collection, query_vec, top_k=top_k)
    logger.info("Retrieved %d chunks for query", len(hits))
    return [
        {"page": h.payload["page"], "text": h.payload["text"], "score": h.score}
        for h in hits
    ]


def build_context(sources: list[dict]) -> str:
    return "\n\n".join(f"[Page {s['page']}]\n{s['text']}" for s in sources)


def rag_answer(query: str, client, collection: str, top_k: int = TOP_K) -> tuple[Iterator[str], list[dict]]:
    """Full pipeline in one call: (answer stream, sources)."""
    sources = retrieve(embed_query(query), client, collection, top_k)
    return stream_answer(query, build_context(sources)), sources
