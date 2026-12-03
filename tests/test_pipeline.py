import pytest
from qdrant_client import QdrantClient

import services.rag_pipeline as rp
from services.chunker import chunk_pages
from services.embeddings import embed_texts
from services.extractor import extract_pages
from services.vectorstore import create_collection, upsert_embeddings


def test_build_context_labels_every_chunk_with_its_page():
    context = rp.build_context([{"page": 2, "text": "foo", "score": 0.9}, {"page": 5, "text": "bar", "score": 0.5}])
    assert context == "[Page 2]\nfoo\n\n[Page 5]\nbar"


# ---- integration: real embedding model + in-memory Qdrant + sample PDF, fake LLM ----

@pytest.fixture(scope="module")
def indexed_sample(sample_pdf):
    chunks = chunk_pages(extract_pages(sample_pdf), chunk_size=120, overlap=20)
    client = QdrantClient(":memory:")
    create_collection(client, "sample")
    upsert_embeddings(client, "sample", embed_texts([f"search_document: {c['text']}" for c in chunks]), chunks)
    return client


@pytest.mark.integration
@pytest.mark.parametrize(
    "question, expected_page, expected_text",
    [
        ("What triggers Limp-Home Telemetry Mode?", 1, "Limp-Home"),
        ("How long must auditors be able to reconstruct the sensor timeline?", 5, "7 years"),
    ],
)
def test_retrieves_the_chunk_that_answers_the_question(indexed_sample, question, expected_page, expected_text):
    top = rp.retrieve(rp.embed_query(question), indexed_sample, "sample", top_k=3)

    assert top[0]["page"] == expected_page
    assert any(expected_text in s["text"] for s in top)


@pytest.mark.integration
def test_rag_answer_streams_and_returns_sources(indexed_sample, fake_llm):
    stream, sources = rp.rag_answer("What triggers Limp-Home Telemetry Mode?", indexed_sample, "sample", top_k=2)

    assert "".join(stream) == "Guido van Rossum (p. 3)"
    assert len(sources) == 2
    user_msg = fake_llm.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert f"[Page {sources[0]['page']}]" in user_msg
