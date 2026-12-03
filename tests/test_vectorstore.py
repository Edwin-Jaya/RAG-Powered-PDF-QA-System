import pytest
from qdrant_client import QdrantClient

import services.vectorstore as vs
from configs.settings import VECTOR_SIZE


def one_hot(i: int) -> list[float]:
    vec = [0.0] * VECTOR_SIZE
    vec[i] = 1.0
    return vec


@pytest.fixture
def client():
    return QdrantClient(":memory:")


@pytest.fixture
def chunks():
    return [{"page": 1, "text": "alpha"}, {"page": 2, "text": "beta"}, {"page": 3, "text": "gamma"}]


def test_uses_in_memory_qdrant_without_url(monkeypatch):
    monkeypatch.setattr(vs, "QDRANT_URL", None)
    assert type(vs.get_qdrant_client()._client).__name__ == "QdrantLocal"


def test_search_returns_closest_chunk_with_page(client, chunks):
    vs.create_collection(client, "docs")
    vs.upsert_embeddings(client, "docs", [one_hot(0), one_hot(1), one_hot(2)], chunks)

    hits = vs.search(client, "docs", one_hot(1), top_k=2)

    assert len(hits) == 2
    assert hits[0].payload == {"page": 2, "text": "beta"}
    assert hits[0].score == pytest.approx(1.0)


def test_create_collection_resets_existing_data(client, chunks):
    vs.create_collection(client, "docs")
    vs.upsert_embeddings(client, "docs", [one_hot(0), one_hot(1), one_hot(2)], chunks)
    vs.create_collection(client, "docs")

    assert client.count("docs").count == 0


def test_collections_are_isolated(client, chunks):
    vs.create_collection(client, "user_a")
    vs.create_collection(client, "user_b")
    vs.upsert_embeddings(client, "user_a", [one_hot(0), one_hot(1), one_hot(2)], chunks)

    assert client.count("user_a").count == 3
    assert client.count("user_b").count == 0
