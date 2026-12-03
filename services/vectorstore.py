from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from configs.settings import QDRANT_URL, QDRANT_API_KEY, VECTOR_SIZE, TOP_K

def get_qdrant_client()->QdrantClient:
    if QDRANT_URL:
        return QdrantClient(
            url=QDRANT_URL, 
            api_key=QDRANT_API_KEY,
        )
    return QdrantClient(":memory:")

def create_collection(client: QdrantClient, name: str):
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

def upsert_embeddings(client, name, embeddings, chunks):
    points = [
        PointStruct(id=i, vector=emb, payload={"text": c["text"], "page": c["page"]})
        for i, (emb, c) in enumerate(zip(embeddings, chunks))
    ]
    client.upsert(collection_name=name, points=points)


def search(client: QdrantClient, name: str, query_embedding, top_k: int = TOP_K):
    return client.query_points(
        collection_name=name, query=query_embedding, limit=top_k, with_payload=True
    ).points
