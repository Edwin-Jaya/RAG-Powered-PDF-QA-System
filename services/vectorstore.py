from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from configs.settings import QDRANT_URL, QDRANT_API_KEY, COLLECTION_NAME, VECTOR_SIZE, TOP_K

client = QdrantClient(
    url=QDRANT_URL, 
    api_key=QDRANT_API_KEY,
)

def create_collection():
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )

def upsert_embeddings(embeddings, texts):
    points = []    
    for i, (emb, text) in enumerate(zip(embeddings, texts)):
        points.append(PointStruct(
            id=i,
            vector=emb,
            payload={"text": text}
        ))
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )


def search(query_embedding, top_k=TOP_K):    
    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )
    
    return res
