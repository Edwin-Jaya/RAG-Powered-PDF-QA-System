from configs.settings import EMBED_MODEL
from fastembed import TextEmbedding

client = TextEmbedding(model_name=EMBED_MODEL) 

def embed_texts(text:list[str]) -> list[list[float]]:
    return [vec.tolist() for vec in client.embed(text)]