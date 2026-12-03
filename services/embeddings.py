from fastembed import TextEmbedding

from configs.settings import EMBED_MODEL

_model: TextEmbedding | None = None


def get_model() -> TextEmbedding:
    """Load the embedding model on first use (downloads it the first time)."""
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=EMBED_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    # fastembed's default batch (256) of 500-word chunks needs ~6 GB of RAM; small batches are as fast on CPU
    return [vec.tolist() for vec in get_model().embed(texts, batch_size=8)]
