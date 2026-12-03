from configs.settings import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    stop = max(len(words) - overlap, 1)
    return [" ".join(words[i:i + chunk_size]) for i in range(0, stop, step)]

def chunk_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    return [
        {"page": p["page"], "text": chunk}
        for p in pages
        for chunk in chunk_text(p["text"], chunk_size, overlap)
        if chunk.strip()
    ]
