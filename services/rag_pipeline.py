from .embeddings import embed_texts
from .vectorstore import search
from .llm_client import generate_answer

def rag_answer(query: str):
    embeddings = embed_texts([f"search_query: {query}"])
    results = search(embeddings[0])
    context = "\n".join([hit.payload["text"] for hit in results.points])

    final_prompt = f"""
    Use the following context to answer the question:

    {context}

    Question: {query}
    """
    return generate_answer(final_prompt, context)
