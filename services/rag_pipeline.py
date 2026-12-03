from .embeddings import embed_texts
from .vectorstore import search
from .llm_client import generate_answer

def rag_answer(query: str, client, collection: str):
    embeddings = embed_texts([f"search_query: {query}"])
    hits = search(client, collection, embeddings[0])
    context = "\n\n".join(f"[Page {h.payload['page']}]\n{h.payload['text']}" for h in hits)

    final_prompt = f"""
    Use the following context to answer the question:

    {context}

    Question: {query}
    """
    return generate_answer(final_prompt, context)
