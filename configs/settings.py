import os

from dotenv import load_dotenv

load_dotenv()

def _get(key:str, default=None):
    val = os.getenv(key)
    if not val:
        try:
            import streamlit as st
            val = st.secrets.get(key)
        except Exception:
            val = None
    return val or default


QDRANT_URL = _get("QDRANT_URL")
QDRANT_API_KEY = _get("QDRANT_API_KEY")
COLLECTION_NAME = _get("COLLECTION_NAME", "rag_one")
LLM_API = _get("LLM_API")
EMBED_MODEL = _get("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5-Q")

LLM_MODEL=_get("LLM_MODEL","openai/gpt-oss-20b")
VECTOR_SIZE=int(_get("VECTOR_SIZE",768))
CHUNK_SIZE=int(_get("CHUNK_SIZE",500))
CHUNK_OVERLAP=int(_get("CHUNK_OVERLAP",50))
TOP_K=int(_get("TOP_K",4))
MAX_PDF_MB=int(_get("MAX_PDF_MB",10))

if CHUNK_OVERLAP>=CHUNK_SIZE:
    raise ValueError("CHUNK OVERLAP must be smaller than CHUNK_SIZE")

def require_llm_api()->str:
    if not LLM_API:
        raise RuntimeError("LLM_API is not SET. Add your own Groq key to .env or streamlit secrets.")
    return LLM_API
