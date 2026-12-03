# Chat with your PDF: RAG with Page Citations

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rag-powered-pdf-app.streamlit.app)
[![CI](https://github.com/Edwin-Jaya/RAG-Powered-PDF-QA-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Edwin-Jaya/RAG-Powered-PDF-QA-System/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Upload a PDF and ask questions about it. Answers come **only from the document**, with **page citations**, and the app shows every step of the Retrieval-Augmented Generation (RAG) pipeline as it runs: extraction, chunking, embeddings, vector search, and the exact prompt sent to the LLM.

**▶ Live demo: [rag-powered-pdf-app.streamlit.app](https://rag-powered-pdf-app.streamlit.app)**: no PDF needed, click **"Try a sample"**.

![Demo](readme_assets/demo.gif)

## Contents
1. [Features](#features)
2. [How it works](#how-it-works)
3. [Tech stack](#tech-stack)
4. [Run it locally](#run-it-locally)
5. [Configuration](#configuration)
6. [Tests & CI](#tests--ci)
7. [Project structure](#project-structure)
8. [Design decisions](#design-decisions)
9. [Limitations](#limitations)
10. [Contact](#contact)
11. [License](#license)

## Features

- **Grounded answers with citations:** the model answers only from retrieved chunks and cites pages like *(p. 3)*. If the answer isn't in the PDF, it says *"I don't know based on this document."*
- **See every step:** a live pipeline map, step-by-step progress, and a **"Behind this answer"** panel showing timings, the query vector, the retrieved chunks with similarity scores, and the full prompt.
- **Explore the index:** browse every chunk, inspect its embedding, and try retrieval without calling the LLM.
- **Tune retrieval:** a top-k slider shows how the amount of context changes answers.
- **Streaming responses** and friendly errors for rate limits, bad API keys, and scanned (image-only) PDFs.
- **Sample document with suggested questions**, so visitors can try it in one click.

## How it works

```mermaid
flowchart LR
    subgraph I["① Indexing (once per PDF)"]
        A[📄 PDF] --> B[Extract text<br/>per page] --> C[Split into<br/>overlapping chunks] --> D[Embed chunks<br/>768-dim vectors] --> E[(💾 Qdrant)]
    end
    subgraph Q["② Answering (every question)"]
        F[💬 Question] --> G[Embed<br/>question] --> H[Find top-k<br/>similar chunks] --> J[Build prompt<br/>with page labels] --> K[🤖 LLM] --> L[Answer +<br/>page citations]
    end
    E -. cosine similarity .-> H
```

1. **Extract:** `pdfplumber` reads text page by page and keeps page numbers.
2. **Chunk:** each page is split into overlapping word windows (500 words, 50 overlap), so a chunk never mixes pages.
3. **Embed:** `nomic-embed-text-v1.5` turns each chunk into a 768-dim vector, running locally via ONNX (`fastembed`).
4. **Store:** vectors and `{text, page}` payloads go into a Qdrant collection private to the session.
5. **Retrieve:** the question is embedded the same way and the top-k most similar chunks are found by cosine similarity.
6. **Generate:** chunks are labelled `[Page N]` and sent to `gpt-oss-20b` on Groq with a strict context-only prompt. The answer streams back with citations.

## Tech stack

| Layer | Choice |
|---|---|
| UI | Streamlit |
| PDF extraction | pdfplumber |
| Embeddings | `nomic-ai/nomic-embed-text-v1.5-Q` via fastembed (local, CPU, no API cost) |
| Vector store | Qdrant (in-memory by default, Qdrant Cloud optional) |
| LLM | `openai/gpt-oss-20b` via Groq |
| Testing / linting | pytest, ruff, GitHub Actions |
| Hosting | Streamlit Community Cloud (Dockerfile also included) |

## Run it locally

You need Python 3.12 and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/Edwin-Jaya/RAG-Powered-PDF-QA-System.git
cd RAG-Powered-PDF-QA-System
cp .env.example .env        # then set LLM_API=your-groq-key
```

**With Poetry**
```bash
poetry install
poetry run streamlit run app.py
```

**With pip**
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**With Docker**
```bash
docker build -t pdf-rag-chat .
docker run -p 8501:8501 -e LLM_API=your-groq-key pdf-rag-chat
```

Open http://localhost:8501. The embedding model (~130 MB) downloads on first use. The Docker image downloads it at build time instead.

## Configuration

All settings are read from environment variables, `.env`, or Streamlit secrets. Only `LLM_API` is required.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API` | (required) | Groq API key |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Groq model |
| `EMBED_MODEL` | `nomic-ai/nomic-embed-text-v1.5-Q` | fastembed model name |
| `VECTOR_SIZE` | `768` | Must match the embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Words per chunk / words shared between neighbours |
| `TOP_K` | `4` | Default chunks retrieved (adjustable in the UI) |
| `MAX_PDF_MB` | `10` | Upload size limit |
| `QDRANT_URL` / `QDRANT_API_KEY` | (empty) | Leave empty for in-memory Qdrant; set them to use Qdrant Cloud |
| `COLLECTION_NAME` | `rag_one` | Prefix for per-session collections |

## Tests & CI

```bash
poetry run pytest -v      # 28 tests
poetry run ruff check .
```

- **Unit tests:** chunking edge cases (overlap guard, no duplicate tail chunk), page-aware extraction, scanned-PDF detection, vector store isolation, prompt construction, and LLM error mapping.
- **Integration tests:** the real embedding model retrieves the correct page from the sample PDF for known questions.
- **App test:** Streamlit `AppTest` clicks through sample PDF → suggested question → answer and trace.
- The LLM is mocked, so tests need **no API key and cost nothing**.
- **GitHub Actions** runs lint and tests on every push and pull request, caching the embedding model between runs.

## Project structure

```
├── app.py                  # Streamlit UI: pipeline map, chat, "Inside the pipeline" tab
├── configs/
│   ├── settings.py         # env / .env / st.secrets → typed settings
│   └── prompts.py          # grounded system prompt
├── services/
│   ├── extractor.py        # PDF → [{page, text}]
│   ├── chunker.py          # page-aware overlapping chunks
│   ├── embeddings.py       # fastembed model (loaded on first use)
│   ├── vectorstore.py      # Qdrant: client, collection, upsert, search
│   ├── llm_client.py       # Groq streaming + friendly errors
│   └── rag_pipeline.py     # embed query → retrieve → build context → answer
├── samples/                # sample PDF for the demo
├── tests/                  # pytest suite
├── Dockerfile
└── .github/workflows/ci.yml
```

## Design decisions

- **Answers only from the document.** The system prompt forbids outside knowledge and requires citations. A fictional sample document makes this easy to check: correct answers can only come from the PDF.
- **Page-aware chunking.** Chunks never cross page boundaries, so every retrieved chunk maps to exactly one page and citations stay accurate.
- **Local embeddings.** fastembed runs the quantized nomic model on CPU via ONNX. That means no embedding API cost, no rate limits, and no extra key. Nomic's `search_document:` / `search_query:` prefixes are used as the model intends.
- **In-memory Qdrant, one collection per session.** Nothing to provision for the demo, and visitors never see each other's documents. Setting `QDRANT_URL` switches to Qdrant Cloud with no code changes.
- **Transparency over magic.** Every step is timed and shown in the UI, so the app doubles as a teaching tool for how RAG works.
- **Fast, cheap generation.** `gpt-oss-20b` on Groq with low reasoning effort and temperature 0.2 gives quick, factual answers from a short context.

## Limitations

- Text-based PDFs only. Scanned PDFs are detected and rejected because there is no OCR.
- One document per session, and the index is lost when the page is refreshed.
- Chunking is word-based, not semantic, so tables and multi-column layouts may split awkwardly.
- The free Streamlit Cloud tier sleeps when idle, so the first visit may take ~30–60 s to wake.

## Contact

- **Edwin Liona Jaya** · AI Engineer
- LinkedIn: [linkedin.com/in/edwinjaya](https://www.linkedin.com/in/edwinjaya)
- Email: edwinlionaj@gmail.com

Open to full-time roles, contract & freelance work (AI Engineering, ML Infrastructure, Data Engineering).

## License

MIT. See [LICENSE](LICENSE).
