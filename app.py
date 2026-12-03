import io
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from configs.settings import (
    COLLECTION_NAME,
    EMBED_MODEL,
    LLM_API,
    LLM_MODEL,
    MAX_PDF_MB,
    QDRANT_URL,
    TOP_K,
)
from services.chunker import chunk_pages
from services.embeddings import embed_texts
from services.extractor import NoTextInPDFError, extract_pages
from services.llm_client import LLMError, build_messages, stream_answer
from services.rag_pipeline import build_context, embed_query, retrieve
from services.vectorstore import create_collection, get_qdrant_client, upsert_embeddings

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")

if not LLM_API:
    st.error(
        "🔑 **Groq API key missing.** Set `LLM_API` in your `.env` file (local) "
        "or in the Space's *Settings → Secrets* (Hugging Face)."
    )
    st.stop()


# ---------- session state ----------
ss = st.session_state
if "qdrant" not in ss:
    ss.qdrant = get_qdrant_client()
    ss.collection = f"{COLLECTION_NAME}_{uuid.uuid4().hex[:8]}"
    ss.upload_id = None    # last upload seen, to detect a new/removed file
    ss.doc = None          # {"name", "source", "pages", "chunks", "vectors", "log"}
    ss.messages = []       # [{"role", "content", "trace"?}]


SAMPLE_PDF = Path(__file__).parent / "samples" / "aetheris_spec.pdf"
# (question, hint shown on the button)
SAMPLE_QUESTIONS = [
    ("What triggers Limp-Home Telemetry Mode?", "single fact"),
    ("What happens if turbidity exceeds 18 NTU during Phase 3 while the battery is below 14%?", "combines 2 rules"),
    ("How long must auditors be able to reconstruct the sensor timeline?", "single fact"),
    ("What is the capital of France?", "not in the PDF → should refuse"),
]


# ---------- helpers ----------
def ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def pipeline_diagram(indexed: bool, answered: bool) -> str:
    """Graphviz DOT of the RAG pipeline; finished stages turn green."""
    def node(name, label, done):
        fill = "#bbf7d0" if done else "#e2e8f0"
        return f'{name} [label="{label}", fillcolor="{fill}"]'

    index_nodes = [("pdf", "📄 PDF"), ("extract", "Extract text\\nper page"),
                   ("chunk", "Split into\\nchunks"), ("embed", "Embed chunks\\n(vectors)"),
                   ("store", "💾 Qdrant")]
    query_nodes = [("q", "💬 Question"), ("qembed", "Embed\\nquestion"),
                   ("search", "Find similar\\nchunks"), ("prompt", "Build prompt\\n+ context"),
                   ("llm", "🤖 LLM"), ("answer", "Answer +\\npage citations")]
    cluster_style = 'fontname=Helvetica; fontcolor="#64748b"; color="#94a3b8";'
    lines = [
        "digraph { rankdir=LR; bgcolor=transparent; nodesep=0.25;",
        'node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=11, color="#64748b"];',
        'edge [color="#64748b"];',
        f'subgraph cluster_i {{ label="① Indexing (once per PDF)"; {cluster_style}',
        *[node(n, lbl, indexed) for n, lbl in index_nodes],
        " -> ".join(n for n, _ in index_nodes), "}",
        f'subgraph cluster_q {{ label="② Answering (every question)"; {cluster_style}',
        *[node(n, lbl, answered) for n, lbl in query_nodes],
        " -> ".join(n for n, _ in query_nodes), "}",
        'store -> search [style=dashed, label=" top-k", fontsize=9, fontcolor="#64748b"]; }',
    ]
    return "\n".join(lines)


def sources_table(sources: list[dict]):
    df = pd.DataFrame(sources)[["score", "page", "text"]]
    st.dataframe(
        df, hide_index=True, width="stretch",
        column_config={
            "score": st.column_config.ProgressColumn("Similarity", min_value=0, max_value=1, format="%.3f"),
            "page": st.column_config.NumberColumn("Page", width="small"),
            "text": st.column_config.TextColumn("Chunk text", width="large"),
        },
    )


def show_trace(trace: dict, expanded: bool = False):
    """Everything that happened to produce one answer."""
    with st.expander("🔍 Behind this answer", expanded=expanded):
        t = trace["timings"]
        c1, c2, c3 = st.columns(3)
        c1.metric("① Embed question", f"{t['embed']:.0f} ms")
        c2.metric("② Search Qdrant", f"{t['search']:.0f} ms")
        c3.metric("③ Generate answer", f"{t.get('generate', 0) / 1000:.1f} s")

        st.markdown(f"**① Question → vector** · {len(trace['query_vec'])} numbers that capture its meaning")
        st.code("[" + ", ".join(f"{v:.3f}" for v in trace["query_vec"][:8]) + ", …]", language=None)

        st.markdown(f"**② Top {len(trace['sources'])} most similar chunks** · cosine similarity, higher = closer")
        sources_table(trace["sources"])

        st.markdown("**③ Prompt sent to the LLM** · the model only sees these chunks, not the whole PDF")
        st.caption("System instructions")
        st.code(trace["messages"][0]["content"], language=None, wrap_lines=True)
        st.caption("User message")
        st.code(trace["messages"][1]["content"], language=None, wrap_lines=True)


def ingest(uploaded) -> dict:
    """Run the indexing pipeline, showing each step live."""
    log = []
    with st.status("Indexing your PDF…", expanded=True) as status:
        t0 = time.perf_counter()
        st.write("📄 **Extract** · reading text from each page")
        pages = extract_pages(uploaded)
        log.append({"Step": "📄 Extract", "Result": f"{len(pages)} pages with text", "ms": ms_since(t0)})

        t0 = time.perf_counter()
        st.write("✂️ **Chunk** · splitting pages into overlapping pieces")
        chunks = chunk_pages(pages)
        log.append({"Step": "✂️ Chunk", "Result": f"{len(chunks)} chunks", "ms": ms_since(t0)})

        t0 = time.perf_counter()
        st.write(f"🧠 **Embed** · turning {len(chunks)} chunks into vectors")
        vectors = embed_texts([f"search_document: {c['text']}" for c in chunks])
        dims = len(vectors[0])
        log.append({"Step": "🧠 Embed", "Result": f"{len(vectors)} × {dims}-dim vectors", "ms": ms_since(t0)})

        t0 = time.perf_counter()
        st.write("💾 **Store** · saving vectors in Qdrant")
        create_collection(ss.qdrant, ss.collection)
        upsert_embeddings(ss.qdrant, ss.collection, vectors, chunks)
        log.append({"Step": "💾 Store", "Result": f"collection `{ss.collection}`", "ms": ms_since(t0)})

        status.update(label=f"✅ Indexed {len(chunks)} chunks from {len(pages)} pages",
                      state="complete", expanded=False)
    return {"name": uploaded.name, "pages": pages, "chunks": chunks, "vectors": vectors, "log": log}


# ---------- sidebar ----------
with st.sidebar:
    st.header("📄 Document")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], help=f"Max {MAX_PDF_MB} MB, text-based PDFs")
    use_sample = SAMPLE_PDF.exists() and st.button(
        "✨ No PDF? Try a sample", width="stretch",
        help="A 5-page synthetic technical spec (fictional, so answers must come from the PDF).",
    )
    st.header("⚙️ Retrieval")
    top_k = st.slider("Chunks sent to the LLM (top-k)", 1, 10, TOP_K,
                      help="More chunks = more context, but slower and noisier answers.")
    if ss.messages and st.button("🗑️ Clear chat", width="stretch"):
        ss.messages = []
        st.rerun()
    st.divider()
    st.caption(
        f"**Embeddings:** `{EMBED_MODEL}`  \n"
        f"**LLM:** `{LLM_MODEL}` via Groq  \n"
        f"**Vector DB:** Qdrant ({'cloud' if QDRANT_URL else 'in-memory'})"
    )


# ---------- indexing: on sample click, new upload, or removed upload ----------
def load(file, source: str):
    ss.doc, ss.messages = None, []
    try:
        ss.doc = ingest(file) | {"source": source}
    except NoTextInPDFError as e:
        st.warning(f"📄 {e}")
    except Exception as e:
        st.error(f"⚠️ Error processing PDF: {e}")


upload_id = uploaded.file_id if uploaded else None
upload_changed = upload_id != ss.upload_id
ss.upload_id = upload_id  # handled now, even if it fails, so a bad file isn't re-processed on every click

if use_sample:
    sample = io.BytesIO(SAMPLE_PDF.read_bytes())
    sample.name = SAMPLE_PDF.name
    load(sample, "sample")
elif upload_changed and uploaded is None:
    if ss.doc and ss.doc["source"] == "upload":  # user removed their file
        ss.doc, ss.messages = None, []
elif upload_changed:
    if uploaded.size > MAX_PDF_MB * 1024 * 1024:
        st.sidebar.error(f"File is {uploaded.size / 1e6:.1f} MB. Max is {MAX_PDF_MB} MB.")
    else:
        load(uploaded, "upload")


# ---------- header + pipeline map ----------
st.title("📄 Chat with your PDF")
st.caption("Retrieval-Augmented Generation: answers come only from your document, with page citations.")
st.graphviz_chart(pipeline_diagram(indexed=ss.doc is not None, answered=bool(ss.messages)),
                  width="stretch")

if ss.doc is None:
    st.info("👈 Upload a PDF, or click **Try a sample** in the sidebar. "
            "The pipeline above lights up as each stage runs.")
    st.stop()

chat_tab, inside_tab = st.tabs(["💬 Chat", "🔬 Inside the pipeline"])


# ---------- tab 2: explore what indexing produced ----------
with inside_tab:
    doc = ss.doc
    st.subheader(f"① Indexing `{doc['name']}`")
    log_df = pd.DataFrame(doc["log"])
    st.dataframe(log_df, hide_index=True, width="stretch",
                 column_config={"ms": st.column_config.NumberColumn("Time (ms)", format="%.0f")})

    st.subheader("✂️ Chunks · click a row to inspect it")
    chunk_df = pd.DataFrame(
        [{"#": i, "page": c["page"], "words": len(c["text"].split()), "text": c["text"]}
         for i, c in enumerate(doc["chunks"])]
    )
    event = st.dataframe(chunk_df, hide_index=True, width="stretch", height=250,
                         on_select="rerun", selection_mode="single-row",
                         column_config={"text": st.column_config.TextColumn(width="large")})
    rows = event.selection.rows
    i = rows[0] if rows else 0
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Chunk #{i}** · page {doc['chunks'][i]['page']}")
        st.text_area("Chunk text", doc["chunks"][i]["text"], height=220, disabled=True, label_visibility="collapsed")
    with right:
        vec = doc["vectors"][i]
        st.markdown(f"**Its embedding** · first 64 of {len(vec)} dimensions")
        st.bar_chart(pd.DataFrame({"value": vec[:64]}), height=220)

    st.subheader("🔎 Try retrieval only (no LLM)")
    probe = st.text_input("Type a search to see which chunks would be picked",
                          placeholder="e.g. what is the main conclusion?")
    if probe:
        sources_table(retrieve(embed_query(probe), ss.qdrant, ss.collection, top_k))


# ---------- tab 1: chat ----------
with chat_tab:
    for msg in ss.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                show_trace(msg["trace"])

    suggested = None
    if ss.doc["source"] == "sample" and not ss.messages:
        box = st.empty()
        with box.container():
            st.markdown("**Try one of these questions:**")
            for question, hint in SAMPLE_QUESTIONS:
                if st.button(f"{question}  ·  _{hint}_", key=question):
                    suggested = question
        if suggested:
            box.empty()

query = st.chat_input(f"Ask a question about {ss.doc['name']}…") or suggested

if query:
    with chat_tab:
        ss.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            trace = {"timings": {}}
            try:
                with st.status("Thinking…", expanded=True) as status:
                    t0 = time.perf_counter()
                    st.write("① Embedding your question…")
                    trace["query_vec"] = embed_query(query)
                    trace["timings"]["embed"] = ms_since(t0)

                    t0 = time.perf_counter()
                    st.write(f"② Searching Qdrant for the {top_k} most similar chunks…")
                    trace["sources"] = retrieve(trace["query_vec"], ss.qdrant, ss.collection, top_k)
                    trace["timings"]["search"] = ms_since(t0)
                    pages = sorted({s["page"] for s in trace["sources"]})
                    st.write(f"   found chunks from page(s) {', '.join(map(str, pages))}")

                    st.write("③ Asking the LLM, using only those chunks…")
                    context = build_context(trace["sources"])
                    trace["messages"] = build_messages(query, context)
                    status.update(label="Answering from the retrieved chunks", state="complete", expanded=False)

                t0 = time.perf_counter()
                answer = st.write_stream(stream_answer(query, context))
                trace["timings"]["generate"] = ms_since(t0)
                show_trace(trace, expanded=True)
            except LLMError as e:
                answer, trace = f"⚠️ {e}", None
                st.markdown(answer)
            except Exception as e:
                answer, trace = f"⚠️ Something went wrong: {e}", None
                st.markdown(answer)

        ss.messages.append({"role": "assistant", "content": answer, "trace": trace})
