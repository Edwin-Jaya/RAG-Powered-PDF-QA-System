"""Evaluate retrieval (free) and answer quality (uses the Groq API) on a question set.

    python -m eval.scripts.eval --retrieval-only
    python -m eval.scripts.eval --limit 5
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import groq
from qdrant_client import QdrantClient

from configs.prompts import JUDGE_PROMPT
from configs.settings import CHUNK_OVERLAP, CHUNK_SIZE, TOP_K
from eval.metrics import cited_pages, hit_at_k, is_refusal, reciprocal_rank
from services.chunker import chunk_pages
from services.embeddings import embed_texts
from services.extractor import extract_pages
from services.llm_client import LLMError, get_client, stream_answer
from services.rag_pipeline import build_context, embed_query, retrieve
from services.vectorstore import create_collection, upsert_embeddings

RESULTS_DIR = Path("eval/results")
KS = (1, 3, 5)


# ---------- data + index ----------

def load_dataset(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index(pdf_path, chunk_size, overlap):
    """Index the PDF exactly like the app does, but always in memory."""
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages, chunk_size, overlap)
    vectors = embed_texts([f"search_document: {c['text']}" for c in chunks])

    client = QdrantClient(":memory:")
    collection = "eval"
    create_collection(client, collection)
    upsert_embeddings(client, collection, vectors, chunks)
    return client, collection, len(chunks)


# ---------- retrieval ----------

def run_retrieval(dataset, client, collection, top_k) -> list[dict]:
    """Retrieve for every question; keep the sources so answers reuse them."""
    rows = []
    for q in dataset:
        t0 = time.perf_counter()
        sources = retrieve(embed_query(q["question"]), client, collection, top_k)
        rows.append({
            **q,
            "sources": sources,
            "retrieved_pages": [s["page"] for s in sources],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        })
    return rows


def retrieval_metrics(rows) -> dict:
    rows = [r for r in rows if r["answerable"]]
    n = len(rows)
    lat = sorted(r["latency_ms"] for r in rows)
    out = {f"hit@{k}": sum(hit_at_k(r["retrieved_pages"], r["pages"], k) for r in rows) / n for k in KS}
    out["mrr"] = sum(reciprocal_rank(r["retrieved_pages"], r["pages"]) for r in rows) / n
    out["p50_ms"] = lat[n // 2]
    out["p95_ms"] = lat[int(0.95 * (n - 1))]
    out["n"] = n
    return out


# ---------- answers ----------

def with_retry(fn, tries=4):
    """Free-tier Groq limits are tight: wait and retry on rate limits."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except (LLMError, groq.RateLimitError) as e:
            if attempt == tries:
                raise
            wait = 20 * attempt
            print(f"  rate limited ({e.__class__.__name__}), waiting {wait}s...")
            time.sleep(wait)


def judge(question, reference, context, answer, model) -> dict:
    user = f"Question: {question}\n\nReference answer: {reference}\n\nContext:\n{context}\n\nAnswer: {answer}"
    resp = get_client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        return {"faithful": None, "correct": None, "reason": "judge returned invalid JSON"}


def run_answers(rows, answer_k, judge_model):
    for i, r in enumerate(rows, 1):
        print(f"  [{i}/{len(rows)}] {r['id']}")
        context = build_context(r["sources"][:answer_k])
        # r["answer"] is the human reference; the model's answer goes in r["generated"]
        r["generated"] = with_retry(lambda r=r, c=context: "".join(stream_answer(r["question"], c)))
        r["cited_pages"] = sorted(cited_pages(r["generated"]))
        r["refused"] = is_refusal(r["generated"])
        if r["answerable"]:
            r["judge"] = with_retry(
                lambda r=r, c=context: judge(r["question"], r["answer"], c, r["generated"], judge_model)
            )


def answer_metrics(rows) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    judged = [r for r in ans if r["judge"].get("correct") is not None]
    cited = [p for r in ans for p in r["cited_pages"]]
    gold_cited = sum(p in r["pages"] for r in ans for p in r["cited_pages"])
    return {
        "correct": sum(r["judge"]["correct"] for r in judged) / len(judged) if judged else None,
        "faithful": sum(r["judge"]["faithful"] for r in judged) / len(judged) if judged else None,
        "citation_precision": gold_cited / len(cited) if cited else None,
        "false_refusals": sum(r["refused"] for r in ans) / len(ans) if ans else None,
        "refusal_accuracy": sum(r["refused"] for r in unans) / len(unans) if unans else None,
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
    }


# ---------- output ----------

def print_table(title, metrics):
    print(f"\n{title}")
    for key, val in metrics.items():
        shown = "n/a" if val is None else f"{val:.2f}" if isinstance(val, float) else val
        print(f"  {key:<20} {shown}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--doc", default="eval/docs/pride_and_prejudice.pdf")
    p.add_argument("--dataset", default="eval/datasets/pride_and_prejudice.jsonl")
    p.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    p.add_argument("--top-k", type=int, default=TOP_K, help="chunks sent to the LLM (like the app)")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--retrieval-only", action="store_true", help="skip the LLM (free)")
    p.add_argument("--judge-model", default="openai/gpt-oss-120b")
    args = p.parse_args()
    logging.getLogger("pdfminer").setLevel(logging.ERROR)

    dataset = load_dataset(args.dataset)[: args.limit]
    print(f"Indexing {args.doc} (chunk {args.chunk_size}/{args.overlap})...")
    t0 = time.perf_counter()
    client, collection, n_chunks = build_index(args.doc, args.chunk_size, args.overlap)
    print(f"  {n_chunks} chunks in {time.perf_counter() - t0:.0f}s")

    rows = run_retrieval(dataset, client, collection, top_k=max(max(KS), args.top_k))
    results = {"retrieval": retrieval_metrics(rows)}
    print_table("Retrieval (answerable questions)", results["retrieval"])

    if not args.retrieval_only:
        print(f"\nAnswering with top-{args.top_k} chunks, judging with {args.judge_model}...")
        run_answers(rows, args.top_k, args.judge_model)
        results["answers"] = answer_metrics(rows)
        print_table("Answers", results["answers"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mode = "retrieval" if args.retrieval_only else "full"
    name = f"{datetime.now():%Y%m%d-%H%M}_{Path(args.doc).stem}_c{args.chunk_size}-{args.overlap}_k{args.top_k}_{mode}"
    out = RESULTS_DIR / f"{name}.json"
    for r in rows:
        r.pop("sources")  # chunk text is large; pages are enough to inspect
    out.write_text(json.dumps({"settings": vars(args), "n_chunks": n_chunks, **results, "rows": rows},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
