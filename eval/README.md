# Evaluation

Measures how well the pipeline **finds the right page** (retrieval) and **answers from it** (generation), on a fixed set of questions about a long document.

## Document

*Pride and Prejudice* by Jane Austen, as typeset by [bookow.com](https://www.bookow.com/samplebooks.php) (sample book, **6x9 indented** version, 375 PDF pages).

The novel is in the public domain, but this PDF's layout belongs to bookow.com, so it is **not committed**. Download it with:

```bash
curl -L -o eval/docs/pride_and_prejudice.pdf \
  https://www.bookow.com/samplebooks/prideandprejudice/prideandprejudice_janeausten_6x9_indented.pdf
```

The question pages only match this exact file. It should have this SHA-256 checksum:
`f5493bbe25ecd63dffb8e7be0bc58005254cd0e1b4ba45c9f18b85c3a4878541`

Why this PDF: it's long (375 chunks instead of 5 for the sample spec), and its justified, ligature-heavy typesetting is a realistic stress test for text extraction.

## Questions

`datasets/pride_and_prejudice.jsonl` has one question per line:

```json
{"id": "q01", "question": "...", "answer": "reference answer", "pages": [8], "answerable": true, "type": "single"}
```

| `type` | Count | What it tests |
|---|---|---|
| `single` | 24 | One fact on one page, mostly worded differently from the book |
| `multi` | 5 | Answers that need 2–4 pages |
| `unanswerable` | 5 | Not in the book; the model should refuse |

- **`pages`** counts PDF pages from 1, the same way the extractor does: Chapter 1 is page 7. Any listed page counts as a hit (some facts run across a page break).
- Every gold page was checked by searching the extracted text.
- The model already knows this novel, so a correct answer doesn't prove the answer came from the document. That is what the **faithful** score checks.

## Metrics

**Retrieval** (answerable questions, no LLM, free):
- **hit@k**: share of questions where at least one of the top k chunks comes from a gold page.
- **MRR**: average of 1 / rank of the first gold chunk (1.0 = always ranked first).
- **p50 / p95 latency** of embedding the question and searching.

**Answers** (uses the Groq API):
- **correct / faithful**: graded 0/1 by `openai/gpt-oss-120b` (see `JUDGE_PROMPT` in `configs/prompts.py`). Correct means it has the reference's key facts. Faithful means every claim is supported by the retrieved chunks.
- **citation precision**: share of cited pages (`(p. N)`) that are gold pages.
- **false refusals**: answerable questions where the model said "I don't know based on this document".
- **refusal accuracy**: unanswerable questions where it correctly refused.

## Run

```bash
python -m eval.scripts.eval --retrieval-only   # free; ~4 min, mostly embedding the book
python -m eval.scripts.eval                    # full run, uses your Groq quota (LLM_API)
python -m eval.scripts.eval --limit 5          # quick check on the first 5 questions
python -m eval.scripts.eval --help             # chunk size, overlap, top-k, judge model
```

Each run is saved to `results/<date>_<doc>_c<chunk>-<overlap>_k<top-k>_<mode>.json` with the settings, metrics and every question's retrieved pages, answer and grader reasoning. Results are gitignored except `results/final.json`.

## Results

Chunk size 500 words, overlap 50, 375 chunks, `nomic-embed-text-v1.5`, top-4 chunks sent to the LLM.

| Change | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Baseline | 0.10 | 0.31 | 0.45 | 0.23 |
| Fix text extraction (`x_tolerance=1.5`, drop unmapped glyphs) | **0.28** | **0.55** | **0.62** | **0.43** |

**What the extraction fix changed:** with pdfplumber's default `x_tolerance=3`, the tight word spacing of justified lines made it glue whole lines into one token (`thistruthissowell(cid:320)xedintheminds`). The embedding model can't read those, so the right pages ranked low. Lowering the tolerance and removing unmapped glyph codes nearly doubled MRR, without changing the model or the retrieval code.

Answer quality (full run, after the fix):

| Correct | Faithful | Citation precision | False refusals | Refusal accuracy |
|---|---|---|---|---|
| 0.34 | 0.90 | 0.62 | 0.34 | **1.00** |

29 answerable and 5 unanswerable questions. The full run is in `results/final.json`.

**What this shows**
- **Grounding works.** The model refused all 5 unanswerable questions and stayed faithful to the context in 90% of answers, even though it knows this novel well.
- **Retrieval is the bottleneck.** The gold page was in the top 4 for 18 questions, and 10 of those were answered correctly. For the other 11 questions it never was, and none of those were answered correctly. Most got an honest "I don't know" rather than a made-up answer, which explains the high false-refusal rate.
- **Multi-page questions fail (0/5).** 4 chunks rarely cover 2–4 separate pages.
- **The grader is strict.** Answers that were right but incomplete (q06, q07, q13, q18) score 0, because they cite a nearby chunk that lacks the key sentence.

**Known gaps:** removing unmapped glyphs also removes the "fi"/"fl" ligatures this font draws as single glyphs ("first" becomes "rst"). The grader occasionally disagrees with itself: it marked one refusal unfaithful (m02).

**Next:** improve retrieval with smaller chunks, hybrid BM25 search and reranking, measured with this harness.
