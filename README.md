# Car RAG Evaluation

A retrieval-augmented generation (RAG) system for a fictional car company, built as a measurement-driven exercise: **measure first, diagnose why it fails, then improve step by step.**

The system answers customer questions in Hebrew from 16 company documents (technical specs, price list, warranty, service schedule, warning codes, service bulletins), and every claim in an answer must come with a quote that is verified against the source chunk.

> The project started from a course starter kit (documents, evaluation scripts, a working baseline). I implemented the retrieval improvements and the citation verifier, ran the evaluations, and wrote the analysis in [`REPORT.md`](REPORT.md).

## Results

15 golden questions, 13 of them with an expected answer in the data. Retrieval is measured with recall@3 and MRR.

| Version | recall@3 | MRR |
|---|---|---|
| Baseline (fixed-size chunks, vector search) | 6/13 | 0.37 |
| + Chunking by headings | 9/13 | 0.65 |
| + Hybrid search (vector + BM25, RRF) | 9/13 | 0.69 |
| + Metadata filter (drop superseded documents) | **11/13** | **0.76** |

End-to-end answers with verified citations: **13 / 15** correct.

## What I built

- **Heading-based chunking** (`rag/chunking.py`): one chunk per `##` section, each prefixed with a path line ("document title › section"). Tables stay whole and every chunk keeps the model name. This was the biggest improvement.
- **Hybrid search with Reciprocal Rank Fusion** (`rag/search.py`): merges semantic search and BM25 by rank instead of score. Fixes exact identifiers such as `RC-2025-07` that embeddings cannot tell apart.
- **Metadata filtering** (`rag/search.py`): removes chunks from documents marked `status: superseded`, so an old warranty policy no longer competes with the current one.
- **Citation verification** (`rag/answer.py`): checks that every quote appears word for word in the chunk it points to (whitespace-normalised), and that the chunk was actually sent to the model.
- **Prompt-injection hardening** (bonus): hidden HTML comments are stripped from chunks before they reach the model, and the prompt states that chunk text is data, not instructions.

## What the analysis showed

- Most failures were **chunking** problems: a fixed 350-character cut lost table rows and model names.
- **Hybrid search is a trade-off.** It fixed an identifier question but hurt a free-text one, because BM25 treats Hebrew forms with prefixes ("טיפול" / "לטיפול") as different words.
- **Old document versions are noise.** Filtering them out fixed the warranty question and also freed top-3 slots for an unrelated question.
- One question stays broken by design: the OF-V8 document was a **scanned PDF** whose text was never extracted. No retrieval change can fix missing data; the fix is OCR at ingestion. The system correctly answers that it does not have the information instead of inventing a value.
- With `k=3` the multi-source question fails; the needed chunks appear a little further down (it passes with `k=6`). On a corpus of only 68 chunks a large `k` makes the test too easy, so a small `k` is a better yardstick.

## Run it

```bash
pip install -r requirements.txt

python eval_retrieval.py --chunker headings --mode hybrid --current-only

# end-to-end answers (about one cent per run)
export ANTHROPIC_API_KEY="..."          # PowerShell: $env:ANTHROPIC_API_KEY = "..."
python eval_answers.py --chunker headings --mode hybrid --current-only
```

Embeddings run locally with `intfloat/multilingual-e5-small`, which supports Hebrew. API keys are read only from environment variables and are never stored in the code or in git.

## Project layout

```
data/                 company documents (Markdown + metadata)
golden.json           evaluation questions and expected answers
rag/                  loader, chunking, embeddings, search, answer
eval_retrieval.py     retrieval metrics (free, no LLM call)
eval_answers.py       answer metrics with citation checks
REPORT.md             diagnosis, results per version, and conclusions
```
