# Python Docs RAG Chatbot

Ask questions about Python, or about your own PDFs (lecture notes, textbooks), and get answers grounded in those documents, with numbered citations that link to the exact section or PDF page. Off-topic questions are refused instead of answered from the model's imagination.

**Stack:** Python · FastAPI · fastembed (ONNX embeddings) · ChromaDB · BM25 · pdfplumber · Groq (LLaMA 3.1) · React (Vite) · pytest · GitHub Actions

## How it works

```
Python docs (16 pages)                    your PDFs (backend/data/pdfs/)
   │  app/ingest.py                          │  app/pdf_ingest.py
   │  download, split by headings,           │  headings from font size and bold, paragraphs from
   │  keep code blocks whole                 │  vertical gaps, drop running headers/footers and page numbers
   ▼                                         ▼
chunks (≤150 words, "Page > Section" header, link to #section or to the PDF page)
   │  app/index.py    embed with bge-small, store in ChromaDB (cosine)
   ▼
question ──► hybrid search: vector (meaning) + BM25 (exact terms), merged with Reciprocal Rank Fusion
                │
                ├─ best similarity < MIN_SCORE ──► refuse (no LLM call)
                ▼
             top 4 chunks, numbered [1]..[4] ──► LLaMA 3.1 on Groq ──► answer with [n] citations
```

### What changed in v2, and why

| Problem in v1 | Fix in v2 |
| --- | --- |
| 500-word chunks, but all-MiniLM-L6-v2 only reads ~256 tokens, so most of each chunk was invisible to search | Chunks of at most 150 words, so the embedding sees all of it |
| Fixed windows cut through headings and code examples | Chunks follow the page's sections; code blocks stay whole; each chunk starts with "Page > Section" |
| 5 pages | The whole tutorial plus the built-in functions and exceptions reference |
| Pure vector search misses exact names (`enumerate`, `__init__`) | Hybrid search: vector + BM25 keyword search, merged with Reciprocal Rank Fusion |
| "Say you don't know" only in the prompt | A similarity threshold, tuned on labelled data, refuses before the LLM is called |
| No way to measure quality | 55 labelled questions + 12 off-topic ones; `eval/evaluate.py` reports hit@1, hit@3, MRR and latency |
| PyTorch install (>1 GB), UTF-16 requirements file | fastembed (ONNX) and a short UTF-8 `requirements.txt` |

### Reading PDFs

A PDF has no heading tags, only text drawn at positions in some font. `app/pdf_ingest.py` rebuilds the structure from what it can measure:

| Problem | How it's handled |
| --- | --- |
| Which lines are headings? | Body size = the font size most characters use. A short line ≥20% bigger, or a short fully-bold line, is a heading. A heading that wraps onto two lines is joined. |
| Where do paragraphs end? | A vertical gap bigger than 0.8 × the body size starts a new paragraph. |
| Running headers, footers, page numbers | Lines in the top or bottom 12% of the page that repeat on more than half the pages (digits ignored, so "Page 3 of 10" matches), and bare page numbers, are dropped. |
| Justified text has no space characters | Words are split at gaps over 1.5 points (pdfplumber's default of 3 glued "order in which" into "orderinwhich"). |
| Hyphenated line breaks | "re-" + "source" is rejoined into "resource". |
| Citations | Each section stays on one page, so a source reads "Deadlocks (p. 4)" and opens the PDF at page 4. |
| Scanned PDFs | They have no text layer; they're skipped with a message (OCR would be needed). |

## Evaluation

`python -m eval.evaluate` compares the original design with each improvement on the same questions. Results are written to [`backend/eval/results.md`](backend/eval/results.md).

## Run it

**Backend** (from `backend/`):
```bash
python -m venv venv
venv\Scripts\activate             # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env            # then put your Groq key in .env (macOS/Linux: cp)
                                  # optional: copy your PDFs into backend/data/pdfs/ (never committed)
python -m app.ingest              # 1. download and chunk the docs, and chunk every PDF
python -m app.index               # 2. embed and store them
python -m eval.evaluate           # 3. optional: measure retrieval quality
uvicorn app.main:app --reload     # 4. API at http://127.0.0.1:8000/docs
```

**Frontend** (from `frontend/`):
```bash
npm install
npm run dev                       # http://localhost:5173
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Status and number of indexed chunks |
| POST | `/api/ask` | `{question, history?}` → `{answer, sources: [{n, title, url}], refused}` |
| POST | `/api/ask/stream` | Same, as Server-Sent Events: sources first, then the answer token by token |
| GET | `/api/pdfs/{name}` | An indexed PDF, so citation links like `/api/pdfs/notes.pdf#page=4` open the right page (only files in `data/pdfs/`) |

## Tests

```bash
cd backend && python -m pytest -q
```
The tests use a fake embedding model and a fake LLM, so they run offline in about two seconds: chunking, PDF parsing (on small PDFs the tests build), hybrid ranking, the guardrail (refuses without calling the LLM), citations, follow-up questions, the API (including that the PDF route only serves files from data/pdfs/) and the evaluation metrics. CI runs them and the frontend build on every push.
