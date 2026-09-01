# Bilingual Agent Assist — RAG Pipeline

A bilingual (English/Arabic) retrieval-augmented question-answering service for
Orange Jordan's contact-center agents. Given a question in either language, it
retrieves the relevant support documentation, decides whether the retrieval is
actually good enough to answer from, and streams back a grounded answer in the
same language — or a clear refusal if it isn't covered.

Built as six sequential tasks, each backed by measured evidence rather than
assumptions about what "should" work. The measurements and the reasoning
behind each decision live in the `.md` files at the project root (see
[Design notes](#design-notes) below) — this README covers how to run it and
where things are.

## Architecture

```
corpus/ (HTML/DOCX/PDF)
    │
    ▼
Ingestion/ingest.py        Task 1 — extraction, Arabic normalization,
                            bidi fixes, idempotent record IDs
    │
    ▼
ingested_records.json      one JSON record per document section
    │
    ▼
Chunking/chunking.py       Task 2 — structure-based chunking
    │
    ▼
Embedding/embed_store.py   Task 3 — embeds chunks, stores in Qdrant
    │
    ▼
Retrieval/retrieval.py     Task 5 — BM25 + vector hybrid search (RRF),
                            no reranking (see below), per-language
                            relevance thresholds
    │
    ▼
api/app.py                 Task 4 + 6 — POST /ask: retrieves, checks
                            relevance, streams an LLM answer or refuses
```

- **Vector store**: [Qdrant](https://qdrant.tech/), running as its own container.
- **Embedding model**: `intfloat/multilingual-e5-base` (chosen over an
  English-only model and a hosted OpenAI model — see `embedding-comparison.md`).
- **Reranker**: none — deliberately removed. Every reranker tested (English-only
  and three multilingual candidates, including a period running
  `bge-reranker-v2-m3` in production for both languages) either destroyed
  Arabic quality or cost 26–43s/query on CPU-only inference, confirmed
  directly in production logs. Fusion-only (BM25 + vector RRF) trades a
  modest English quality drop (100%→90% hit rate) for both languages
  answering in well under a second instead of tens of seconds. See
  `hybrid-results.md` for the full measured journey.
- **LLM**: served via Groq's OpenAI-compatible API (`MODEL_NAME` env var,
  defaults to a Qwen model), used only to compose the final answer from
  retrieved context — never to decide what's relevant.

## Project layout

| Path | Purpose |
|---|---|
| `Ingestion/` | Task 1: corpus extraction and normalization |
| `Chunking/` | Task 2: chunking strategies and comparison |
| `Embedding/` | Task 3: embedding models and Qdrant storage |
| `Retrieval/` | Task 5: hybrid search, RRF fusion, reranking, thresholds |
| `api/` | Task 4/6: the FastAPI `/ask` service and language detection |
| `prompts/` | RAG-answer and refusal prompt templates, en/ar |
| `corpus/` | Raw source documents (not needed at API runtime) |
| `scripts/` | Manual inspection tools (`try_retrieval.py`, `view_chunks.py`) |
| `tests/` | Pytest suite (31 tests) covering every task |
| `*.md` | Design notes and measured results per task (see below) |

## Running it

### Docker (recommended)

Brings up Qdrant and the API together, with container-to-container
networking already wired up:

```bash
docker compose up -d --build
```

- API: `http://localhost:8000` (docs at `/docs`, though Swagger can't render
  the streaming response body — see note below)
- Qdrant: `http://localhost:6333`

Requires a `.env` file in the project root (see [Configuration](#configuration)).
Model weights are cached in a named volume (`hf_cache`) so they only download
once, on first request.

### Local (bare metal)

```bash
python -m venv .venv
.venv/Scripts/activate          # .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# Qdrant still needs to run somewhere reachable at QDRANT_URL:
docker run -p 6333:6333 qdrant/qdrant

uvicorn api.app:app --reload
```

### Rebuilding the data pipeline

The API reads `ingested_records.json` at startup; it doesn't re-run ingestion.
To rebuild it from the corpus:

```bash
python Ingestion/ingest.py
python Embedding/embed_store.py   # embeds and upserts into Qdrant
```

### Tests

```bash
python -m pytest tests/ -q
```

## Configuration

Environment variables (set via `.env`, loaded automatically):

| Variable | Required | Purpose |
|---|---|---|
| `LLAMA_API_KEY` | Yes | Groq API key used for the answer-generation LLM |
| `MODEL_NAME` | No | Overrides the default LLM (`qwen/qwen3.6-27b`) |
| `QDRANT_URL` | No | Defaults to `http://localhost:6333`; Docker Compose overrides this to `http://qdrant:6333` for container-to-container networking |
| `OPENAI_API_KEY` | No | Only needed to re-run the OpenAI embedding comparison in `Embedding/embed_store.py` |

## API

### `POST /ask`

```json
{ "question": "How do I check my data balance?", "top_k": 5 }
```

Streams newline-delimited JSON (`application/x-ndjson`) — one JSON object per
line: a `meta` event (detected language, retrieved sources, relevance score),
then a `token` event per generated token, then a final `done` event with the
full answer and token cost. This is why Swagger UI shows a "can't parse JSON"
raw-response fallback when testing `/ask` there — its viewer expects one JSON
document, not a stream of them. The data is correct; test with `curl` or a
client that reads the stream line-by-line instead.

## Design notes

Each task's reasoning, measurements, and trade-offs are documented in the
root-level `.md` files rather than in code comments:

- `ingestion-issues.md`, `arabic-normalisation.md`, `bidi-check.md` — Task 1
- `chunking-comparison.md`, `token-ratio.md` — Task 2
- `embedding-comparison.md`, `cross-language.md` — Task 3
- `ask-examples.md` — Task 4
- `hybrid-results.md` — Task 5 (including the Arabic reranker investigation)
- `edge-cases.md`, `dialect-tests.md`, `language-detection.md`, `threshold-tuning.md` — Task 6
- `arabic-keyword-notes.md` — BM25 keyword search notes for Arabic
