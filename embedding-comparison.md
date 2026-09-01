# Embedding Model Comparison

Three models compared on the same 430 chunks (Task 2's chosen structure-based
strategy, from `ingested_records.json`), each stored in its own Qdrant
collection (`Ingestion/embed_store.py`). Retrieval quality measured with the
10 English + 10 Arabic test queries in `Ingestion/test_queries.py` - each a
natural paraphrase of a real FAQ question, not copied verbatim, so the test
actually exercises semantic matching rather than a near-exact string match.

| Model | Type | Purpose |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | English-focused, local | establish whether it fails/degrades on Arabic |
| `intfloat/multilingual-e5-base` | Multilingual, local | the realistic choice |
| OpenAI `text-embedding-3-small` | Hosted API | the paid baseline |

**Status: the hosted model is not yet run.** `OPENAI_API_KEY` isn't set in
this environment yet; `embed_store.py`'s `embed_openai()` raises a clear,
caught error and the pipeline reports `SKIPPED` rather than fabricating
numbers. This document will be updated with real OpenAI numbers once a key
is available - the two local models below are complete, real measurements.

## Dimension, index size, embedding time, cost

| Model | Dimensions | Points stored | Estimated vector size | Embed time (430 chunks) | Cost |
|---|---|---|---|---|---|
| MiniLM (English) | 384 | 430 | 660,480 bytes (~645 KB) | 17.5 s | $0.00 (local) |
| Multilingual E5 | 768 | 430 | 1,320,960 bytes (~1.29 MB) | 106.4 s | $0.00 (local) |
| OpenAI text-embedding-3-small | 1536 | - | - | - | pending API key |

E5 takes ~6x longer to embed the same 430 chunks than MiniLM on this
machine (CPU-only) - expected, since it's a larger model producing 2x the
vector dimensions. Estimated vector size is `points x dim x 4 bytes`
(float32); actual on-disk index size in Qdrant is somewhat larger due to
HNSW graph overhead and payload storage, but this is the right order of
magnitude for planning.

## Retrieval quality: 10 English queries

| Model | Hit rate @ top-5 | Mean reciprocal rank |
|---|---|---|
| MiniLM (English) | 100% (10/10) | 0.95 |
| Multilingual E5 | 100% (10/10) | 1.00 |

Both models handle English essentially perfectly - MiniLM's one non-#1 hit
was still a correct match at rank 2 (a credit-card query briefly outranked
by an unrelated Orange Money chunk mentioning cards).

## Retrieval quality: 10 Arabic queries

| Model | Hit rate @ top-5 | Mean reciprocal rank |
|---|---|---|
| MiniLM (English) | **0% (0/10)** | **0.00** |
| Multilingual E5 | 90% (9/10) | 0.73 |

This is the headline finding. MiniLM doesn't just perform worse on Arabic -
**it fails completely**. Every single Arabic test query's correct chunk was
absent from the top 5 results entirely; the model retrieved unrelated Arabic
content instead (e.g. a query asking how to top up an Orange Money wallet
returned a chunk about something else in the same document, not because it
understood the topic, but because MiniLM has effectively no semantic
representation for Arabic text - the ranking it produces for Arabic queries
is close to noise).

Multilingual E5 got 9 of 10 exactly right, with the one miss (a Fiber
question) still landing on a closely-related chunk from the same document
(the page's intro blurb instead of the specific FAQ answer) rather than
something unrelated - a near-miss, not a failure.

## Proof the index survives `docker compose down` / `up`

Recorded point counts, then ran `docker compose down` (removes the
container, keeps the named `qdrant_data` volume) followed by
`docker compose up -d` (fresh container, same volume):

| Collection | Before `down` | After `up` |
|---|---|---|
| `agent_assist_minilm_en` | 430 points | 430 points |
| `agent_assist_multilingual_e5` | 430 points | 430 points |

Identical counts before and after a full container removal and recreation -
the named volume in `docker-compose.yml` is doing its job; the index isn't
tied to the container's lifecycle.

## Why an English-only embedding model is not usable for this product

With actual numbers: **0% hit rate on Arabic queries, vs. 100% on English,
from the same model on the same corpus.** This isn't a "degrades somewhat"
result - contact-center agents asking Arabic questions (the majority of this
product's real usage, per the project's own framing) would get essentially
random retrieval results from an English-only embedding model. Since
Task 4's `/ask` endpoint has to answer in the query's language and cite a
real source, feeding it a wrong or unrelated chunk isn't a quality
degradation, it's the exact failure mode Task 6 exists to prevent (a
confident wrong answer reaching a real customer) - except here it would
happen on essentially *every* Arabic query, not as an edge case.

Multilingual E5, in contrast, loses only ~10 points of hit rate and ~0.27 of
MRR going from English to Arabic - a real but much smaller gap, and the kind
of gap hybrid search and reranking (Task 5) can meaningfully close. See
`cross-language.md` for what happens when a query and its correct answer are
in *different* languages.
