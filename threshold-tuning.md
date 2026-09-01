# Relevance Threshold Tuning

## Why this needs a per-language number, not one global cutoff

`retrieve("hybrid", ...)` in `Ingestion/retrieval.py` scores results differently
per language, by design, not by accident: English hybrid results are
reranked (Task 5 measured this genuinely helps English), so their score is
the cross-encoder's own relevance judgment - a raw, unbounded logit.
Arabic hybrid results are **not** reranked (Task 5 measured the reranker
actively destroys Arabic quality), so what's available instead is the RRF
fusion score - a rank-position score, not a judgment of relevance at all.
These are not just different scales; one signal turned out to be a poor
proxy for "is this actually relevant" and the other a good one, which only
became clear by measuring both, not by assuming "Arabic just needs a lower
number."

## Method

Two labelled sets per language, 10 queries each:
- **Good**: `Ingestion/retrieval_test_queries.py`'s real, paraphrased FAQ
  queries (already used for Task 5's evaluation).
- **Bad**: genuinely off-topic queries with nothing to do with Orange
  Jordan or telecom at all (capital of France, baking a cake, the World
  Cup, etc.), same list translated into both languages.

For each query, ran `retrieve("hybrid", ...)` and recorded the top result's
score.

## English: the reranker score separates cleanly

| | Min | Max |
|---|---|---|
| Good queries (rerank_score) | 1.11 | 8.99 |
| Off-topic queries (rerank_score) | -11.18 | -7.95 |

Zero overlap, a roughly 9-point gap on either side of 0. **Threshold: `0.0`**
- the reranker's own natural decision boundary (it's trained so that
positive scores correspond to relevant pairs), chosen instead of an
arbitrary number picked to fit this specific sample.

## Arabic: the fusion score doesn't separate at all - a real finding, not a footnote

| | Min | Max |
|---|---|---|
| Good queries (fusion_score) | 0.0317 | 0.0328 |
| Off-topic queries (fusion_score) | 0.0164 | **0.0328** |

The off-topic maximum ties the good queries' typical value. RRF's
rank-based score reflects "how highly ranked among whatever came back," not
"how relevant in absolute terms" - vector and keyword search always return
*something* as their top match, relevant or not, so a rank-position score
can't distinguish a strong match from the best of a bad lot. **No threshold
on `fusion_score` would work for Arabic** - this was tested, not assumed,
and it's the reason the design changed rather than just picking a very low
number and hoping.

**Fix: check the underlying vector cosine score instead**, fetched with a
dedicated `vector_search_chunks(query, lang, top_k=1)` call
(`best_relevance_score()` in `retrieval.py`):

| | Min | Max |
|---|---|---|
| Good queries (vector cosine) | 0.7945 | 0.8894 |
| Off-topic queries (vector cosine) | 0.7161 | 0.8128 |

Better, not perfect - the two ranges still overlap between 0.7945 and
0.8128. **Threshold: `0.80`**, chosen at the point that misclassifies only
1 of the 20 queries (a good query landing just below the line). That one
miss is `كيف بلغي اشتراك نغمة دندنة؟` - the same Dandana query already
flagged in `hybrid-results.md` as having borderline retrieval (its correct
chunk ranks 2nd there too, barely behind an unrelated one). Not a new
problem introduced by thresholding; the same underlying retrieval
weakness showing up in a second measurement.

## Summary

| Language | Signal used | Threshold | Separation on test set |
|---|---|---|---|
| English | `rerank_score` (cross-encoder) | `0.0` | 20/20 (perfect) |
| Arabic | `vector` cosine (not `fusion_score`) | `0.80` | 19/20 |

`RELEVANCE_THRESHOLDS = {"en": 0.0, "ar": 0.80}` in `Ingestion/retrieval.py`.
Below threshold, `/ask` routes to the refusal prompt
(`prompts/refusal_en.txt` / `refusal_ar.txt`) instead of generating from
weak or fabricated-looking context - see `edge-cases.md` for what that
produces in practice.

## A caveat observed after wiring this in

The threshold is a necessary check, not a sufficient one. Testing the
dialect/Arabizi set (`dialect-tests.md`) surfaced queries that scored
*above* 0.80 - passed the relevance gate - where the retrieved chunk still
wasn't the right one for the specific question asked. In those cases the
system didn't hallucinate: the RAG prompt's own "answer only from context"
instruction caught it and the model said the documentation didn't cover
the question, correctly, even though the threshold alone would have let it
through. The threshold and the prompt-level grounding are two independent
safety nets, not one mechanism with a backup - this project ended up
needing both.
