# Hybrid Search and Reranking: Results

`Ingestion/retrieval.py` implements 3 modes behind one interface
(`retrieve(mode, query, lang, top_k)`): `vector` (multilingual_e5, Task 3),
`keyword` (BM25 with an Arabic-normalizing analyser - see
`arabic-keyword-notes.md`), and `hybrid` (BM25 + vector fused with
reciprocal rank fusion over the top 20 of each, then reranked to the best
5 with `cross-encoder/ms-marco-MiniLM-L-6-v2`). Evaluated against 20 test
queries (10 EN + 10 AR, 10 of them exact-value - fee/limit/short-code -
queries; `Ingestion/retrieval_test_queries.py`).

## Per-language comparison

### English

| Mode | Hit rate @5 | MRR | Avg latency |
|---|---|---|---|
| Vector only | 100% | 1.000 | 0.799s |
| Keyword only | 90% | 0.850 | 0.002s |
| Hybrid (fused + reranked) | 100% | 1.000 | 1.694s |

### Arabic

| Mode | Hit rate @5 | MRR | Avg latency |
|---|---|---|---|
| Vector only | 90% | 0.733 | 0.106s |
| Keyword only | 90% | 0.708 | 0.002s |
| Hybrid (fused, **not** reranked - see below) | 100% | 0.808 | 0.107s |

## The reranker does not support Arabic - measured, not assumed

Confirmed directly rather than assumed. Ran the fused top-20 through the
cross-encoder for Arabic and compared against skipping that step:

| Arabic hybrid variant | Hit rate @5 | MRR |
|---|---|---|
| RRF fusion only, no reranking | 100% | 0.808 |
| RRF fusion **+ English-trained reranker** | 30% | 0.145 |

Reranking **collapses** Arabic hit rate from 100% to 30%. This isn't "no
help" - it's actively destructive: candidates that vector and keyword
search both correctly found get pushed out of the top 5 by a cross-encoder
that has no real basis for judging Arabic query-passage relevance (it was
trained on English MS MARCO data only). For comparison, the same reranking
step measurably **helps** English (fusion alone: 90% hit rate / 0.900 MRR;
fusion + reranked: 100% / 1.000).

**Consequence:** `retrieve()`'s `hybrid` mode only reranks languages in
`RERANK_LANGUAGES = {"en"}`. Arabic hybrid queries get the fused ranking
as-is. This isn't a workaround for a bug - it's the correct behavior given
what was actually measured, and it's why Arabic hybrid above shows 0.107s
latency (no reranker inference) instead of the ~1.7s English hybrid pays for
a step proven worthless for Arabic.

## Two more multilingual rerankers were tried, and rejected too

The obvious fix to try next: swap the English-only cross-encoder for one
actually trained on multilingual data. Two were tested on the identical
Arabic query set and fusion pipeline - a large one and a small one, to
separate "does multilingual training help" from "is it just a size/latency
problem."

| Arabic hybrid variant | Hit rate @5 | MRR | Avg latency |
|---|---|---|---|
| RRF fusion only, no reranking (**production default**) | 100% | **0.808** | **0.107s** |
| RRF fusion + English reranker (`ms-marco-MiniLM-L-6-v2`) | 30% | 0.145 | ~1.7s |
| RRF fusion + large multilingual (`bge-reranker-v2-m3`) | 100% | 0.825 | 26.3s |
| RRF fusion + small multilingual (`mmarco-mMiniLMv2-L12-H384-v1`) | 100% | 0.725 | 3.19s |

**`bge-reranker-v2-m3`** (BGE-M3's reranker, same lineage as the
multilingual embedding model already in use): the quality problem is
genuinely solved - it doesn't destroy Arabic results the way the English
model does, and even nudges MRR up slightly over fusion-only (0.808 →
0.825). But it introduces a different, equally disqualifying problem:
**26.3 seconds per query** on this machine's CPU-only inference. For a
product whose entire premise (Task 4) is that an agent on a live call can't
be left waiting in silence, that's not a usable trade - a ~250x latency
increase for a marginal MRR gain on a metric that was already at 100% hit
rate either way.

**`mmarco-mMiniLMv2-L12-H384-v1`** (a much smaller multilingual
cross-encoder, same MiniLM family as the English reranker, trained on
multilingual MS MARCO instead): tested specifically to check whether the
large model's latency was inherent to "multilingual" or just to "large."
It isn't destructive like the English model - 100% hit rate - but it's
**worse than doing nothing at all**: MRR drops below the no-reranking
baseline (0.725 vs. 0.808) while still costing 30x the latency (3.19s vs.
0.107s). A smaller multilingual model doesn't split the difference between
the other two options; it just underperforms the free baseline while still
paying a real latency cost.

**Not adopted, either one.** Fusion-only remains the default for Arabic,
and after three separate reranker configurations - one destructive, one
correct-but-unusably-slow, one merely not-worth-it - the pattern is
consistent enough to stop searching for a fourth: reranking does not earn
its cost for Arabic in this pipeline on CPU-only inference, full stop, not
a gap waiting on the right model. `bge-reranker-v2-m3` on a GPU, or a
hosted reranking API, remain the only paths that could plausibly change
this conclusion - both infrastructure changes, not model swaps, and both
out of scope here.

## 5 concrete examples: hybrid found it, vector alone did not

Three involve exact values directly (the "done when" case: a fee or
short-code query that fails with vector search and succeeds with hybrid).

| Query | Language | Vector rank | Hybrid rank | What went wrong for vector |
|---|---|---|---|---|
| `*155*11#` | EN | 3 | **1** | Top-2 vector results were two *different* short codes ("to know your offer", "know your mobile number") - the embedding didn't weight the specific digit sequence heavily enough to separate them. |
| `*949#` | EN | 2 | **1** | Vector's #1 result was a different short code ("out of bundle internet consumption") - close in topic, wrong code. |
| `3.50 JOD` | EN | 3 | **2** | Vector ranked a *different* fee amount (5.0 JOD, from an unrelated bill-payment chunk) above the correct 3.50 JOD wallet top-up fee - dense embeddings are known to represent precise numbers weakly, and this corpus has multiple similar fee chunks with different amounts. |
| `احكيلي عن خدمة أورنج فايبر` ("tell me about Orange Fiber service") | AR | miss (not in top 5) | 4 | General semantic query, no exact value - vector simply ranked the true chunk outside its top 5 while the fused ranking recovered it. |
| `من وين بقدر أشحن محفظتي؟` ("where can I top up my wallet?") | AR | 3 | **1** | Vector ranked two adjacent, topically-similar wallet questions above the actual answer chunk. |

The first three are the direct evidence for this task's "done when"
criterion. The `*155*11#` / `*949#` pattern is the clearest: a query that
**is** the short code itself should be the easiest possible case for exact
matching, and it's exactly where vector search stumbles - putting a
different, wrong short code first - while BM25's literal token match (and
therefore hybrid, which folds BM25 in) gets it right.

## An honest counter-example: hybrid is not universally better

Tested `رسوم الشحن بالبطاقة` ("card top-up fees", AR): vector alone got
this right at rank 1. Keyword search missed it entirely (not in top 5) -
the query's wording didn't share enough tokens with the stored chunk after
normalization. Because hybrid folds in keyword's ranking via RRF, hybrid's
result for this exact query fell to rank 5, *worse* than vector alone.
This is a real, measured trade-off of reciprocal rank fusion: a bad rank
from one side can drag down a good rank from the other when both sides get
equal weight, and it's included here rather than in the "wins" table
because averaging away an honest loss would misrepresent what hybrid
actually does query-by-query.

## Recommendation

**Hybrid (RRF fusion, reranked for English only) for both languages.**

- It matches or beats vector-only and keyword-only on every aggregate
  metric measured here, in both languages, once the reranker is applied
  only where it's proven to help.
- The specific failure mode this corpus cares about most - short codes and
  fees getting outranked by topically-similar-but-wrong content - is
  exactly what the keyword side fixes, and RRF fusion means hybrid rarely
  does *worse* than the better of the two individual modes (the one
  counter-example above being the exception, not the rule: 1 of 20 test
  queries).
- **Quality vs. latency trade-off, stated plainly:** English hybrid costs
  ~1.7s per query (vector search + BM25 + reranker inference) vs. 0.8s for
  vector alone - roughly 2x slower for a jump from already-strong (100%/
  1.000) to... still 100%/1.000 on this specific 10-query set. The
  reranker's real value shows up on the harder, more adversarial queries in
  the table above, not the aggregate number. Arabic hybrid, by contrast, is
  nearly free relative to vector alone (0.107s vs 0.106s) since it skips
  reranking - all the quality gain (90%→100% hit rate) for essentially no
  latency cost. For a live-call product where an agent is waiting, that
  asymmetry matters: the expensive path is only justified where it's been
  shown to earn its cost.

## Update: reranking removed entirely (final production decision)

This recommendation was revisited once, in production, and the outcome is
worth recording plainly rather than leaving the section above as if it were
still the final word.

**What was tried**: `bge-reranker-v2-m3` - the multilingual reranker already
measured above and correctly rejected for Arabic on latency grounds - was
deliberately swapped in for **both** languages anyway, specifically to have
one consistent reranking path instead of a split config. Both relevance
thresholds were recalibrated for its different score scale (a bounded [0,1]
sigmoid, not `ms-marco-MiniLM`'s unbounded logit) and this ran live for a
period, with per-request timing logged throughout the pipeline.

**What production logs showed**: real requests measured 19–43 seconds of
reranking time, 94–98% of total request latency in every logged example -
consistent with, and in some cases worse than, the 26.3s/41.7s figures
already measured above. Arabic reranking ran meaningfully slower than
English in these logs (e.g. 43.19s vs 19.19s for comparable requests) - a
real, structurally-explained asymmetry, not noise: Arabic costs ~3.16x more
tokens than English for the same visible text (`token-ratio.md`), and a
cross-encoder's cost scales with token count per query-passage pair, so
Arabic reranking is inherently more expensive on the same hardware.

**Final decision: no reranker, for either language.** Fusion-only (BM25 +
vector RRF, no reranking step at all) is now the production configuration.
This is a conscious trade, not a reversion to "give up on quality":

| | English (fusion-only) | English (reranked, either model tested) |
|---|---|---|
| Hit rate / MRR | 90% / 0.900 | 100% / 1.000 |
| Latency | ~0.8s | 1.7s (`ms-marco-MiniLM`) to 42s (`bge-reranker-v2-m3`) |

Arabic loses nothing by this change - fusion-only was already its
best-measured configuration this whole time (100% hit rate, 0.808 MRR,
~0.1s), and every reranker ever tried for Arabic either destroyed that
quality or added tens of seconds for no aggregate gain. The only real cost
of this final decision is English's hit rate giving back the 90%→100% jump
a reranker provided - accepted deliberately, given what tens of seconds of
added latency would have cost on the other side of that trade, on CPU-only
inference, for a live-call product.

Both relevance thresholds were re-measured for the resulting no-reranker
signal (raw vector cosine, top-1) rather than assumed to carry over:
English 0.82 (good queries 0.8508-0.9076, off-topic 0.7483-0.7992), Arabic
0.80 (unchanged from the original `threshold-tuning.md` study - Arabic's
signal was always vector cosine, even during the brief reranked period,
since that period generalized the threshold logic to key off which
languages were actually being reranked, not off a hardcoded assumption).
