import logging
import re
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

from Embedding.embed_store import load_chunks, search as vector_search
from Ingestion.ingest import normalize_arabic
from config import EMBEDDING_MODEL, TOP_K
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RRF_K = 60  # standard reciprocal-rank-fusion constant

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def analyze(text: str, lang: str) -> list[str]:
    """The keyword analyser. Arabic text goes through the exact same
    normalize_arabic() used at ingestion (alef forms, taa marbuta, tatweel,
    diacritics, digits) before tokenizing - if the query and the indexed
    text were normalized differently, a query typed with e.g. a hamza-alef
    would silently fail to match content stored with the bare alef, with no
    error, just empty results. Same function, same rules, both sides."""
    if lang == "ar":
        text = normalize_arabic(text)
    else:
        text = text.lower()
    return _TOKEN_RE.findall(text)


class KeywordIndex:
    def __init__(self, chunks: list[dict], lang: str):
        self.lang = lang
        self.chunks = [c for c in chunks if c["metadata"]["language"] == lang]
        tokenized = [analyze(c["text"], lang) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int) -> list[tuple[dict, float]]:
        tokens = analyze(query, self.lang)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(zip(self.chunks, scores), key=lambda x: -x[1])
        return ranked[:top_k]


_keyword_index_cache: dict[str, KeywordIndex] = {}


def get_keyword_index(lang: str) -> KeywordIndex:
    if lang not in _keyword_index_cache:
        _keyword_index_cache[lang] = KeywordIndex(load_chunks(), lang)
    return _keyword_index_cache[lang]


def keyword_search(query: str, lang: str, top_k: int = 5) -> list[dict]:
    t0 = time.time()
    index = get_keyword_index(lang)
    results = index.search(query, top_k)
    filtered = [
        {"id": c["id"], "text": c["text"], "metadata": c["metadata"], "score": float(score)}
        for c, score in results
        if score > 0  # BM25 gives 0 to chunks sharing no tokens with the query - not a real match
    ]
    logger.info("keyword_search lang=%s top_k=%d results=%d %.3fs", lang, top_k, len(filtered), time.time() - t0)
    return filtered


_TRAILING_PUNCT_RE = re.compile(r"[?!.,؟،]+$")


def normalize_query_for_embedding(text: str) -> str:
    """Lowercasing and a trailing "?" each measurably shift the embedding -
    up to ~2-3% cosine drift for this exact query text, enough on their own
    to flip a relevance-threshold decision for a query sitting close to the
    cutoff (e.g. 0.805 vs a 0.80 threshold - see threshold-tuning.md and the
    "same question, different answer" investigation this fixes). Applied to
    the query only, not to how chunks were embedded/indexed - re-typing the
    same question with different capitalization or punctuation should not
    change whether it's judged relevant."""
    return _TRAILING_PUNCT_RE.sub("", text.strip()).lower()


def vector_search_chunks(query: str, lang: str, top_k: int = TOP_K, embedding_model: str | None = None) -> list[dict]:
    t0 = time.time()
    embedding_model = embedding_model or EMBEDDING_MODEL
    query = normalize_query_for_embedding(query)
    results = vector_search(embedding_model, query, top_k=top_k, language=lang)
    logger.info("vector_search lang=%s top_k=%d results=%d %.3fs", lang, top_k, len(results), time.time() - t0)
    return [
        {"id": r.payload.get("record_id"), "text": r.payload.get("text"), "metadata": r.payload, "score": r.score}
        for r in results
    ]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def retrieve(mode: str, query: str, lang: str, top_k: int = TOP_K, embedding_model: str | None = None) -> list[dict]:
    """The one interface. mode is 'vector', 'keyword', or 'hybrid'.
    'hybrid_no_rerank' is still accepted as a synonym for 'hybrid' - no
    reranking ever happens now (see the note above RRF_K), so the two modes
    are identical, but the alias is kept so nothing calling it explicitly
    breaks."""
    if mode == "vector":
        return vector_search_chunks(query, lang, top_k, embedding_model)

    if mode == "keyword":
        return keyword_search(query, lang, top_k)

    if mode in ("hybrid", "hybrid_no_rerank"):
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=2) as executor:
            vector_future = executor.submit(vector_search_chunks, query, lang, top_k=20, embedding_model=embedding_model)
            keyword_future = executor.submit(keyword_search, query, lang, top_k=20)
            vector_candidates = vector_future.result()
            keyword_candidates = keyword_future.result()


        by_id = {c["id"]: c for c in vector_candidates + keyword_candidates}
        fused_scores = reciprocal_rank_fusion(
            [[c["id"] for c in vector_candidates], [c["id"] for c in keyword_candidates]]
        )
        top20_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:20]
        top20 = [{**by_id[i], "fusion_score": fused_scores[i]} for i in top20_ids]
        logger.info(
            "hybrid fusion lang=%s vector=%d keyword=%d fused=%d %.3fs",
            lang, len(vector_candidates), len(keyword_candidates), len(top20), time.time() - t0,
        )
        return top20[:top_k]

    raise ValueError(f"unknown mode: {mode!r}")



def retrieve_timed(mode: str, query: str, lang: str, top_k: int = 5) -> tuple[list[dict], float]:
    t0 = time.time()
    results = retrieve(mode, query, lang, top_k)
    elapsed = time.time() - t0
    return results, elapsed


def evaluate_mode(mode: str, lang: str, queries: list[dict], top_k: int = 5) -> dict:
    """hit rate @ top_k and MRR against a labelled query set, split out by
    whether the query's answer is an exact value (fee/limit/short code) or
    not - that split is the whole point of Task 5."""
    rows = []
    latencies = []
    for q in queries:
        results, elapsed = retrieve_timed(mode, q["query"], lang, top_k)
        latencies.append(elapsed)
        ids = [r["id"] for r in results]
        rank = ids.index(q["expected_id"]) + 1 if q["expected_id"] in ids else None
        rows.append({"query": q["query"], "expected_id": q["expected_id"], "has_exact_value": q["has_exact_value"], "rank": rank})

    def summarize(subset: list[dict]) -> dict:
        if not subset:
            return {"count": 0, "hit_rate": None, "mrr": None}
        hits = sum(1 for r in subset if r["rank"])
        mrr = sum(1 / r["rank"] if r["rank"] else 0 for r in subset) / len(subset)
        return {"count": len(subset), "hit_rate": hits / len(subset), "mrr": mrr}

    return {
        "mode": mode,
        "lang": lang,
        "overall": summarize(rows),
        "exact_value_only": summarize([r for r in rows if r["has_exact_value"]]),
        "non_exact_only": summarize([r for r in rows if not r["has_exact_value"]]),
        "avg_latency_sec": sum(latencies) / len(latencies),
        "rows": rows,
    }


# Relevance thresholds - both languages now check the same signal: a
# dedicated vector-cosine top-1 lookup, since neither is reranked anymore
# (no rerank_score field exists to check instead). Arabic's 0.80 is the
# original threshold-tuning.md number - that study always used vector
# cosine for Arabic (it was never reranked, even before the brief
# bge-reranker-v2-m3 experiment), so it's unaffected by removing reranking
# and didn't need re-measuring. English's 0.82 is a fresh measurement -
# English never had a vector-cosine threshold before, since it always had
# some reranker's score to check instead. Measured the same way as the
# original study (10 real queries vs 5 genuinely off-topic ones): good
# 0.8508-0.9076, off-topic 0.7483-0.7992 - clean separation, ~0.05 gap.
# Landing close to Arabic's 0.80 isn't a coincidence: both now check the
# exact same signal (multilingual-e5-base cosine similarity), just over a
# different-language query set.
RELEVANCE_THRESHOLDS = {
    "multilingual_e5": {"en": 0.82, "ar": 0.80},
    "globitel_bge": {"en": 0.62, "ar": 0.575},
}


def best_relevance_score(query: str, lang: str, hybrid_results: list[dict], embedding_model: str | None = None) -> float:
    """Neither language is reranked, so there's no rerank_score field to
    trust - both fall back to a dedicated vector-cosine top-1 lookup. Takes
    hybrid_results for interface compatibility with callers built when this
    used to branch per language; it's unused now."""
    vec = vector_search_chunks(query, lang, top_k=1, embedding_model=embedding_model)
    return vec[0]["score"] if vec else 0.0



_SHORT_CODE_RE = re.compile(r"[*#]\d[\d*#]*[*#]")


def has_exact_code_match(query: str, hybrid_results: list[dict]) -> bool:
    """A bare short-code query (e.g. "*979#") systematically scores below
    the vector-cosine relevance threshold - measured directly: real Orange
    codes landed at 0.7954-0.8229, overlapping the off-topic range
    (0.7483-0.7992), because a short code carries almost no natural-language
    content for the embedding to work with, even though hybrid retrieval
    correctly finds the right chunk for it every time. A raw BM25 score
    doesn't safely fix this either - measured directly, "Who won the World
    Cup?" scored HIGHER on BM25 (7.59) than the real code "*979#" (6.16), so
    a generic keyword-score threshold would let off-topic queries through
    too. What's actually safe: whether the exact code string in the query
    appears verbatim in the retrieved text - a rare, distinctive token, not
    a common word, so it doesn't share BM25's false-positive risk. A
    code-shaped but fake query (e.g. "*123456#") still correctly fails this,
    since that string won't appear in any real chunk."""
    codes = _SHORT_CODE_RE.findall(query)
    if not codes:
        return False
    return any(code in r["text"] for code in codes for r in hybrid_results)


def is_relevant(query: str, lang: str, hybrid_results: list[dict], embedding_model: str | None = None) -> bool:
    from config import EMBEDDING_MODEL
    embedding_model = embedding_model or EMBEDDING_MODEL
    score = best_relevance_score(query, lang, hybrid_results, embedding_model=embedding_model)
    thresholds = RELEVANCE_THRESHOLDS[embedding_model]
    threshold = thresholds.get(lang, thresholds["en"])
    return score >= threshold or has_exact_code_match(query, hybrid_results)
