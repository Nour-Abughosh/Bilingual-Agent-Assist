import pytest
from qdrant_client import QdrantClient

from Embedding.embed_store import QDRANT_URL
from Retrieval.retrieval import analyze, has_exact_code_match, is_relevant, retrieve

try:
    QdrantClient(url=QDRANT_URL).get_collections()
    QDRANT_AVAILABLE = True
except Exception:
    QDRANT_AVAILABLE = False

pytestmark = pytest.mark.skipif(not QDRANT_AVAILABLE, reason="Qdrant is not running at " + QDRANT_URL)


def test_all_three_modes_return_results():
    for mode in ("vector", "keyword", "hybrid"):
        results = retrieve(mode, "How do I open an Orange Money wallet?", "en", top_k=5)
        assert len(results) > 0, mode


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        retrieve("not_a_real_mode", "test", "en")


def test_hybrid_results_have_no_rerank_score():
    # No reranker at all now, either language (see hybrid-results.md and
    # the note above RRF_K in retrieval.py) - every reranker tested was
    # either destructive (Arabic) or too slow for a live-call product
    # (26-43s/query, confirmed in production logs). hybrid results should
    # only ever carry fusion_score now, never rerank_score.
    for lang in ("en", "ar"):
        results = retrieve("hybrid", "test query", lang, top_k=5)
        assert all("rerank_score" not in r for r in results)


def test_keyword_query_normalization_matches_normalized_corpus():
    # محفظة (taa marbuta) vs محفظه (haa) - the corpus stores the haa form
    # after Task 1's normalize_arabic(). See arabic-keyword-notes.md.
    tokens = analyze("محفظة", "ar")
    assert tokens == ["محفظه"]


def test_exact_short_code_query_is_found_by_hybrid():
    # A short code that vector search alone ranks below a wrong short code
    # (see hybrid-results.md) - hybrid must still surface the right one.
    results = retrieve("hybrid", "*155*11#", "en", top_k=5)
    ids = [r["id"] for r in results]
    assert "en:help-center_short-codes:004" in ids


def test_bare_short_code_query_is_not_wrongly_refused():
    # Real bug, found by manual testing: a bare code like "*979#" carries
    # almost no natural-language content, so its vector-cosine gate score
    # (0.7954-0.8229, measured across several real codes) systematically
    # overlaps the off-topic range (0.7483-0.7992) and can land just under
    # the English threshold (0.82) even though hybrid retrieval already
    # finds the right chunk every time. has_exact_code_match() fixes this
    # by trusting a verbatim code match in the retrieved text - a rare,
    # distinctive token, unlike a raw BM25 score (which doesn't work here:
    # measured directly, "Who won the World Cup?" scored higher on BM25
    # than the real code "*979#" did).
    for code in ("*979#", "*949#", "*140#"):
        results = retrieve("hybrid", code, "en", top_k=5)
        assert is_relevant(code, "en", results), code


def test_exact_code_match_does_not_pass_a_fake_code():
    # A code-shaped but non-existent short code must not slip through just
    # because it looks like a real one - has_exact_code_match() only
    # trusts a verbatim match against real retrieved text.
    results = retrieve("hybrid", "*123456#", "en", top_k=5)
    assert not has_exact_code_match("*123456#", results)
