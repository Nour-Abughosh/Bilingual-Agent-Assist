import pytest
from qdrant_client import QdrantClient

from Embedding.embed_store import QDRANT_URL, collection_stats, load_chunks, reindex_document

try:
    QdrantClient(url=QDRANT_URL).get_collections()
    QDRANT_AVAILABLE = True
except Exception:
    QDRANT_AVAILABLE = False

pytestmark = pytest.mark.skipif(not QDRANT_AVAILABLE, reason="Qdrant is not running at " + QDRANT_URL)


def test_reindexing_one_document_does_not_duplicate_points():
    chunks = load_chunks()
    before = collection_stats("minilm_en")["points_count"]

    reindex_document("minilm_en", chunks, "help-center_bills-payment.html", "en")

    after = collection_stats("minilm_en")["points_count"]
    assert before == after
