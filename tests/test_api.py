import json

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from Embedding.embed_store import QDRANT_URL
from api.app import app

try:
    QdrantClient(url=QDRANT_URL).get_collections()
    QDRANT_AVAILABLE = True
except Exception:
    QDRANT_AVAILABLE = False

pytestmark = pytest.mark.skipif(not QDRANT_AVAILABLE, reason="Qdrant is not running at " + QDRANT_URL)

client = TestClient(app)


def parse_ndjson(text: str) -> list[dict]:
    return [json.loads(line) for line in text.strip().splitlines()]


def test_normal_question_returns_answer_and_sources():
    resp = client.post("/ask", json={"question": "How do I open an Orange Money wallet?"})
    assert resp.status_code == 200
    events = parse_ndjson(resp.text)

    meta = events[0]
    assert meta["type"] == "meta"
    assert meta["detected_language"] == "en"
    assert len(meta["sources"]) > 0

    done = events[-1]
    assert done["type"] == "done"
    assert len(done["answer"]) > 0
    assert done["token_cost"]["total_tokens"] > 0


def test_empty_question_is_rejected():
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 400
    events = parse_ndjson(resp.text)
    assert events[0]["type"] == "error"
    assert events[0]["error"] == "empty_question"


def test_whitespace_only_question_is_rejected():
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 400
    events = parse_ndjson(resp.text)
    assert events[0]["error"] == "empty_question"


def test_very_long_question_is_rejected():
    long_question = "What is Orange Money? " * 200  # well over MAX_QUESTION_CHARS
    resp = client.post("/ask", json={"question": long_question})
    assert resp.status_code == 400
    events = parse_ndjson(resp.text)
    assert events[0]["error"] == "question_too_long"


def test_mixed_language_question_does_not_crash():
    # code-switched: English brand name + Arabic question
    resp = client.post("/ask", json={"question": "Orange Money شو الرسوم؟"})
    assert resp.status_code == 200
    events = parse_ndjson(resp.text)
    meta = events[0]
    assert meta["type"] == "meta"
    assert meta["detected_language"] in ("en", "ar")
    done = events[-1]
    assert done["type"] == "done"
    assert len(done["answer"]) > 0


def test_arabic_question_gets_arabic_sources():
    resp = client.post("/ask", json={"question": "كيف أفتح محفظة أورنج موني؟"})
    assert resp.status_code == 200
    events = parse_ndjson(resp.text)
    meta = events[0]
    assert meta["detected_language"] == "ar"
    assert all(s["language"] == "ar" for s in meta["sources"])


def test_language_hint_overrides_detection():
    resp = client.post("/ask", json={"question": "How do I open a wallet?", "language": "ar"})
    assert resp.status_code == 200
    events = parse_ndjson(resp.text)
    assert events[0]["detected_language"] == "ar"
