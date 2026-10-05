import json
import logging
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RECORDS_PATH = ROOT / "ingested_records.json"

load_dotenv(ROOT / ".env")  # reads OPENAI_API_KEY from the project-root .env file, if present

# Defaults to localhost for local (non-Docker) dev. Inside the api container,
# "localhost" would mean the api container itself, not Qdrant's container -
# docker-compose.yml sets QDRANT_URL=http://qdrant:6333 there instead, using
# the Qdrant service's name, which Compose resolves on the shared network.
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")

MODELS = {
    "minilm_en": {
        "type": "local",
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "collection": "agent_assist_minilm_en",
        "e5_style": False,
    },
    "multilingual_e5": {
        "type": "local",
        "name": "intfloat/multilingual-e5-base",
        "dim": 768,
        "collection": "agent_assist_multilingual_e5",
        "e5_style": True,  # needs "query: " / "passage: " prefixes
    },
    "openai_small": {
        "type": "openai",
        "name": "text-embedding-3-small",
        "dim": 1536,
        "collection": "agent_assist_openai_small",
        "e5_style": False,
    },
        "globitel_bge": {
        "type": "globitel",
        "name": os.environ.get("GLOBITEL_EMBEDDING_MODEL_NAME", "globitelai-bge"),
        "dim": 1024,
        "collection": "agent_assist_globitel_bge",
        "e5_style": False,
    },
        "e1_fixed_250": {
        "type": "local",
        "name": "intfloat/multilingual-e5-base",
        "dim": 768,
        "collection": "agent_assist_e1_fixed_250",
        "e5_style": True,
    },
    "e1_fixed_500": {
        "type": "local",
        "name": "intfloat/multilingual-e5-base",
        "dim": 768,
        "collection": "agent_assist_e1_fixed_500",
        "e5_style": True,
    },
    "e1_fixed_750": {
        "type": "local",
        "name": "intfloat/multilingual-e5-base",
        "dim": 768,
        "collection": "agent_assist_e1_fixed_750",
        "e5_style": True,
    },

}

# https://openai.com/api/pricing/ - text-embedding-3-small, as of writing
OPENAI_PRICE_PER_1M_TOKENS = 0.02

_local_model_cache: dict[str, SentenceTransformer] = {}


def get_local_model(name: str) -> SentenceTransformer:
    if name not in _local_model_cache:
        _local_model_cache[name] = SentenceTransformer(name)
    return _local_model_cache[name]


def load_chunks() -> list[dict]:
    """Task 2's chosen strategy (structure-based) applied to Task 1's HTML
    records: each Q&A/short-code section is already one chunk. Formatting
    matches chunk_structure_based() in chunking.py exactly."""
    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    chunks = []
    for r in records:
        if not r["metadata"]["source_file"].endswith(".html"):
            continue
        heading = r["metadata"]["section"]
        text = f"{heading}\n{r['text']}" if heading else r["text"]
        chunks.append({"id": r["id"], "text": text, "metadata": r["metadata"]})
    return chunks


def qdrant_point_id(record_id: str) -> str:
    """Qdrant point ids must be an unsigned int or a UUID. Deterministic
    UUID5 from our stable record id, so re-embedding the same record always
    maps to the same point - upsert overwrites in place instead of
    duplicating. The original string id is kept in the payload."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, record_id))


def embed_local(model_name: str, texts: list[str], is_query: bool, e5_style: bool) -> list[list[float]]:
    model = get_local_model(model_name)
    if e5_style:
        prefix = "query: " if is_query else "passage: "
        texts = [prefix + t for t in texts]
    return model.encode(texts, show_progress_bar=False, batch_size=32).tolist()


def embed_openai(texts: list[str], model_name: str) -> tuple[list[list[float]], int]:
    """Returns (embeddings, total_tokens_used) - token count comes straight
    from the API response, used for the real cost calculation."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set - skipping the hosted model")
    from openai import OpenAI

    client = OpenAI()
    all_embeddings = []
    total_tokens = 0
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=model_name, input=batch)
        all_embeddings.extend([d.embedding for d in resp.data])
        total_tokens += resp.usage.total_tokens
    return all_embeddings, total_tokens

def embed_globitel(texts: list[str], model_name: str) -> tuple[list[list[float]], int]:
    api_key = os.environ.get("GLOBITEL_EMBEDDING_API_KEY")
    if not api_key:
        raise RuntimeError("GLOBITEL_EMBEDDING_API_KEY is not set - skipping the hosted model")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://services.globitel.com:55200/embeddings/v1")
    all_embeddings = []
    total_tokens = 0
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=model_name, input=batch)
        all_embeddings.extend([d.embedding for d in resp.data])
        total_tokens += resp.usage.total_tokens
    return all_embeddings, total_tokens


def embed_texts(model_key: str, texts: list[str], is_query: bool = False) -> tuple[list[list[float]], int]:
    """One interface for all models. Returns (embeddings, tokens_used) -
    tokens_used is 0 for local models (no per-token API cost)."""
    cfg = MODELS[model_key]
    t0 = time.time()
    if cfg["type"] == "local":
        result = embed_local(cfg["name"], texts, is_query, cfg["e5_style"]), 0
    elif cfg["type"] == "openai":
        result = embed_openai(texts, cfg["name"])
    elif cfg["type"] == "globitel":
        result = embed_globitel(texts, cfg["name"])
    else:
        raise ValueError(f"unknown model type: {cfg['type']!r}")
    logger.info(
        "embed_texts model=%s texts=%d is_query=%s %.3fs",
        model_key, len(texts), is_query, time.time() - t0,
    )
    return result




def ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )


def embed_and_store(model_key: str, chunks: list[dict]) -> dict:
    """Embed a list of chunks and upsert them into that model's Qdrant
    collection. Safe to call repeatedly with an overlapping/changed subset
    of chunks - same chunk id always maps to the same point id, so this is
    the update path: re-run with just one document's chunks after an edit,
    and only those points change."""
    cfg = MODELS[model_key]
    client = QdrantClient(url=QDRANT_URL)
    ensure_collection(client, cfg["collection"], cfg["dim"])

    texts = [c["text"] for c in chunks]
    t0 = time.time()
    embeddings, tokens_used = embed_texts(model_key, texts, is_query=False)
    elapsed = time.time() - t0

    points = [
        PointStruct(
            id=qdrant_point_id(c["id"]),
            vector=emb,
            payload={"record_id": c["id"], "text": c["text"], **c["metadata"]},
        )
        for c, emb in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=cfg["collection"], points=points)

    cost_usd = (tokens_used / 1_000_000) * OPENAI_PRICE_PER_1M_TOKENS if cfg["type"] == "openai" else 0.0

    return {
        "model": model_key,
        "chunk_count": len(chunks),
        "dim": cfg["dim"],
        "embed_time_sec": elapsed,
        "tokens_used": tokens_used,
        "cost_usd": cost_usd,
    }


def reindex_document(model_key: str, all_chunks: list[dict], source_file: str, language: str) -> dict:
    """The update path: re-embed and upsert only the chunks belonging to one
    changed page, without touching the rest of the collection."""
    doc_chunks = [
        c
        for c in all_chunks
        if c["metadata"]["source_file"] == source_file and c["metadata"]["language"] == language
    ]
    return embed_and_store(model_key, doc_chunks)


def search(model_key: str, query: str, top_k: int = 5, language: str | None = None):
    cfg = MODELS[model_key]
    client = QdrantClient(url=QDRANT_URL)
    vector, _ = embed_texts(model_key, [query], is_query=True)
    query_filter = None
    if language:
        query_filter = Filter(must=[FieldCondition(key="language", match=MatchValue(value=language))])
    return client.query_points(
        collection_name=cfg["collection"],
        query=vector[0],
        limit=top_k,
        query_filter=query_filter,
    ).points


def collection_stats(model_key: str) -> dict:
    cfg = MODELS[model_key]
    client = QdrantClient(url=QDRANT_URL)
    info = client.get_collection(cfg["collection"])
    return {
        "model": model_key,
        "points_count": info.points_count,
        "dim": cfg["dim"],
        "estimated_vector_bytes": info.points_count * cfg["dim"] * 4,  # float32
    }


def evaluate_retrieval(model_key: str, queries: list[dict], top_k: int = 5, language: str | None = None) -> dict:
    """Hit rate @ top_k and mean reciprocal rank against a labelled query
    set (query -> expected chunk id). language, if given, filters the
    search to that language only (used for the cross-language test)."""
    rows = []
    hits = 0
    reciprocal_ranks = []
    for q in queries:
        results = search(model_key, q["query"], top_k=top_k, language=language)
        ids = [r.payload.get("record_id") for r in results]
        rank = ids.index(q["expected_id"]) + 1 if q["expected_id"] in ids else None
        if rank:
            hits += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)
        rows.append(
            {
                "query": q["query"],
                "expected_id": q["expected_id"],
                "rank": rank,
                "top_result_id": ids[0] if ids else None,
                "top_result_language": results[0].payload.get("language") if results else None,
            }
        )
    return {
        "model": model_key,
        "hit_rate_at_k": hits / len(queries),
        "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "rows": rows,
    }


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {RECORDS_PATH.name}")

    for model_key in ("minilm_en", "multilingual_e5", "openai_small", "globitel_bge"):
        print(f"\n=== {model_key} ===")
        try:
            stats = embed_and_store(model_key, chunks)
            print(stats)
        except RuntimeError as e:
            print(f"SKIPPED - {e}")
