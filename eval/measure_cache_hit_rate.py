import json
import random
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

API_URL = "http://localhost:8000"
DATASET_PATH = ROOT / "eval" / "dataset_v1.json"
N_QUERIES = 200
POOL_SIZE = 20

random.seed(42)


def build_query_pool() -> list[dict]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    answerable = [item for item in dataset if item["expected_behavior"] == "answer"]
    random.shuffle(answerable)
    return answerable[:POOL_SIZE]


def build_query_stream(pool: list[dict], n: int) -> list[dict]:
    weights = [1 / (i + 1) for i in range(len(pool))]
    return random.choices(pool, weights=weights, k=n)


if __name__ == "__main__":
    pool = build_query_pool()
    stream = build_query_stream(pool, N_QUERIES)

    hits = 0
    latencies = []
    for i, item in enumerate(stream, 1):
        t0 = time.time()
        resp = requests.post(f"{API_URL}/ask", json={
            "question": item["question"], "language": item["language"], "stream": False,
        }, timeout=60)
        latency = time.time() - t0
        data = resp.json()
        cache_hit = data.get("cache_hit", False)
        hits += cache_hit
        latencies.append(latency)
        print(f"  {i:3d}/{N_QUERIES}  cache_hit={cache_hit}  latency={latency:.2f}s", file=sys.stderr)

    print(f"\nCache hit rate: {hits}/{N_QUERIES} = {hits / N_QUERIES:.3f}")
    print(f"Avg latency across all {N_QUERIES}: {sum(latencies) / len(latencies):.2f}s")
