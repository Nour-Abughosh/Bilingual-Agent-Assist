import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Retrieval.retrieval import retrieve
from api.app import build_context, generate_answer, load_prompt
from eval.answer_quality import run_judge
from eval.retrieval_metrics import build_corpus_index, resolve_expected_ids, load_json
from eval.run_experiment import estimate_cost

DATASET_PATH = ROOT / "eval" / "dataset_v1.json"
RECORDS_PATH = ROOT / "ingested_records.json"
RESULTS_PATH = ROOT / "optimization_check_raw.json"


def percentile(data: list[float], p: float) -> float:
    data = sorted(data)
    k = (len(data) - 1) * (p / 100)
    f = int(k)
    c = min(f + 1, len(data) - 1)
    if f == c:
        return data[f]
    return data[f] + (data[c] - data[f]) * (k - f)


def measure_config(items: list[dict], corpus_index: dict, k: int, embedding_model: str) -> dict:
    by_lang = {"en": {"hits": [], "faithfulness": [], "latency": [], "cost": []},
               "ar": {"hits": [], "faithfulness": [], "latency": [], "cost": []}}

    for item in items:
        lang = item["language"]
        question = item["question"]
        expected_ids = resolve_expected_ids(item, corpus_index)

        t0 = time.time()
        results = retrieve("hybrid", question, lang, top_k=k, embedding_model=embedding_model)
        ranked_ids = {r["id"] for r in results}
        hit = 1.0 if set(expected_ids) & ranked_ids else 0.0

        context = build_context(results)
        prompt = load_prompt(f"rag_answer_{lang}_v1").format(context=context, question=question)
        response = generate_answer(prompt, lang, {})
        latency = time.time() - t0

        judge = run_judge("faithfulness", question=question, context=context, answer=response["answer"])

        by_lang[lang]["hits"].append(hit)
        by_lang[lang]["faithfulness"].append(judge["score"])
        by_lang[lang]["latency"].append(latency)
        by_lang[lang]["cost"].append(estimate_cost(response["token_cost"]))
        print(f"  {lang} hit={hit:.0f} faith={judge['score']} latency={latency:.2f}s", file=sys.stderr)

    result = {}
    for lang, v in by_lang.items():
        result[lang] = {
            "n": len(v["hits"]),
            "hit_rate_at_5": sum(v["hits"]) / len(v["hits"]),
            "faithfulness": sum(v["faithfulness"]) / len(v["faithfulness"]),
            "p50_latency": percentile(v["latency"], 50),
            "p95_latency": percentile(v["latency"], 95),
            "avg_cost": sum(v["cost"]) / len(v["cost"]),
        }
    return result

CONFIGS = {
    "before": {"k": 5, "embedding_model": "globitel_bge"},
    "after": {"k": 4, "embedding_model": "globitel_bge"},
}


def run_all() -> dict:
    dataset = load_json(DATASET_PATH)
    records = load_json(RECORDS_PATH)
    corpus_index = build_corpus_index(records)
    items = [item for item in dataset if item["expected_behavior"] == "answer"]

    results = load_json(RESULTS_PATH) if RESULTS_PATH.exists() else {}

    for name, cfg in CONFIGS.items():
        if name in results:
            print(f"{name} already done, skipping", file=sys.stderr)
            continue
        print(f"\n=== Measuring: {name} (top_k={cfg['k']}, embedding_model={cfg['embedding_model']}) ===", file=sys.stderr)
        results[name] = measure_config(items, corpus_index, cfg["k"], cfg["embedding_model"])
        RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return results


if __name__ == "__main__":
    results = run_all()
    print("\n=== Before vs After ===")
    for lang in ("en", "ar"):
        b = results["before"][lang]
        a = results["after"][lang]
        print(f"\n-- {lang} --")
        print(f"  before: hit@5={b['hit_rate_at_5']:.3f} faith={b['faithfulness']:.2f} "
              f"p50={b['p50_latency']:.2f}s p95={b['p95_latency']:.2f}s cost=${b['avg_cost']:.6f}")
        print(f"  after:  hit@5={a['hit_rate_at_5']:.3f} faith={a['faithfulness']:.2f} "
              f"p50={a['p50_latency']:.2f}s p95={a['p95_latency']:.2f}s cost=${a['avg_cost']:.6f}")
