import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from Retrieval.retrieval import retrieve
from eval.retrieval_metrics import build_corpus_index, resolve_expected_ids, load_json as load_eval_json

DATASET_PATH = ROOT / "eval" / "dataset_v1.json"
RECORDS_PATH = ROOT / "ingested_records.json"
RESULTS_PATH = ROOT / "experiments_raw.json"

# Same 15 items every experiment row, so comparisons stay apples-to-apples.
# Picked to cover all 4 answerable types, both languages, 7-8 each.
SUBSET_IDS = [
    "en_simple_factual_001", "en_simple_factual_005", "en_exact_value_001",
    "en_exact_value_006", "en_multi_chunk_002", "en_multi_chunk_008", "en_informal_001",
    "ar_simple_factual_001", "ar_simple_factual_005", "ar_exact_value_001",
    "ar_exact_value_006", "ar_multi_chunk_002", "ar_multi_chunk_008", "ar_dialect_arabizi_001",
]

def hit_rate_at_k(items: list[dict], corpus_index: dict, k: int = 5, **retrieve_kwargs) -> dict:
    by_lang = {"en": [], "ar": []}
    for item in items:
        expected_ids = resolve_expected_ids(item, corpus_index)
        if expected_ids is None:
            continue
        ranked = retrieve("hybrid", item["question"], item["language"], top_k=k, **retrieve_kwargs)
        ranked_ids = {r["id"] for r in ranked}
        hit = 1.0 if set(expected_ids) & ranked_ids else 0.0
        by_lang[item["language"]].append(hit)

    return {lang: (sum(hits) / len(hits) if hits else None) for lang, hits in by_lang.items()}
def content_hit_rate_at_k(items: list[dict], k: int = 5, **retrieve_kwargs) -> dict:
    by_lang = {"en": [], "ar": []}
    for item in items:
        if item["type"] == "multi_chunk":
            continue
        ranked = retrieve("hybrid", item["question"], item["language"], top_k=k, **retrieve_kwargs)
        found = any(item["expected_answer"] in r["text"] for r in ranked)
        by_lang[item["language"]].append(1.0 if found else 0.0)

    return {lang: (sum(hits) / len(hits) if hits else None) for lang, hits in by_lang.items()}

def hit_rate_for_experiment(experiment: str, items: list[dict], corpus_index: dict,
                             k: int, embedding_model: str | None) -> dict:
    if experiment == "E1_chunk_size":
        return content_hit_rate_at_k(items, k=k, embedding_model=embedding_model)
    return hit_rate_at_k(items, corpus_index, k=k, embedding_model=embedding_model)


from api.app import generate_answer, build_context, load_prompt
from eval.answer_quality import run_judge

MODEL_PRICING = {
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
}


def estimate_cost(token_cost: dict) -> float:
    from api.app import LLM_MODEL
    price = MODEL_PRICING[LLM_MODEL]
    return (token_cost["prompt_tokens"] / 1_000_000) * price["input"] + \
           (token_cost["completion_tokens"] / 1_000_000) * price["output"]


def faithfulness_and_cost(items: list[dict], k: int = 5, embedding_model: str | None = None,
                           prompt_version: str = "v1", **retrieve_kwargs) -> dict:
    by_lang = {"en": {"faithfulness": [], "latency": [], "cost": []},
               "ar": {"faithfulness": [], "latency": [], "cost": []}}

    for item in items:
        lang = item["language"]
        question = item["question"]

        t0 = time.time()
        results = retrieve("hybrid", question, lang, top_k=k, embedding_model=embedding_model, **retrieve_kwargs)
        context = build_context(results)
        prompt = load_prompt(f"rag_answer_{lang}_{prompt_version}").format(context=context, question=question)
        response = generate_answer(prompt, lang, {})
        latency = time.time() - t0

        judge = run_judge("faithfulness", question=question, context=context, answer=response["answer"])

        by_lang[lang]["faithfulness"].append(judge["score"])
        by_lang[lang]["latency"].append(latency)
        by_lang[lang]["cost"].append(estimate_cost(response["token_cost"]))

    return {
        lang: {
            "faithfulness": sum(v["faithfulness"]) / len(v["faithfulness"]),
            "latency": sum(v["latency"]) / len(v["latency"]),
            "cost": sum(v["cost"]) / len(v["cost"]),
        }
        for lang, v in by_lang.items()
    }

EXPERIMENTS = [
    ("E2_top_k", 3, {"k": 3}),
    ("E2_top_k", 5, {"k": 5}),
    ("E2_top_k", 10, {"k": 10}),
    ("E3_embedding_model", "minilm_en", {"embedding_model": "minilm_en"}),
    ("E3_embedding_model", "multilingual_e5", {"embedding_model": "multilingual_e5"}),
    ("E3_embedding_model", "globitel_bge", {"embedding_model": "globitel_bge"}),
    ("E4_prompt_version", "v1", {"prompt_version": "v1"}),
    ("E4_prompt_version", "v2", {"prompt_version": "v2"}),
    ("E4_prompt_version", "v3", {"prompt_version": "v3"}),
    ("E1_chunk_size", 250, {"embedding_model": "e1_fixed_250"}),
    ("E1_chunk_size", 500, {"embedding_model": "e1_fixed_500"}),
    ("E1_chunk_size", 750, {"embedding_model": "e1_fixed_750"}),

]


def run_all_experiments() -> list[dict]:
    dataset = load_eval_json(DATASET_PATH)
    records = load_eval_json(RECORDS_PATH)
    corpus_index = build_corpus_index(records)
    subset = [item for item in dataset if (item.get("en_id") or item.get("ar_id")) in SUBSET_IDS]

    results = load_eval_json(RESULTS_PATH) if RESULTS_PATH.exists() else []
    done = {(r["experiment"], r["value"]) for r in results}

    for experiment, value, kwargs in EXPERIMENTS:
        if (experiment, value) in done:
            print(f"  {experiment:22s} value={value!s:16s} already done, skipping", file=sys.stderr)
            continue

        k = kwargs.get("k", 5)
        embedding_model = kwargs.get("embedding_model")
        prompt_version = kwargs.get("prompt_version", "v1")

        hit = hit_rate_for_experiment(experiment, subset, corpus_index, k, embedding_model)
        quality = faithfulness_and_cost(subset, k=k, embedding_model=embedding_model, prompt_version=prompt_version)

        for lang in ("en", "ar"):
            row = {
                "experiment": experiment, "value": value, "language": lang,
                "hit_rate_at_5": hit[lang],
                "faithfulness": quality[lang]["faithfulness"],
                "latency": quality[lang]["latency"],
                "cost": quality[lang]["cost"],
            }
            results.append(row)
            print(f"  {experiment:22s} value={value!s:16s} lang={lang}  "
                  f"hit@5={row['hit_rate_at_5']:.2f}  faith={row['faithfulness']:.2f}  "
                  f"latency={row['latency']:.2f}s  cost=${row['cost']:.5f}", file=sys.stderr)

        RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return results


if __name__ == "__main__":
    print("Running Task 4 experiment sweep...", file=sys.stderr)
    results = run_all_experiments()
    print(f"\nDone. {len(results)} rows saved to {RESULTS_PATH.relative_to(ROOT)}", file=sys.stderr)
