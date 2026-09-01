"""
Tests Qwen/Qwen3-Reranker-4B as a candidate Arabic reranker, using the exact
same method as hybrid-results.md's other reranker comparisons: fused top-20
candidates (RRF, no rerank) from the real hybrid retrieval pipeline,
reranked with this model, evaluated against the same 10 Arabic test queries.

Qwen3-Reranker is a causal LM, not a sentence-transformers CrossEncoder -
it scores relevance via the logit of a "yes"/"no" token after a formatted
prompt, per Qwen's documented usage pattern. Run manually (not part of the
pytest suite) since it downloads an ~8GB model and is expected to be slow
on CPU - see the latency discussion before running this.

Usage: .venv/Scripts/python.exe scripts/test_qwen3_reranker.py
"""
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Retrieval.retrieval import retrieve
from Retrieval.retrieval_test_queries import AR_QUERIES

MODEL_NAME = "Qwen/Qwen3-Reranker-4B"
MAX_LENGTH = 4096  # shorter than Qwen's 8192 default - our chunks are short FAQ answers

print(f"Loading {MODEL_NAME} ... (this downloads ~8GB on first run)")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16).eval()
print(f"Loaded in {time.time() - t0:.1f}s")

token_false_id = tokenizer.convert_tokens_to_ids("no")
token_true_id = tokenizer.convert_tokens_to_ids("yes")

PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
    "\"no\".<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION = "Given a customer support query, retrieve relevant passages that answer the query"

prefix_tokens = tokenizer.encode(PREFIX, add_special_tokens=False)
suffix_tokens = tokenizer.encode(SUFFIX, add_special_tokens=False)


def format_pair(query: str, doc: str) -> str:
    return f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"


@torch.no_grad()
def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
    texts = [format_pair(q, d) for q, d in pairs]
    inputs = tokenizer(
        texts,
        padding=False,
        truncation="longest_first",
        return_attention_mask=False,
        max_length=MAX_LENGTH - len(prefix_tokens) - len(suffix_tokens),
    )
    for i, ids in enumerate(inputs["input_ids"]):
        inputs["input_ids"][i] = prefix_tokens + ids + suffix_tokens
    inputs = tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=MAX_LENGTH)

    logits = model(**inputs).logits[:, -1, :]
    true_scores = logits[:, token_true_id]
    false_scores = logits[:, token_false_id]
    stacked = torch.stack([false_scores, true_scores], dim=1)
    probs = torch.nn.functional.log_softmax(stacked, dim=1)
    return probs[:, 1].exp().tolist()  # P(yes)


def rerank_with(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    pairs = [(query, c["text"]) for c in candidates]
    scores = score_pairs(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    return [{**c, "rerank_score": float(s)} for c, s in ranked[:top_k]]


rows = []
latencies = []
for q in AR_QUERIES:
    fused = retrieve("hybrid_no_rerank", q["query"], "ar", top_k=20)
    t0 = time.time()
    reranked = rerank_with(q["query"], fused, top_k=5)
    elapsed = time.time() - t0
    latencies.append(elapsed)
    ids = [r["id"] for r in reranked]
    rank = ids.index(q["expected_id"]) + 1 if q["expected_id"] in ids else None
    rows.append({"query": q["query"], "expected_id": q["expected_id"], "rank": rank})
    print(f"{'HIT ' if rank else 'MISS'} rank={rank}  {elapsed:.1f}s  {q['query']}")

hits = sum(1 for r in rows if r["rank"])
mrr = sum(1 / r["rank"] if r["rank"] else 0 for r in rows) / len(rows)
print()
print(f"Hit rate @5: {hits}/{len(rows)} = {hits/len(rows):.1%}")
print(f"MRR: {mrr:.3f}")
print(f"Avg rerank latency: {sum(latencies)/len(latencies):.1f}s")
