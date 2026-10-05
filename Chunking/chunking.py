import json
import logging
import re
import time
from pathlib import Path

import tiktoken

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RECORDS_PATH = ROOT / "ingested_records.json"

ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def load_html_documents() -> dict[tuple[str, str], list[dict]]:
    """Group ingested HTML records by (language, source_file), preserving
    the order they were extracted in (== the order they appear on the page)."""
    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    docs: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        meta = r["metadata"]
        if not meta["source_file"].endswith(".html"):
            continue
        key = (meta["language"], meta["source_file"])
        docs.setdefault(key, []).append(r)
    return docs


def document_full_text(sections: list[dict]) -> str:
    """Reconstruct one continuous document string from its sections, heading
    included - this is what fixed-size/sentence-based chunk over, deliberately
    discarding the Q&A boundaries structure-based chunking uses."""
    parts = []
    for r in sections:
        heading = r["metadata"]["section"]
        if heading:
            parts.append(heading)
        parts.append(r["text"])
    return "\n".join(parts)


def chunk_fixed_size(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = start + size
        chunks.append(text[start:end])
        if end >= n:
            break
        start = end - overlap
    return chunks


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+")  # ؟ = Arabic question mark ؟


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def chunk_sentence_based(text: str, size_limit: int = 500) -> list[str]:
    sentences = split_sentences(text)
    chunks = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        if current and current_len + len(sentence) + 1 > size_limit:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_structure_based(sections: list[dict]) -> list[str]:
    """Each Q&A pair (or intro/short-code entry) is already one section from
    Task 1's extraction - keep the heading with its text as a single chunk."""
    chunks = []
    for r in sections:
        heading = r["metadata"]["section"]
        text = f"{heading}\n{r['text']}" if heading else r["text"]
        chunks.append(text)
    return chunks


def chunk_document(strategy: str, full_text: str, sections: list[dict], **params) -> list[str]:
    """The one interface all three strategies sit behind."""
    t0 = time.time()
    if strategy == "fixed_size":
        chunks = chunk_fixed_size(full_text, **params)
    elif strategy == "sentence_based":
        chunks = chunk_sentence_based(full_text, **params)
    elif strategy == "structure_based":
        chunks = chunk_structure_based(sections)
    else:
        raise ValueError(f"unknown strategy: {strategy!r}")
    logger.info(
        "chunk_document strategy=%s params=%s chunks=%d avg_chars=%.0f %.3fs",
        strategy, params, len(chunks),
        (sum(len(c) for c in chunks) / len(chunks)) if chunks else 0.0,
        time.time() - t0,
    )
    return chunks


def answer_survives(answer_text: str, chunks: list[str]) -> bool:
    """True if the full answer text appears intact inside a single chunk -
    i.e. the chunk boundaries didn't cut it in half."""
    return any(answer_text in chunk for chunk in chunks)


STRATEGIES = ("fixed_size", "sentence_based", "structure_based")


def compare_strategies(lang: str, size: int = 500, overlap: int = 50) -> dict:
    """Run all 3 strategies over every document in one language and return
    per-strategy stats: chunk count, avg chars, avg tokens, and the broken-
    answer rate measured against every real Q&A/short-code answer in the
    language's corpus."""
    docs = load_html_documents()
    lang_docs = {k: v for k, v in docs.items() if k[0] == lang}

    true_answers = []
    per_strategy_chunks = {s: [] for s in STRATEGIES}

    for (_, source_file), sections in lang_docs.items():
        full_text = document_full_text(sections)

        for r in sections:
            if r["metadata"]["section"]:  # skip the unheaded intro blurb
                true_answers.append(r["text"])

        for strategy in STRATEGIES:
            params = {"size": size, "overlap": overlap} if strategy == "fixed_size" else (
                {"size_limit": size} if strategy == "sentence_based" else {}
            )
            per_strategy_chunks[strategy].extend(chunk_document(strategy, full_text, sections, **params))

    results = {}
    for strategy, chunks in per_strategy_chunks.items():
        broken = sum(1 for ans in true_answers if not answer_survives(ans, chunks))
        results[strategy] = {
            "chunk_count": len(chunks),
            "avg_chars": sum(len(c) for c in chunks) / len(chunks),
            "avg_tokens": sum(count_tokens(c) for c in chunks) / len(chunks),
            "total_answers_checked": len(true_answers),
            "broken_answers": broken,
            "broken_answer_rate": broken / len(true_answers),
        }
    return results


def token_ratio(lang: str) -> float:
    """Tokens per 100 characters, measured over every real section's text in
    the given language."""
    docs = load_html_documents()
    lang_docs = {k: v for k, v in docs.items() if k[0] == lang}
    all_text = "\n".join(r["text"] for sections in lang_docs.values() for r in sections)
    return count_tokens(all_text) / len(all_text) * 100


def survival_sample(lang: str, n: int = 10, size: int = 500, overlap: int = 50) -> list[dict]:
    """Pick n real Q&A pairs spread across topics and check, per strategy,
    whether each one's answer text survives intact."""
    docs = load_html_documents()
    lang_docs = {k: v for k, v in docs.items() if k[0] == lang}

    candidates = []
    for (_, source_file), sections in lang_docs.items():
        for r in sections:
            if r["metadata"]["section"]:
                candidates.append((source_file, r["metadata"]["section"], r["text"]))
    step = max(1, len(candidates) // n)
    sample = candidates[::step][:n]

    per_strategy_chunks = {s: [] for s in STRATEGIES}
    for (_, source_file), sections in lang_docs.items():
        full_text = document_full_text(sections)
        for strategy in STRATEGIES:
            params = {"size": size, "overlap": overlap} if strategy == "fixed_size" else (
                {"size_limit": size} if strategy == "sentence_based" else {}
            )
            per_strategy_chunks[strategy].extend(chunk_document(strategy, full_text, sections, **params))

    results = []
    for source_file, heading, answer in sample:
        row = {"source_file": source_file, "question": heading}
        for strategy in STRATEGIES:
            row[strategy] = answer_survives(answer, per_strategy_chunks[strategy])
        results.append(row)
    return results


if __name__ == "__main__":
    for lang in ("en", "ar"):
        print(f"\n=== {lang} ===")
        stats = compare_strategies(lang)
        for strategy, s in stats.items():
            print(
                f"{strategy:16s} chunks={s['chunk_count']:4d}  "
                f"avg_chars={s['avg_chars']:6.1f}  avg_tokens={s['avg_tokens']:6.1f}  "
                f"broken_answer_rate={s['broken_answer_rate']:.1%}"
            )
        print(f"tokens per 100 chars: {token_ratio(lang):.1f}")
