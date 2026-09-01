import json
import os
import sys
from pathlib import Path
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  
from fastapi import FastAPI  
from fastapi.responses import JSONResponse, StreamingResponse  
from openai import OpenAI  
from pydantic import BaseModel, Field  

from Retrieval.retrieval import (
    RELEVANCE_THRESHOLDS,
    best_relevance_score,
    has_exact_code_match,
    reciprocal_rank_fusion,
    retrieve,
)
from api.language_detect import detect_language, looks_like_arabizi, looks_like_closing, looks_like_greeting

load_dotenv(ROOT / ".env")

PROMPTS_DIR = ROOT / "prompts"

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = os.environ.get("MODEL_NAME", "qwen/qwen3.6-27b")

REASONING_EFFORT = "none"
MAX_ANSWER_TOKENS = 200
MAX_QUESTION_CHARS = 2000

app = FastAPI(title="Agent Assist")


class AskRequest(BaseModel):
    question: str
    language: str | None = None
    top_k: int = 5
    stream: bool = Field(
        True,
        description=(
            "If false, waits for the full answer and returns one JSON object "
            "instead of an NDJSON token stream - easier to read here in Swagger "
            "(which can't render a stream of JSON lines as one document), but "
            "the caller waits for the whole answer instead of seeing it appear "
            "token by token. Real clients should leave this true."
        ),
    )


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def build_context(results: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {r['text']}" for i, r in enumerate(results, 1))


def build_sources(results: list[dict]) -> list[dict]:
    return [
        {
            "source_file": r["metadata"].get("source_file"),
            "topic": r["metadata"].get("topic"),
            "section": r["metadata"].get("section"),
            "language": r["metadata"].get("language"),
            "score": r.get("fusion_score", r.get("score")),
        }
        for r in results
    ]


def llm_client() -> OpenAI:
    api_key = os.environ.get("LLAMA_API_KEY")
    if not api_key:
        raise RuntimeError("LLAMA_API_KEY is not set")
    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)


def rewrite_arabizi_query(query: str) -> str:
    """Arabizi (Latin-script Arabic) queries embed poorly against the
    Arabic-script index - measured directly (dialect-tests.md, and the two
    real "top up" examples in this conversation): the score gap isn't just
    phonetic spelling, it includes semantic mismatches like "top up" needing
    to become "اشحن", not a letter-by-letter transliteration. So this
    rewrites by meaning via the LLM rather than a rule-based sound mapping.
    Used only to build the retrieval query - the original text is still what
    gets shown to the answering LLM and to the agent, unchanged."""
    client = llm_client()
    prompt = load_prompt("arabizi_rewrite").format(query=query)
    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=60,
        stream=False,
        extra_body={"reasoning_format": "hidden", "reasoning_effort": REASONING_EFFORT},
    )
    rewritten = completion.choices[0].message.content.strip()
    return rewritten or query  # fall back to the original if the LLM returns nothing


def retrieve_arabizi(question: str, lang: str, top_k: int) -> tuple[list[dict], float]:
    """For Arabizi queries: runs hybrid retrieval on both the raw text and
    an LLM meaning-based rewrite, then fuses the two rankings with RRF -
    rather than just replacing the query with the rewrite outright.
    Measured directly (not assumed): a replace-only version regressed 2 of 7
    real test queries, because a single LLM rewrite can mistranslate a
    specific term (e.g. "rasid" -> "الإيصال"/receipt instead of "balance",
    or "sim" -> "phone number") and silently lose a correct-but-buried match
    the raw Arabizi embedding already had. Fusing both keeps whichever one
    actually found the right content, instead of trusting the rewrite
    blindly. The relevance gate score is the max of the two, for the same
    reason - either signal clearing the bar is real evidence of relevance."""
    raw_results = retrieve("hybrid", question, lang, top_k=20)
    rewritten = rewrite_arabizi_query(question)
    rewritten_results = retrieve("hybrid", rewritten, lang, top_k=20)

    by_id = {r["id"]: r for r in raw_results + rewritten_results}
    fused_scores = reciprocal_rank_fusion(
        [[r["id"] for r in raw_results], [r["id"] for r in rewritten_results]]
    )
    top_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
    fused = [by_id[i] for i in top_ids]

    gate_score = max(
        best_relevance_score(question, lang, raw_results),
        best_relevance_score(rewritten, lang, rewritten_results),
    )
    return fused, gate_score


def sse_line(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def error_stream(error_code: str, message: str):
    yield sse_line({"type": "error", "error": error_code, "message": message})


def stream_answer(prompt: str, lang: str, meta_extra: dict):
    t0 = time.time()
    client = llm_client()

    yield sse_line({"type": "meta", "detected_language": lang, **meta_extra})

    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_ANSWER_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"reasoning_format": "hidden", "reasoning_effort": REASONING_EFFORT},
    )

    full_answer = ""
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    first_token_time = None
    for chunk in completion:
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta:
                if first_token_time is None:
                    first_token_time = time.time() - t0
                full_answer += delta
                yield sse_line({"type": "token", "text": delta})
        if chunk.usage:
            prompt_tokens = chunk.usage.prompt_tokens
            completion_tokens = chunk.usage.completion_tokens
            details = chunk.usage.completion_tokens_details
            reasoning_tokens = (details.reasoning_tokens or 0) if details else 0

    logger.info(
        "stream_answer model=%s lang=%s time_to_first_token=%.3fs total=%.3fs prompt_tokens=%d completion_tokens=%d",
        LLM_MODEL, lang, first_token_time or 0.0, time.time() - t0, prompt_tokens, completion_tokens,
    )

    yield sse_line(
        {
            "type": "done",
            "answer": full_answer,
            "token_cost": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


def generate_answer(prompt: str, lang: str, meta_extra: dict) -> dict:
    """Non-streaming counterpart to stream_answer() - same prompt, same LLM
    call, but waits for the full completion and returns one JSON object
    instead of an NDJSON stream. Used when the caller sets stream=false
    (see AskRequest.stream), primarily so Swagger's response viewer - which
    can't render a stream of JSON lines as a single document - has something
    it can actually pretty-print."""
    t0 = time.time()
    client = llm_client()

    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_ANSWER_TOKENS,
        stream=False,
        extra_body={"reasoning_format": "hidden", "reasoning_effort": REASONING_EFFORT},
    )

    usage = completion.usage
    details = usage.completion_tokens_details if usage else None
    reasoning_tokens = (details.reasoning_tokens or 0) if details else 0
    logger.info(
        "generate_answer model=%s lang=%s %.3fs prompt_tokens=%s completion_tokens=%s",
        LLM_MODEL, lang, time.time() - t0, usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0,
    )

    return {
        "type": "done",
        "detected_language": lang,
        **meta_extra,
        "answer": completion.choices[0].message.content,
        "token_cost": {
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": (usage.prompt_tokens + usage.completion_tokens) if usage else 0,
        },
    }


def build_response(prompt: str, lang: str, meta_extra: dict, stream: bool):
    if stream:
        return StreamingResponse(stream_answer(prompt, lang, meta_extra), media_type="application/x-ndjson")
    return generate_answer(prompt, lang, meta_extra)


def error_response(stream: bool, error_code: str, message: str, status_code: int):
    if stream:
        return StreamingResponse(
            error_stream(error_code, message), media_type="application/x-ndjson", status_code=status_code
        )
    return JSONResponse({"type": "error", "error": error_code, "message": message}, status_code=status_code)


@app.post("/ask")
async def ask(req: AskRequest):
    t0 = time.time()
    question = req.question.strip()

    if not question:
        logger.info("ask: rejected empty_question")
        return error_response(req.stream, "empty_question", "Question cannot be empty.", 400)

    if len(question) > MAX_QUESTION_CHARS:
        logger.info("ask: rejected question_too_long len=%d", len(question))
        return error_response(
            req.stream, "question_too_long", f"Question exceeds {MAX_QUESTION_CHARS} characters.", 400
        )

    lang = req.language if req.language in ("en", "ar") else detect_language(question)

    if looks_like_greeting(question):
        logger.info("ask: greeting short-circuit lang=%s %.3fs", lang, time.time() - t0)
        prompt = load_prompt(f"greeting_{lang}").format(question=question)
        meta_extra = {"sources": [], "retrieved_chunks": [], "relevance_score": None, "refused": False}
        return build_response(prompt, lang, meta_extra, req.stream)

    if looks_like_closing(question):
        logger.info("ask: closing short-circuit lang=%s %.3fs", lang, time.time() - t0)
        prompt = load_prompt(f"closing_{lang}").format(question=question)
        meta_extra = {"sources": [], "retrieved_chunks": [], "relevance_score": None, "refused": False}
        return build_response(prompt, lang, meta_extra, req.stream)

    arabizi = lang == "ar" and looks_like_arabizi(question)
    if arabizi:
        results, relevance_score = retrieve_arabizi(question, lang, req.top_k)
    else:
        results = retrieve("hybrid", question, lang, top_k=req.top_k)
        relevance_score = best_relevance_score(question, lang, results)
    is_relevant = relevance_score >= RELEVANCE_THRESHOLDS.get(
        lang, RELEVANCE_THRESHOLDS["en"]
    ) or has_exact_code_match(question, results)
    logger.info(
        "ask: retrieval done lang=%s arabizi=%s len=%d relevance_score=%.4f refused=%s %.3fs",
        lang, arabizi, len(question), relevance_score, not is_relevant, time.time() - t0,
    )

    if not is_relevant:
        prompt = load_prompt(f"refusal_{lang}").format(question=question)
        meta_extra = {"sources": [], "retrieved_chunks": [], "relevance_score": relevance_score, "refused": True}
        return build_response(prompt, lang, meta_extra, req.stream)

    prompt = load_prompt(f"rag_answer_{lang}").format(context=build_context(results), question=question)
    meta_extra = {
        "sources": build_sources(results),
        "retrieved_chunks": [r["text"] for r in results],
        "relevance_score": relevance_score,
        "refused": False,
    }
    return build_response(prompt, lang, meta_extra, req.stream)
