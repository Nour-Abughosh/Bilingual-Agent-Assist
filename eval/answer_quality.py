import json
import os
import sys
from pathlib import Path
import requests
from openai import OpenAI
from dotenv import load_dotenv  
import time

MAX_RETRIES = 5
RATE_LIMIT_BACKOFF_SECONDS = 65

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")


DATASET_PATH = ROOT / "eval" / "dataset_v1.json"
RAW_OUTPUT_PATH = ROOT / "eval" / "answer_quality_raw.json"

PROMPTS_DIR = ROOT / "prompts"
JUDGE_PROMPT_PATHS = {
    "faithfulness": PROMPTS_DIR / "judge_faithfulness.txt",
    "relevance": PROMPTS_DIR / "judge_relevance.txt",
    "completeness": PROMPTS_DIR / "judge_completeness.txt",
    "language": PROMPTS_DIR / "judge_language.txt",
}

API_URL = os.environ.get("API_URL", "http://localhost:8000")
JUDGE_MODEL = os.environ.get("MODEL_NAME", "qwen/qwen3.6-27b")

judge_client = OpenAI(api_key=os.environ["LLAMA_API_KEY"], base_url="https://api.groq.com/openai/v1")


def load_json(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8"))


def load_prompt(check_name: str) -> str:
    path = JUDGE_PROMPT_PATHS[check_name]
    return path.read_text(encoding="utf-8")

'''
- check_name: str —> one of "faithfulness", "relevance", "completeness", "language" 
the same keys used in JUDGE_PROMPT_PATHS

- JUDGE_PROMPT_PATHS[check_name] ->  looks up the right file path from the dict built in the previous step.
If check_name is misspelled, this raises KeyError immediately. 

- path.read_text(encoding="utf-8") -> same as load_json's pattern, utf-8 again because the prompts, questions, and answers all contain Arabic text.

* Returns the raw template string, with {question}, {context}, {answer}, {language}
still literally in it — this function's only job is reading the file, not filling in the placeholders. 
That happens in the next function.
'''

# main judge-calling function; fill in a prompt template with real data, send it to the LLM, and parse the score/reason back out of its response.

from openai import RateLimitError

def run_judge(check_name: str, **fields) -> dict:
    template = load_prompt(check_name)
    prompt = template.format(**fields)

    for attempt in range(MAX_RETRIES):
        try:
            response = judge_client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            raw = response.choices[0].message.content.strip()
            return json.loads(raw)
        except RateLimitError:
            print(f"    rate limited, waiting {RATE_LIMIT_BACKOFF_SECONDS}s "
                  f"(attempt {attempt + 1}/{MAX_RETRIES})...", file=sys.stderr)
            time.sleep(RATE_LIMIT_BACKOFF_SECONDS)

    raise RuntimeError(f"run_judge({check_name!r}) still rate-limited after {MAX_RETRIES} retries")



'''
- **fields -> it collectes any number of keyword arguments into a dict.
So you could call run_judge("faithfulness", question=..., context=..., answer=...)
or run_judge("relevance", question=..., answer=...)
different checks need different fields (relevance has no {context}, language has {language} instead), and **fields lets one function signature handle all of them without listing every possible parameter by name


- template.format(**fields) -> **fields here does the reverse of collecting — it unpacks the dict back into individual keyword arguments for .format() to consume.

- judge_client.chat.completions.create ->  the actual API call, same method api/app.py uses for generating real answers, just pointed at a judge prompt instead of the answer prompt.

- tempreature = 0 -> TO CONTROL RANDOMNESS;  this is a deliberate, important choice for a judge specifically (the real answer-generation call likely doesn't use this)
At 0, the model is as deterministic as possible — same input, same output, every time. For scoring/judging, you want consistency and reproducibility, not creative variation;
a judge that scores the same answer differently each time you ask it would make the whole evaluation unreliable.

- response.choices[0].message.content — this is the standard shape of an OpenAI-format chat completion response:
choices is a list (only one/ as multi completions aren't needed), and the actual text is nested inside .message.content.

- .strip() — removes leading/trailing whitespace, just in case the model wraps its JSON in stray newlines.

- json.loads(raw) — parses the judge's JSON response string back into a Python dict, e.g. {"score": 4, "reason": "..."}
Note: this will crash with a json.JSONDecodeError if the judge ever ignores the "respond with ONLY a JSON object" instruction and adds extra text — that's a real risk with LLMs
'''


def get_system_answer(question: str, lang: str) -> dict:
    for attempt in range(MAX_RETRIES):
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question, "language": lang, "stream": False},
            timeout=180,
        )
        if response.status_code == 500:
            print(f"    /ask returned 500 (likely rate limited), waiting {RATE_LIMIT_BACKOFF_SECONDS}s "
                  f"(attempt {attempt + 1}/{MAX_RETRIES})...", file=sys.stderr)
            time.sleep(RATE_LIMIT_BACKOFF_SECONDS)
            continue
        response.raise_for_status()
        data = response.json()
        return {
            "answer": data["answer"],
            "context": "\n\n".join(data["retrieved_chunks"]),
            "refused": data["refused"],
        }

    raise RuntimeError(f"get_system_answer still returning 500 after {MAX_RETRIES} retries")


'''
- requests.post(...) -> SENDS AN ACTUAL HTTP requst to the live server, exactly like a real client. 
The json= parameter automatically serializes the dict to JSON and sets the right content-type header
requests -> does the encoding for me unlike retrieve() in the prev task.

- "stream": False -> matches the AskRequest field from api/app.py
forcing this means we get back ONE clean JSON object.

- timeout=180 -> 180-second value " this parameter tells the requests to wait up to this many seconds
for the server to respond, and if it doesn't, give up and raise an EXCEPTION instead of hanging forever.


- response.raise_for_status() -> the server returns an error status code (4xx, 5xx)

- data["retrieved_chunks"] -> this is a list of raw text strings, one per retrieved chunk, NOT the ids, but the actual {CONTEXT} string;
which is exactly what the faithfulness and completeness judges need to check the answer against.

- "\n\n".join(data["retrieved_chunks"]) -> he judge prompts expect a single {context} string, not a list,
so this joins the chunks into one block of text, separated by blank lines so the judge can visually tell where one chunk ends and the next begins.

- "refused": data["refused"] -> this willbe used in the orchestrator to decide whether to run the full 4-check judges
pipeline, or the simplified should-it-have-refused check instead.
'''


def load_existing_results() -> dict[str, dict]:
    if not RAW_OUTPUT_PATH.exists():
        return {}
    existing = load_json(RAW_OUTPUT_PATH)
    return {r["item_id"]: r for r in existing}


def save_results(results: list[dict]) -> None:
    RAW_OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


# The ORCHESTRATOR 
def run_all() -> list[dict]:
    dataset = load_json(DATASET_PATH)
    existing = load_existing_results()
    results = list(existing.values())

    for item in dataset:
        item_id = item.get("en_id") or item.get("ar_id")
        if item_id in existing:
            print(f"  {item_id:28s} already done, skipping", file=sys.stderr)
            continue

        lang = item["language"]
        question = item["question"]
        expected_behavior = item["expected_behavior"]

        system = get_system_answer(question, lang)

        if expected_behavior == "refuse":
            results.append({
                "item_id": item_id, "language": lang, "type": item["type"],
                "question": question, "case": "should_refuse",
                "correctly_refused": system["refused"], "answer": system["answer"],
            })
            print(f"  {item_id:28s} should_refuse  correctly_refused={system['refused']}", file=sys.stderr)
            save_results(results)
            continue

        if system["refused"]:
            results.append({
                "item_id": item_id, "language": lang, "type": item["type"],
                "question": question, "case": "unexpected_refusal",
                "answer": system["answer"],
            })
            print(f"  {item_id:28s} UNEXPECTED REFUSAL (should have answered)", file=sys.stderr)
            save_results(results)
            continue

        checks = {
            "faithfulness": run_judge("faithfulness", question=question, context=system["context"], answer=system["answer"]),
            "relevance": run_judge("relevance", question=question, answer=system["answer"]),
            "completeness": run_judge("completeness", question=question, context=system["context"], answer=system["answer"]),
            "language": run_judge("language", question=question, answer=system["answer"], language=lang),
        }
        results.append({
            "item_id": item_id, "language": lang, "type": item["type"],
            "question": question, "case": "answered",
            "answer": system["answer"], "context": system["context"], "checks": checks,
        })
        print(f"  {item_id:28s} faith={checks['faithfulness']['score']}  "
              f"rel={checks['relevance']['score']}  comp={checks['completeness']['score']}  "
              f"lang={checks['language']['score']}", file=sys.stderr)
        save_results(results)

    return results


'''
expected_behavior == "refuse" (the 16 should_refuse items) — there's no expected_answer to check faithfulness/completeness against, so we don't run the 4 judges at all. We just record one fact: did the system actually refuse (correctly_refused)? This mirrors exactly how Task 2 excluded these items from hit-rate/MRR and reported them separately.
system["refused"] when it shouldn't have — this is a new case Task 2 didn't have an equivalent of: a question the dataset says should be answerable, but the live system declined anyway. This is arguably one of the worst possible failures (a real customer gets no help at all), so it's worth its own explicit bucket ("case": "unexpected_refusal") rather than silently trying to run faithfulness/completeness judges against a refusal message that isn't really "an answer" in the sense those checks care about.
Normal case — answered as expected — this is where all 4 judges actually run, using the fields each one needs: faithfulness and completeness both need question + context + answer (matching their prompt templates, which have {context}); relevance only needs question + answer; language needs question + answer + language.
'''


# Aggregarte the score per LANG (and per TYPE)
CHECK_NAMES = ["faithfulness", "relevance", "completeness", "language"]


def aggregate_checks(items: list[dict]) -> dict:
    answered = [it for it in items if it["case"] == "answered"]
    if not answered:
        return {"count": 0, **{c: None for c in CHECK_NAMES}, "language_match_rate": None}
    n = len(answered)
    result = {"count": n}
    for check in CHECK_NAMES:
        result[check] = sum(it["checks"][check]["score"] for it in answered) / n
    result["language_match_rate"] = sum(1 for it in answered if it["checks"]["language"]["language_match"]) / n
    return result


def aggregate_refusals(items: list[dict]) -> dict:
    refuse_items = [it for it in items if it["case"] == "should_refuse"]
    if not refuse_items:
        return {"count": 0, "correctly_refused_rate": None}
    n = len(refuse_items)
    return {
        "count": n,
        "correctly_refused_rate": sum(1 for it in refuse_items if it["correctly_refused"]) / n,
    }

# Printing the results Report

def print_report(results: list[dict]) -> None:
    print("\n=== Answer quality, by language ===")
    for lang in ("en", "ar"):
        lang_items = [it for it in results if it["language"] == lang]
        checks = aggregate_checks(lang_items)
        refusals = aggregate_refusals(lang_items)
        print(f"\n-- {lang} --")
        print(f"  faithfulness={checks['faithfulness']:.2f}  relevance={checks['relevance']:.2f}  "
              f"completeness={checks['completeness']:.2f}  language={checks['language']:.2f}  "
              f"language_match_rate={checks['language_match_rate']:.3f}  (n={checks['count']})")
        print(f"  correctly_refused_rate={refusals['correctly_refused_rate']:.3f}  (n={refusals['count']})")

    print("\n=== Gap (EN - AR) ===")
    en_checks = aggregate_checks([it for it in results if it["language"] == "en"])
    ar_checks = aggregate_checks([it for it in results if it["language"] == "ar"])
    gaps = {c: en_checks[c] - ar_checks[c] for c in CHECK_NAMES}
    print("  " + "  ".join(f"{c}={v:+.3f}" for c, v in gaps.items()))

    print("\n=== By (language, type) ===")
    types = sorted(set(it["type"] for it in results))
    for lang in ("en", "ar"):
        for t in types:
            cell = [it for it in results if it["language"] == lang and it["type"] == t]
            if not cell:
                continue
            checks = aggregate_checks(cell)
            refusals = aggregate_refusals(cell)
            if checks["count"] == 0:
                print(f"  {lang}/{t:20s} correctly_refused_rate={refusals['correctly_refused_rate']:.3f}  (n={refusals['count']})")
                continue
            print(f"  {lang}/{t:20s} faith={checks['faithfulness']:.2f}  rel={checks['relevance']:.2f}  "
                  f"comp={checks['completeness']:.2f}  lang={checks['language']:.2f}  (n={checks['count']})")


if __name__ == "__main__":
    print("Running answer-quality checks for all dataset items (calls the live /ask endpoint + LLM judges):", file=sys.stderr)
    results = run_all()
    print(f"\nDone. {len(results)} results saved to {RAW_OUTPUT_PATH.relative_to(ROOT)}", file=sys.stderr)
    print_report(results)


