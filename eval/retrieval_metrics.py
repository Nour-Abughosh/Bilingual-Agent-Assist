import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # adds the repo root to Python's list of "places to look for importable modules", and without it, from Retrieval.retrieval import retrieve would fail.


from Retrieval.retrieval import retrieve  

DATASET_PATH = ROOT / "eval" / "dataset_v1.json"
MATCHED_PAIRS_PATH = ROOT / "eval" / "matched_pairs.json"
RECORDS_PATH = ROOT / "ingested_records.json"
RAW_OUTPUT_PATH = ROOT / "eval" / "retrieval_metrics_raw.json"

K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)



def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) # every file we need to read (dataset_v1.json, matched_pairs.json, ingested
# -records.json) is loaded the same way: read the text, parse it as JSON. And instead of repeating that everywhere, this small helper function does that once.
#  (path.read_text(encoding="utf-8")): path is a Path object from "pathlib" so it has a ".read_text()" method built in, we pass encoding="utf-8" bcz the dataset has arabic text, and relying on whatever default encoding the OS uses (windows often defaults to sm else which is risky to use).
# json.loads() takes a JSON string and turns it into Python objects (dicts, lists, etc.). Note: the s at the "loads" means "load from a string" (as opposed to "load from a file", which is json.load()). And bcz  we already have the text from read_text(), so we use loads.

def build_corpus_index(records: list[dict]) -> dict[tuple[str, str, str], str]:
    index = {}
    for record in records: 
        metadata = record["metadata"]
        if metadata["section"]:
            index[(metadata["language"], metadata["source_file"], metadata["section"].strip())] = record["id"]
    return index

'''
The problem this solves: the dataset describes each item's
"correct answer" in human terms — source_file + section (e.g. "help-center_short-codes.html" + "Check your Balance") — 
but the retriever works in terms of record ids (e.g. "en:help-center_short-codes:014").
Before we can check "did the retriever find the right chunk", we need a way to translate one into the other.
This function builds that translation table once, from the real corpus.
'''
# RECORDS is the full list of corpus chunks loaded from ingested_records.json. Each one is a dict with an "id" and a "metadata" dict containing "language", "source_file", and "section".
# INDEX is a plain dict that is being built up. the key is a tuple (langauge, source_file, section) 3 pieces of information into one hashable key, and the value is that chunk's real ID. 
# tuples work as dict keys in Python, lists don't (they are mutable so Python won't alow them). 
# IF METADATA["SECTION"] -> skips any record that has NO section at all (empty string or None), there'd be nothing meaningful to match a dataset item against.
# .STRIP() -> on the section, removes any accidental whitespace. so sentences with extra whitespaces get matched correctly.
# The type hint dict[tuple[str, str, str], str] just documents that shape: keys are 3-string tuples, values are strings (ids).


def resolve_expected_ids(item: dict, corpus_index: dict) -> list[str] | None:
    if item["type"] == "should_refuse":
        return None 

    lang = item["language"]
    source_files = item["source_file"] if isinstance(item["source_file"], list) else [item["source_file"]]
    sections = item["section"] if isinstance(item["section"], list) else [item["section"]]

    item_id = item.get("en_id") or item.get("ar_id")
    expected = []
    for sf, sec in zip(source_files, sections):
        key = (lang, sf, sec.strip())
        if key not in corpus_index:
            raise ValueError(f"{item_id}: no corpus record for source_File={sf!r} section={sec!r}")
        expected.append(corpus_index[key])
    return expected

'''
What it does, in two sentences: For one dataset question,
it looks up (in the index we just built) the real corpus id(s) that count as "the correct answer" — handling the two special cases where an item has zero correct answers (should_refuse) or several (multi_chunk).
It returns that list of correct id(s), or None if there isn't one.

How it connects to the task: the whole point of Task 2 is to check "did the retriever return the right chunk?" —
but to check that, you first need to know, for every single question in the dataset,
what the right chunk's actual id is.
resolve_expected_ids is that step: it converts "the answer is in short-codes.html, section Check your Balance" (how a human wrote the dataset)
into "en:help-center_short-codes:014" (the actual id the retriever will return).
Everything after this — running retrieval, checking hit rate/MRR — is comparing against the list this function produces. Without it,
we'd have no "correct answer" to measure the retriever's results against at all.


This is where we use the index we just built. For one dataset item, it figures out "what corpus ids count as the correct answer.
there are two cases this function has to handle: should_refuse items (no correct answer exists) and multi_chunk items (more than one correct answer).
(    if item["type"] == "should_refuse":
        return None )  -> a should_refuse item's source file/ section are NULL in the dataset. There's no chunk to look for
                            so we return NONE immediately and every caller downstream needs to check for that.
(isinstance(item["source_file"], list) else [item["source_file"]]) -> multi_chunk items store source_file/section as arrays (2-3 entries), while every other type stores a single string.
                                                                  This line normalizes both cases into a list, so the rest of the function doesn't need an if/else — a single-source item just becomes a list of one
                                                                  
(zip(source_files, sections):) ->  pairs them up index-by-index: source_files[0] with sections[0], source_files[1] with sections[1], etc. 
That's the "index-aligned arrays" convention from the dataset schema.

Inside the loop: build the same (language, source_file, section) key build_corpus_index used, and look it up.
                key not in corpus_index → raise ValueError(...) — 
                this is the "fail loudly" design choice: if a dataset item's source_file/section doesn't match anything real (a typo, a stale reference), 
                we want the whole script to crash with a clear message pointing at the exact broken item, 
                not silently skip it and quietly shrink the eval set.

sec!r -> the !r means "use repr()", which prints the string with its quotes, 
so you can see stray whitespace or invisible characters in the error message 
(e.g. 'Check your Balance ' with a trailing space would visibly show the space).
'''


def retrieve_ranked_ids(question: str, lang: str) -> list[str]:
    results = retrieve("hybrid", question, lang, top_k=MAX_K)
    return [r["id"] for r in results]

'''
This is the most important function in the system, and the only one that talks to the retrieval system.
retrieve(...) -> the exact same function the live /ask endpoint calls in production, imported at the top from Retrieval.retrieval.
so this eval measures the real deployed retriever and not a reimplemented one.

"hybrid" -> the retrieval mode (BM25 + vector, RFF fusion)

"top_k=MAX_K -> MAX_K = 10 which is the max of k values initialized at the top lines of this code.
asking for the top 10 results in one call, no mater which k we're scoring at, bcz is a chunk is correct and ranked at position 7,
thats a hit at k = 10 and a miss at k = 5 & 1.

"results" -> whatever retrieve() returns, a list of dicts, each with an "id"

"r["id"] for r in results" -> a list comprehension, for each resulr (r), keep oly its id.
this strips everythig down to just the ranked list of ids . IN THE EXACT ORDER the retriver ranked them. (thats why th function has the word "ranked").
'''

def compute_item_metrics(expected_ids: list[str], ranked_ids: list[str]) -> dict[int, dict[str, float]]:
    expected_set = set(expected_ids)
    first_hit_rank = None
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in expected_set:
            first_hit_rank = rank
            break

    per_k = {}
    for k in K_VALUES:
        top_k_ids = ranked_ids[:k]
        found = expected_set.intersection(top_k_ids)
        hit = 1.0 if found else 0.0
        mrr = (1.0 / first_hit_rank) if ( first_hit_rank and first_hit_rank <= k) else 0.0
        recall = len(found)/ len(expected_set)
        precision = len(found)/ k
        per_k[k] = {"hit_rate": hit, "mrr": mrr, "recall": recall, "precision": precision}
    return per_k

'''
* PART 1 - FIND THE FIRST HIT:
expected_set = set(expected_ids) -> converts the list to a set so in checks are fast, and so we can use .intersection() later.

enumerate(ranked_ids, start=1) -> walks the ranked list giving each item its RANK (1st, 2nd, 3rd, ...)\
instead of a 0-based index, since "rank 1" is the natural way to talk about search results.

the LOOP STOPS at the first ranked ID that's in expected_set, records its rank in first_hit_rank, and breaks. 
we ONLY care about how early the first correct CHUNK showed up, not every correct chunk's position (that's what MRR means: reciprocal rank of the first hit)


* PART 2 - COMPUTE ALL 4 METRICS:
- top_k_ids = ranked_ids[:k] — slice to just the top k results for this k value.

- found = expected_set.intersection(top_k_ids) — the actual expected ids that showed up within the top k 
(could be 0, 1, or more, for multi_chunk items).

- hit = 1.0 if found else 0.0 — hit rate is binary: "was at least one correct chunk in the top k," yes or no.

- mrr = (1.0 / first_hit_rank) if (first_hit_rank and first_hit_rank <= k) else 0.0 — 
if the first hit's rank is within this k,
MRR is 1/rank (rank 1 → 1.0, rank 2 → 0.5, rank 4 → 0.25...); otherwise 0.
Note this reuses the same first_hit_rank from Part 1 for every k — we don't recompute it inside the loop,
just check whether it falls within the current k's window.

- recall = len(found) / len(expected_set) — what fraction of all correct chunks did we find?
For a single-answer question this is the same as hit_rate (0 or 1),
but for a multi_chunk question with 2-3 expected ids, this can be a fraction like 0.5

- precision = len(found) / k — what fraction of the k slots we looked at were actually correct?
 Since there's usually only 1-3 correct answers total, this number gets smaller as k grows,
even when we're not missing anything — that's expected, not a bug.
'''


def run_all() -> dict:
    dataset = load_json(DATASET_PATH)
    records = load_json(RECORDS_PATH)
    corpus_index = build_corpus_index(records)

    per_item_results = []
    for item in dataset:
        item_id = item.get("en_id") or item.get("ar_id")
        expected_ids = resolve_expected_ids(item, corpus_index)
        if expected_ids is None:
            per_item_results.append({
                "item_id": item_id, "language": item["language"], "type": item["type"],
                "question": item["question"], "should_refuse": True,                
            })
            continue

        ranked_ids = retrieve_ranked_ids(item["question"], item["language"])
        metrics = compute_item_metrics(expected_ids, ranked_ids)
        per_item_results.append({
            "item_id": item_id, "language": item["language"], "type": item["type"],
            "question": item["question"], "should_refuse": False,
            "expected_ids": expected_ids, "ranked_ids": ranked_ids, "metrics": metrics,
        })
        print(f"  {item_id:28s} hit@5={metrics[5]['hit_rate']:.0f}  mrr@5={metrics[5]['mrr']:.3f}", file=sys.stderr)

    matched_pairs = load_json(MATCHED_PAIRS_PATH)
    results_by_id = {r["item_id"]: r for r in per_item_results}
    pair_results = []
    for p in matched_pairs:
        en_r = results_by_id[p["en_id"]]
        ar_r = results_by_id[p["ar_id"]]
        pair_results.append({"pair_id": p["pair_id"], "en": en_r, "ar": ar_r})

    return {"per_item": per_item_results, "pairs": pair_results}

'''
Setup: load the three JSON files and build the corpus index once — everything downstream reuses these.
Per-item loop: for every one of the 80 dataset items:

- item.get("en_id") or item.get("ar_id") — each item only has one of these two fields set
(English items have en_id, Arabic items have ar_id);
.get() returns None if the key's missing rather than crashing, so or picks whichever one actually exists.

- Call resolve_expected_ids (step 4). If it's None (a should_refuse item),
record a minimal result with "should_refuse": True and continue —
skip straight to the next item, since there's nothing to retrieve or score.

- Otherwise: call retrieve_ranked_ids (step 5) to hit the live retriever,
then compute_item_metrics (step 6) to score it, and store the full result —
including the raw expected_ids/ranked_ids,
which is what we'll need later to explain why something failed, not just that it did.

* Matched pairs: after scoring every item individually, results_by_id turns the flat list into a dict keyed by item_id
for fast lookup, and for each of the 20 pairs, it just pulls out the already-computed EN and AR results
and groups them together —
no new retrieval happens here, it's pure re-grouping of what we already have.
'''

def aggregate(items: list[dict], k: int) -> dict[str, float]:
    scored = [it for it in items if not it["should_refuse"]]
    if not scored:
        return {"count": 0, "hit_rate": None, "mrr": None, "recall": None, "precision": None}
    n = len(scored)
    return {
        "count": n,
        "hit_rate": sum(it["metrics"][k]["hit_rate"] for it in scored) / n,
        "mrr": sum(it["metrics"][k]["mrr"] for it in scored) / n,
        "recall": sum(it["metrics"][k]["recall"] for it in scored) / n,
        "precision": sum(it["metrics"][k]["precision"] for it in scored) / n,
    }


def print_report(results: dict) -> None:
    items = results["per_item"]
    print("\n=== Overall, by language ===")
    for lang in ("en", "ar"):
        lang_items = [it for it in items if it["language"] == lang]
        print(f"\n-- {lang} --")
        for k in K_VALUES:
            agg = aggregate(lang_items, k)
            print(f"  k={k:2d}  hit_rate={agg['hit_rate']:.3f}  mrr={agg['mrr']:.3f}  "
                  f"recall={agg['recall']:.3f}  precision={agg['precision']:.3f}  (n={agg['count']})")

    print("\n=== Gap (EN - AR) ===")
    en_items = [it for it in items if it["language"] == "en"]
    ar_items = [it for it in items if it["language"] == "ar"]
    for k in K_VALUES:
        en_agg = aggregate(en_items, k)
        ar_agg = aggregate(ar_items, k)
        gaps = {m: en_agg[m] - ar_agg[m] for m in ("hit_rate", "mrr", "recall", "precision")}
        print(f"  k={k:2d}  " + "  ".join(f"{m}={v:+.3f}" for m, v in gaps.items()))

    print("\n=== By (language, type) at k=5 ===")
    types = sorted(set(it["type"] for it in items))
    for lang in ("en", "ar"):
        for t in types:
            cell = [it for it in items if it["language"] == lang and it["type"] == t]
            if not cell:
                continue
            agg = aggregate(cell, 5)
            if agg["count"] == 0:
                print(f"  {lang}/{t:20s} (should_refuse - no retrieval metric)")
                continue
            print(f"  {lang}/{t:20s} hit_rate={agg['hit_rate']:.3f}  mrr={agg['mrr']:.3f}  "
                  f"recall={agg['recall']:.3f}  precision={agg['precision']:.3f}  (n={agg['count']})")

    print("\n=== Matched pairs, hit_rate@5 / MRR@5 ===")
    for p in results["pairs"]:
        if p["en"]["should_refuse"] or p["ar"]["should_refuse"]:
            print(f"  {p['pair_id']:10s} should_refuse pair (no retrieval metric)")
            continue
        en_m = p["en"]["metrics"][5]
        ar_m = p["ar"]["metrics"][5]
        print(f"  {p['pair_id']:10s} EN hit={en_m['hit_rate']:.0f} mrr={en_m['mrr']:.3f}  |  "
              f"AR hit={ar_m['hit_rate']:.0f} mrr={ar_m['mrr']:.3f}")

'''
SECTION BY SECTION:

* By language: for each language, filter items down to just that language,
then loop every k and call aggregate — reusing the exact function from step 8. k:2d is a format spec meaning "pad to width 2" so 1 and 10 line up visually;
.3f means 3 decimal places.

* Gap: separately grabs the EN list and AR list, aggregates both at each k,
and subtracts metric-by-metric into a gaps dict. f"{m}={v:+.3f}" —
the + in the format spec forces a + sign on positive numbers (not just showing negatives),
so you can tell direction at a glance (+0.031 vs -0.031).

* By (language, type): types = sorted(set(it["type"] for it in items)) 
collects every distinct type value present, then loops every language × type combination,
filtering items down to just that cell.
if not cell: continue skips combinations that don't exist (e.g. dialect_arabizi only exists for Arabic, not English).
The if agg["count"] == 0 check handles the should_refuse cells specially,
since aggregating them gives Nones that can't be formatted as .3f.

* Matched pairs: loops the 20 pairs, skips (with a note) the 6 that are should_refuse pairs — 
same reason as above, no "metrics" key exists on those items.
For the rest, pulls out each side's k=5 metrics directly 
(no need to call aggregate here — a pair is just 2 individual items, not a group to average).
'''

if __name__ == "__main__":
    print("Running retrieval for all dataset items (this calls the live hybrid retriever)...", file=sys.stderr)
    results = run_all()
    RAW_OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRaw per-item results saved to {RAW_OUTPUT_PATH.relative_to(ROOT)}", file=sys.stderr)
    print_report(results)
