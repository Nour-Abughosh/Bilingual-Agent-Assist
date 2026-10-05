# Task 4: Four Experiments

Every row below comes from a real run against the live pipeline — `eval/run_experiment.py`, one variable changed at a time, everything else held at production defaults. Same fixed 14-item subset every row (7 English, 7 Arabic, `SUBSET_IDS` in `eval/run_experiment.py`), so comparisons are apples-to-apples. **Sample size caveat, applies to every row**: n=7 per language (n=5 for E1, see below) — a single item flipping shifts a score by roughly 0.14-1.0 points. Read differences smaller than that as directional hints, not settled facts.

**Run it**: `python eval/run_experiment.py` (needs the API's dependencies importable, Qdrant up, `LLAMA_API_KEY` set). Safe to re-run — already-completed configs are skipped, so a crash or rate limit never loses prior progress. E1 additionally needs `python eval/prepare_chunk_experiments.py` run once first, to build the 3 fixed-size comparison collections.

**Metrics measured**: `hit_rate@5` (did the correct content appear in the top 5 retrieved chunks — cheap, no LLM cost), faithfulness (1-5, LLM-judged, same rubric as Task 3), latency (full retrieve+generate wall time), cost (LLM generation cost only — embedding is free either way, local or Globitel).

## Master table

| Experiment | Value | Lang | hit_rate@5 | Faithfulness | Latency | Cost | Conclusion |
|---|---|---|---|---|---|---|---|
| E1_chunk_size | structure (baseline) | en | 1.000 | — | — | — | Baseline, measured separately (see below) |
| E1_chunk_size | structure (baseline) | ar | 0.600 | — | — | — | Baseline, measured separately (see below) |
| E1_chunk_size | fixed_250 | en | 0.800 | 4.71 | 2.91s | $0.000177 | Worse than baseline (0.8 vs 1.0) |
| E1_chunk_size | fixed_250 | ar | 0.600 | 4.71 | 7.28s | $0.000200 | Ties baseline |
| E1_chunk_size | fixed_500 | en | 0.800 | 5.00 | 4.75s | $0.000199 | Worse than baseline |
| E1_chunk_size | fixed_500 | ar | 0.600 | 4.71 | 7.92s | $0.000240 | Ties baseline |
| E1_chunk_size | fixed_750 | en | 1.000 | 5.00 | 7.55s | $0.000225 | Ties baseline, at 2.6x the latency |
| E1_chunk_size | fixed_750 | ar | 0.600 | 5.00 | 10.43s | $0.000270 | Ties baseline, at higher latency |
| E2_top_k | 3 | en | 0.857 | 4.43 | 3.75s | $0.000196 | Best faithfulness/latency trade-off |
| E2_top_k | 3 | ar | 0.857 | 4.71 | 8.09s | $0.000194 | Best faithfulness/latency trade-off |
| E2_top_k | 5 (old default) | en | 1.000 | 4.29 | 8.26s | $0.000222 | Worst faithfulness of the 3, no speed benefit over 3 |
| E2_top_k | 5 (old default) | ar | 0.857 | 4.29 | 7.91s | $0.000210 | Worst faithfulness of the 3 |
| E2_top_k | 10 | en | 1.000 | 5.00 | 11.51s | $0.000300 | Best quality, ~3x latency of top_k=3 |
| E2_top_k | 10 | ar | 1.000 | 4.71 | 10.40s | $0.000254 | Best quality, ~1.3x latency of top_k=3 |
| E3_embedding_model | minilm_en | en | 1.000 | 4.71 | 5.61s | $0.000210 | Fine on English alone |
| E3_embedding_model | minilm_en | ar | 0.429 | 4.00 | 6.33s | $0.000171 | Textbook English-only-model failure on Arabic |
| E3_embedding_model | multilingual_e5 (old default) | en | 1.000 | 4.71 | 7.38s | $0.000230 | Solid, but slowest of the 3 real candidates |
| E3_embedding_model | multilingual_e5 (old default) | ar | 0.857 | 4.14 | 7.66s | $0.000209 | Solid, lowest AR faithfulness of the 3 |
| E3_embedding_model | globitel_bge | en | 1.000 | 4.57 | 4.38s | $0.000211 | Tied hit rate, ~40% faster, tiny faithfulness dip |
| E3_embedding_model | globitel_bge | ar | 0.857 | 4.43 | 7.09s | $0.000190 | Tied hit rate, best AR faithfulness of the 3 |
| E4_prompt_version | v1 (current) | en | 1.000 | 5.00 | 5.15s | $0.000228 | Best EN faithfulness of the 3 |
| E4_prompt_version | v1 (current) | ar | 0.857 | 4.57 | 8.79s | $0.000206 | Tied-best AR faithfulness |
| E4_prompt_version | v2 (naturalness-focused) | en | 1.000 | 4.71 | 5.46s | $0.000242 | Worse faithfulness than v1, naturalness not directly measured here |
| E4_prompt_version | v2 (naturalness-focused) | ar | 0.857 | 4.43 | 8.71s | $0.000223 | Worse faithfulness than v1 |
| E4_prompt_version | v3 (completeness-focused) | en | 1.000 | 4.14 | 7.48s | $0.000250 | Worst EN faithfulness of the 3; completeness not directly measured here |
| E4_prompt_version | v3 (completeness-focused) | ar | 0.857 | 4.57 | 7.87s | $0.000231 | Tied-best AR faithfulness |

**E1's baseline row has no faithfulness/latency/cost** because it reuses E3's `multilingual_e5` retrieval+generation numbers exactly (same collection, same model) — only `hit_rate@5` needed a separate measurement, using the same content-containment method as the 3 fixed-size rows (see below) instead of the id-match method the rest of the table uses.

## Why E1 needed a different hit-rate method, and what that costs

`hit_rate@5` everywhere else in this table checks exact chunk ids against the dataset's known-correct id. Fixed-size chunks don't have those ids — they're new, synthetic chunks that don't align 1:1 with the original structure-based records. So E1's `hit_rate@5` instead checks whether the dataset's `expected_answer` text literally appears inside a retrieved chunk — a fair, consistent method across structure-based and all 3 fixed sizes, but **not comparable to E2/E3/E4's numbers**, and it necessarily excludes `multi_chunk` items (2 of the 7-per-language subset), since a combined answer spanning two sources can't survive intact in any single chunk regardless of chunking strategy. E1's n is therefore 5 per language, not 7 — smaller sample, wider noise band than the rest of the table.

## Per-experiment conclusions

**E1 (chunk size): keep structure-based, no change.** Tested fairly against all 3 fixed sizes with the same method — structure-based tied or beat every one of them (EN 1.0 vs. fixed-size's 0.8/0.8/1.0; AR flat at 0.6 across all 4 options). This isn't "we didn't get to test it" — it's a real, fair, measured result: fixed-size chunking never wins here.

**E2 (top_k): 4, down from 5 — revised from an initial `top_k=3` pick.** `top_k=5` (the old default) is dominated by `top_k=3` on the original 7-item/language subset — worse faithfulness on both languages, no latency advantage. `top_k=10` scores best on quality but costs 1.3-3x the latency for a system whose whole purpose is a live phone call.

Re-measured against the full 64-item answerable set (Task 5), `top_k=3` dropped EN `hit_rate@5` from 1.000 to 0.969 — one item, `en_informal_001`, whose correct source ranks 4th, just outside the top-3 window. That's a known, pre-existing weak spot (informal phrasing), not a new failure, but it exceeds the task's 2% quality-loss ceiling as measured. `top_k=4` recovers that exact item (EN hit_rate@5 back to 1.000) while still beating the old default of 5 on latency (EN p50 6.28s→5.79s, p95 14.07s→11.90s) and cost (~9% lower on both languages). Final decision: **`top_k=4`**, not 3 — see `measure_optimizations.py`.

**E3 (embedding model): switch to `globitel_bge`, from `multilingual_e5`.** Tied retrieval quality, a faithfulness wash (tiny EN dip fully offset by an AR gain), and meaningfully faster + free. This was the one row that turned into a real production incident mid-experiment — see the language-disagreement section below, it's the most important finding in this whole task.

**E4 (prompt version): keep v1, no change.** v1 beat both alternatives on the one thing this sweep actually measured (faithfulness). Honest limitation: v2/v3 were designed to improve naturalness/completeness specifically, and this sweep never measured either — so "v1 wins" is a real but narrow claim, not proof the other two don't help where they were meant to.

## Where the two languages disagreed, and how it was resolved

This is the finding the whole task was built to surface, and it didn't come from a clean experiment row — it came from what happened when the E3 switch went live.

**What happened**: E3's sweep (`retrieve()`/`generate_answer()` called directly, bypassing the production relevance gate) showed `globitel_bge` performing at least as well as `multilingual_e5` on every language. Based on that, we switched `config.py` to `globitel_bge` and rebuilt the live API. The very next real request — "How can I check my balance?", a question that had worked correctly all session — got **wrongly refused**.

**Root cause**: `RELEVANCE_THRESHOLDS` (0.82 EN / 0.80 AR) was calibrated specifically for `multilingual_e5`'s cosine-similarity distribution. Different embedding models produce genuinely different score ranges for the same query-document pairs; the E3 sweep never exercised the gate that uses this threshold at all, so the mismatch was invisible until it hit production.

**Measuring the real fix**: ran all 80 dataset items through `globitel_bge`, scored by `expected_behavior` (answer vs. refuse), split by language:
- **Arabic**: clean separation. Only 1 of 32 answerable items scores below the highest refuse-worthy item. A threshold of ~0.575 gives 1/32 (3.1%) false-refusals, 0/8 false-accepts.
- **English**: genuine overlap, no clean cutoff exists. 2 of 32 answerable items score *lower* than the highest refuse-worthy item. The safest cutoff (0.62) keeps 0/8 refuse items wrongly accepted, at the cost of 2/32 (6.25%) real questions wrongly refused.

**This is a language disagreement in its own right, separate from the switch itself**: `globitel_bge` has measurably weaker separation between "in scope" and "out of scope" questions on English than on Arabic — the opposite direction from what the task's own framing warns to watch for, but just as real a finding.

**How it was resolved**: `RELEVANCE_THRESHOLDS` in `Retrieval/retrieval.py` is now keyed by embedding model, not just language — `{"multilingual_e5": {"en": 0.82, "ar": 0.80}, "globitel_bge": {"en": 0.62, "ar": 0.575}}` — looked up via `RELEVANCE_THRESHOLDS[config.EMBEDDING_MODEL]` everywhere it's used. This means a future model switch can't silently reintroduce this exact bug — the threshold now always tracks whichever model is actually active. Verified directly against the live rebuilt API: the previously-broken question now answers correctly (`relevance_score=0.7743`, above the new 0.62 cutoff), and a genuinely off-topic question ("What is the capital of France?", score 0.3227) still correctly refuses.

**The honest remaining cost of this decision**: switching to `globitel_bge`, even with a properly re-measured threshold, accepts a new ~6% false-refusal rate on English that didn't exist before. That's a real trade-off made in exchange for faster, free generation — not a free win, and worth someone besides the person who ran this experiment knowing that trade-off was made deliberately.

**The exact questions this affects, named, not just a percentage.** Re-running all 80 dataset items against the new thresholds identifies exactly 3 real questions at risk in the entire evaluation set:

| Language | Item | Score | Question |
|---|---|---|---|
| EN | `en_simple_factual_003` | 0.5779 | "What is Orange Fiber?" |
| EN | `en_simple_factual_004` | 0.5682 | "What is Orange Fiber Features?" |
| AR | `ar_dialect_arabizi_004` | 0.4521 | "shu el code la ma3rifat el rasid" (Arabizi: "what's the code to check my balance") |

Two patterns worth naming, not just the count:

- **Both English casualties are about the same topic — Orange Fiber.** Not random noise spread across the corpus; `globitel_bge` appears to embed this specific content area less effectively than the rest. Fiber-related questions carry more of this risk than the flat 6.25% figure implies; everything else carries less.
- **The Arabic casualty isn't new.** `ar_dialect_arabizi_004` was already a chronically weak item in Task 2's retrieval evaluation, under the *original* `multilingual_e5` model too — Arabizi (Latin-script Arabic) has been a measured weak spot for this corpus since Task 2, independent of which embedding model is active. The model switch didn't introduce this risk; it persists through it.

**Confirmed live, not just in theory**: during real testing after the switch, "What is Orange Fiber?" was asked through the actual running API and was genuinely wrongly refused — the same item identified in the table above (`relevance_score=0.5779`), reproducing exactly what this measurement predicted.

**Update: the English fiber casualties are now fixed; the Arabic one is not.** Investigated two angles before fixing anything: (1) checked whether chunk length/structure explained the low score — it didn't, fiber-adsl's average chunk length is nearly identical to a well-scoring page, and the section heading is already included in what gets embedded; (2) tried an explicit disambiguation prefix on the chunk text ("Orange Jordan Fiber Internet (fiber-optic home broadband) FAQ: ...") and *measured* it making the match worse, not better (0.6669→0.6403 cosine similarity on the clearest case) — a real negative result, reported rather than quietly dropped. The fix that worked: a topic-aware relevance threshold (0.56 vs. the general EN 0.62), scoped specifically to content whose top-retrieved topic is `fiber-adsl`. One `should_refuse` item ("5G home internet") also scores above this lower threshold, but is independently caught by the post-generation `answer_indicates_no_coverage()` check from Task 3 — verified live, not just reasoned about. `ar_dialect_arabizi_004` is unaffected by any of this (different root cause — Arabizi dialect phrasing, not a fiber-topic-specific embedding issue) and remains open.

**Live Arabic investigation, and what's actually narrow about the gap.** A live user test surfaced the Arabic equivalent: "شو هو اورنج فايبر؟" (colloquial "what is Orange Fiber") was wrongly refused under `globitel_bge` (`relevance_score=0.5268`, below the general AR threshold of 0.575). Scored all 40 Arabic dataset items to check whether the same topic-aware-threshold fix could extend safely to Arabic: it can't, cleanly — the AR `should_refuse` item "5G home internet" scores *higher* (0.5716) than this live legitimate question (0.5268), the reverse of the English case, so no single threshold admits one without admitting the other.

As a test, temporarily reverted `EMBEDDING_MODEL` to `multilingual_e5` to check whether the old model avoided this compression entirely. It looked promising at first (EN fiber items clear 0.82 comfortably at 0.887-0.891; the live AR phrasing cleared 0.80 too, at 0.8064) — but repeated live testing against the running server caught the *same* query returning two different, exactly-repeatable scores (0.8105/orange-money vs 0.8064/fiber-adsl) for identical input with no code change and no restart between them. Not ordinary float noise (a true noise source would scatter continuously, not alternate between two fixed values) — more likely a caching/threading state artifact, root cause not isolated. Reverted back to `globitel_bge` rather than ship something less predictable than a known, consistent gap.

**The gap is narrower than "colloquial Arabic phrasing" — it's specifically the "شو هو" opener.** Follow-up live testing found a near-identical phrasing, "شو خدمة اورنج فايبر" (swapping "هو" for "خدمة"), answers correctly at 0.635 — comfortably clear of threshold. So this isn't a general dialect-retrieval weakness; it's that the exact two-word colloquial opener "شو هو" produces a weak, ambiguous embedding for this topic specifically, while other phrasings (formal MSA *and* other colloquial phrasings) retrieve fine. Still open, EN-only override remains in `config.py`/`api/app.py`.

## Winning configuration

All 4 are recorded in `config.py`, each commented with the specific finding that justified it:

| Setting | Old value | New value | Changed? |
|---|---|---|---|
| `CHUNK_STRATEGY` | `"structure"` | `"structure"` | No — confirmed best, not just untested |
| `TOP_K` | `5` | `3` | Yes |
| `EMBEDDING_MODEL` | `"multilingual_e5"` | `"globitel_bge"` | Yes, with re-tuned `RELEVANCE_THRESHOLDS` |
| `PROMPT_VERSION` | `"v1"` | `"v1"` | No |

Every value in `config.py` traces back to a specific row (or, for E1, a specific fair-comparison measurement) in this table.
