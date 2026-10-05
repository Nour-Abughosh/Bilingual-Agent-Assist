"""
Central configuration for the 4 tunable pipeline variables measured in
Task 4's experiments (see experiments.md for the full results table).
Each setting below gets a comment citing the specific experiment row
that justified it, once all 4 experiments are complete.
"""

# E1: chunk size - tested structure-based (current, one chunk per real
# FAQ entry) against fixed-size chunking at 250/500/750 chars, measuring
# hit rate by content-containment (same method for all 4, so directly
# comparable) rather than id-match (which can't compare across chunking
# strategies at all). Structure-based tied or beat every fixed size:
# EN hit@5 1.0 vs fixed-size's 0.8/0.8/1.0; AR hit@5 0.6 flat across all
# 4 options. No fixed size measurably won - kept as-is. See
# experiments.md, E1_chunk_size rows.
CHUNK_STRATEGY = "structure"   # "structure" or "fixed"
CHUNK_SIZE = None              # only used when CHUNK_STRATEGY == "fixed"

# Task 5: retrieval top_k - re-measured on the full 64-item answerable
# set (not just the 7/language Task 4 subset). top_k=3 initially looked
# best but dropped EN hit_rate@5 from 1.000 to 0.969 (one item,
# en_informal_001, whose correct source ranks 4th - a known,
# pre-existing weak spot, not a new failure), exceeding the 2% quality
# ceiling. top_k=4 recovers that item exactly (EN hit_rate@5 back to
# 1.000, AR unchanged at 0.969) while still beating the old default of
# 5 on latency (EN p50 6.28s->5.79s, p95 14.07s->11.90s; AR p95
# 16.01s->14.93s) and cost (~9% lower both languages). See
# measure_optimizations.py / optimization_check_raw.json.
TOP_K = 4

# E3: embedding model - globitel_bge tied multilingual_e5 on retrieval
# quality (hit_rate@5) and faithfulness on both languages in the E3
# sweep (see experiments.md), and is faster/cheaper on both. That sweep
# called retrieve()/generate_answer() directly and never exercised the
# relevance-gate logic in ask() - switching live first revealed
# RELEVANCE_THRESHOLDS (0.82 EN / 0.80 AR) was calibrated for
# multilingual_e5's cosine-similarity distribution specifically and
# does not transfer, wrongly refusing real questions. Re-measured
# directly against all 80 dataset items split by expected_behavior:
# globitel_bge's answer/refuse score distributions overlap on English
# (2/32 answer items score below the highest refuse item), so no
# threshold is fully clean there - 0.62 EN / 0.575 AR was chosen to
# keep 0/8 refuse items wrongly accepted, at the cost of 2/32 (EN) and
# 1/32 (AR) real questions being wrongly refused. RELEVANCE_THRESHOLDS
# in Retrieval/retrieval.py is now keyed by embedding model specifically
# so this can't silently happen again on a future model switch.
#
# TRIED AND REVERTED (2026-10-04): temporarily switched back to
# multilingual_e5 to test whether it avoids the globitel_bge fiber-topic
# score compression that wrongly refused real EN and AR "Orange Fiber"
# questions. EN fiber items did clear the bar comfortably (0.891, 0.887
# vs the 0.82 threshold). But the live-failing colloquial AR phrasing
# ("شو هو اورنج فايبر") turned out to sit on a genuine near-tie between
# fiber-adsl and unrelated orange-money content (~0.004 apart) - live
# testing against the running server caught it returning two different,
# exactly-repeatable scores (0.8105/orange-money vs 0.8064/fiber-adsl)
# for the identical normalized query with no code or input change and no
# restart between them. Root cause not fully isolated (reproducible
# bimodal split, not ordinary float noise, so likely a caching/threading
# state artifact rather than the embedding model itself) - not safe to
# ship either way, and it also reverts the ~40% latency/cost win that
# was the reason for switching to globitel_bge. Reverted; the Arabic
# fiber gap remains open under globitel_bge, same as before this test.
EMBEDDING_MODEL = "globitel_bge"

# E4: answer prompt version - v1 (current) beat both alternatives on
# faithfulness: v2 (naturalness-focused) scored 4.71 EN/4.43 AR vs v1's
# 5.00 EN/4.57 AR; v3 (completeness-focused, relaxed brevity) scored
# 4.14 EN/4.57 AR. Note: this sweep only measured faithfulness, not the
# completeness/naturalness v2/v3 actually targeted - a real verdict on
# whether they help there would need the full 4-check judge suite on a
# larger sample, not done here. See experiments.md, E4_prompt_version rows.
PROMPT_VERSION = "v1"

