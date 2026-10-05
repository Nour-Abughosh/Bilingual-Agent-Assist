# Retrieval Metrics Report

Every number here comes from sending the dataset's raw `question` text through the exact hybrid retriever
the live `/ask` endpoint uses (`Retrieval.retrieval.retrieve("hybrid", ...)`,
BM25 + vector, RRF fusion, no reranker), and checking whether the real corpus
record(s) backing that item's answer appear in the ranked results.

**Run it**: `python eval/retrieval_metrics.py` (needs Qdrant reachable, same
requirement as the live API). Writes `retrieval_metrics_raw.json` and prints
the full report below to stdout. One command, ~70 live retrieval calls.

**Scope**: 64 of the 80 dataset items (32 EN, 32 AR). The 16 `should_refuse`
items are excluded — there is no correct chunk to rank for a deliberately
unanswerable question, so hit rate/MRR/recall/precision don't apply to them.
They're a separate, binary "did the system correctly decline" measurement,
not part of this report.

## Metrics, per language, at k = 1, 3, 5, 10

| k | Lang | Hit Rate | MRR | Recall | Precision | n |
|---|---|---|---|---|---|---|
| 1  | EN | 0.781 | 0.781 | 0.682 | 0.781 | 32 |
| 1  | AR | 0.812 | 0.812 | 0.698 | 0.812 | 32 |
| 3  | EN | 0.938 | 0.859 | 0.891 | 0.375 | 32 |
| 3  | AR | 0.969 | 0.880 | 0.922 | 0.385 | 32 |
| 5  | EN | 1.000 | 0.875 | 0.953 | 0.238 | 32 |
| 5  | AR | 0.969 | 0.880 | 0.938 | 0.238 | 32 |
| 10 | EN | 1.000 | 0.875 | 0.984 | 0.125 | 32 |
| 10 | AR | 1.000 | 0.885 | 0.969 | 0.122 | 32 |

Precision falls as k grows by construction (precision = found / k, and there
are only 1-3 correct chunks per question, so a larger k just adds more
guaranteed-wrong slots to the denominator). Recall never reaches 1.0 at low k
because 16 of the 64 scored items are `multi_chunk` (2-3 required ids) — no
2-3-source item can have all its sources in a top-1 result. Both are the
metrics working as designed, not a defect.

## Gap: EN − AR (positive = English ahead)

| k | Hit Rate | MRR | Recall | Precision |
|---|---|---|---|---|
| 1  | −0.031 | −0.031 | −0.016 | −0.031 |
| 3  | −0.031 | −0.021 | −0.031 | −0.010 |
| 5  | +0.031 | −0.005 | +0.016 | +0.000 |
| 10 | +0.000 | −0.010 | +0.016 | +0.003 |

At the blended language level, **the gap is small and inconsistent in
sign** — Arabic is actually slightly ahead at k=1 and k=3, English pulls
slightly ahead at k=5. Every value sits inside ±0.03. Read in isolation,
this table says "no real language problem." It's the wrong table to stop
at — see the per-type breakdown below.

## Per (language, type) breakdown, at k = 5

| Language / Type | Hit Rate | MRR | Recall | Precision | n |
|---|---|---|---|---|---|
| en / simple_factual | 1.000 | 0.958 | 1.000 | 0.200 | 12 |
| en / exact_value | 1.000 | 0.938 | 1.000 | 0.200 | 8 |
| en / multi_chunk | 1.000 | 0.875 | 0.812 | 0.350 | 8 |
| en / informal_english | 1.000 | 0.500 | 1.000 | 0.200 | 4 |
| ar / simple_factual | 1.000 | 0.958 | 1.000 | 0.200 | 12 |
| ar / exact_value | 1.000 | 0.938 | 1.000 | 0.200 | 8 |
| ar / multi_chunk | 1.000 | 0.938 | 0.875 | 0.375 | 8 |
| **ar / dialect_arabizi** | **0.750** | **0.417** | **0.750** | **0.150** | 4 |

**`ar/dialect_arabizi` is the only cell in the entire table that misses
hit_rate ceiling (1.000) at k=5.** Every other language/type combination —
including the parallel `en/informal_english` cell — hits everything by k=5.
`ar/dialect_arabizi`'s MRR (0.417) is roughly half of every other cell's
(0.875-0.958), and its precision (0.150) is the lowest measured anywhere.
This is the cell the blended EN/AR gap table above completely hides.

## Matched pairs (20 pairs), hit_rate@5 / MRR@5, side by side

Same underlying question and source content on both sides — a gap here is
attributable to language, not question difficulty.

| Pair | EN Hit@5 | EN MRR@5 | AR Hit@5 | AR MRR@5 | Gap (EN−AR MRR) |
|---|---|---|---|---|---|
| pair_001 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_002 | 1 | 0.500 | 1 | 1.000 | −0.500 |
| pair_003 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_004 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_005 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_006 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_007 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_008 | 1 | 0.250 | 1 | 1.000 | −0.750 |
| pair_009 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_010 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_011 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_012 | 1 | 1.000 | 1 | 1.000 | 0.000 |
| pair_013 | 1 | 0.500 | 1 | 1.000 | −0.500 |
| pair_014–019 | — | should_refuse pair | — | (no retrieval metric) | — |
| pair_020 | 1 | 0.250 | 1 | 0.333 | n/a — see note |

*(pair_020 pairs `en_informal_001` ("data ive got left") against
`ar_dialect_arabizi_002` ("رصيدي") by design — the one matched pair that's
deliberately cross-type as well as cross-language, so its gap isn't an
apples-to-apples comparison. Both sides of it are independently on the
10-worst-questions list below — #2 and #4 — which is itself informative:
this is the one matched pair where *both* languages fail on the same
underlying "balance" polysemy problem at once.)*

**Every single non-refuse matched pair where the two sides differ has
Arabic tied or ahead of English**, never the reverse. The three pairs
with any gap at all (002, 008, 013) are all cases where the *English* side
scored lower — informal/casual English phrasing costing rank, mirroring the
same "colloquial phrasing loses to the corpus's formal wording" mechanism
that drives the Arabic dialect problem, just less severely. On matched,
directly-comparable content, Arabic is not the weaker language — it's
**dialect/informal phrasing** that's the weaker input style, and it happens
to exist only on the Arabic side in this dataset (`dialect_arabizi`) while
its English counterpart (`informal_english`) is a milder version of the
same effect.

## The 10 worst questions

Ranked by MRR@10 (lowest first — this treats "never found in top 10" and
"found very late" uniformly; ties broken by dataset order).

**1. `ar_dialect_arabizi_001`** — mrr@10=0.167, **hit@5=0** (worst item in the set)
> "شو بدي اعمل لأشحن خطي؟" (colloquial: "what should I do to top up my line?")

Expected `short-codes:015` ("150 اشحن خطك" — press *150* to refill your
line). Not found until **rank 6**. The five chunks ranked ahead are almost
entirely Orange Money content (wallet overview, lost/stolen phone, transfer
safety tips) plus one roaming FAQ — none about topping up a phone line.
Cause: the verb **"اشحن" (top up/charge)** is used both for refilling a SIM
line (the correct answer) and, in the far larger Orange Money page, for
recharging the Orange Money wallet ("اعاده شحن"). The colloquial phrasing
doesn't carry any of the short-codes page's distinguishing formal vocabulary
("خطك" aside), so the retriever falls back on raw "شحن" term overlap and
Orange Money's much larger chunk volume wins.

**2. `en_informal_001`** — mrr@10=0.250
> "yo how do i check how much data ive got left"

Expected `short-codes:014` ("Check your Balance", *155#). Found at rank 4,
behind an Orange Money balance-check chunk and two unrelated roaming/data
chunks. "how much data ive got left" doesn't lexically resemble "Check your
Balance" at all — it's a genuine informal-paraphrase gap, not a language
issue (see `en_informal_004` below for the same pattern).

**3. `en_informal_004`** — mrr@10=0.250
> "whats the code to top up my line with a scratch card"

Expected `short-codes:015`. Found at rank 4, behind three Orange
Money "top up wallet via bank card" chunks. The query explicitly says
"scratch card" (which should disambiguate from Orange Money's "bank card"
top-up), but "top up ... card ... balance" lexical overlap with the larger
Orange Money page still wins the ranking.

**4. `ar_dialect_arabizi_002`** — mrr@10=0.333
> "كيف بقدر أعرف رصيدي؟" ("how can I know my balance?")

Expected `short-codes:014`. Found at rank 3, behind Orange Money's
"كيف بقدر اعرف رصيد حسابي؟" — near-identical phrasing, wrong service. A
third near-duplicate chunk exists too (`mobile-lines:014`, balance via
WhatsApp self-service). **"رصيد" (balance) is genuinely overloaded across
three separate pages in this corpus** (line credit, Orange Money wallet,
WhatsApp self-service), and nothing in this query disambiguates which one
is meant.

**5. `ar_dialect_arabizi_004`** — mrr@10=0.333
> "shu el code la ma3rifat el rasid" (Arabizi, Latin-script transliteration)

Same intent as #4, found at rank 3 this time behind two *other*
short-codes entries (hide-my-number, my-own-number) that share the generic
"*XXX#, press this code" phrasing pattern rather than the actual balance
content — evidence the retriever is partly matching short-code-listing
*format*, not meaning, once the query itself is transliterated out of
Arabic script.

**6. `en_simple_factual_008`** — mrr@10=0.500
> "How can I replace my SIM card?"

Expected `mobile-lines:007`. Found at rank 2, beaten by
`international-roaming:017`, which is an almost word-for-word duplicate
("SIM card replacement :" / "You can replace your SIM card by visiting any
of Orange shops.") on a *different page*. This is a corpus content-duplication
issue, not a query-understanding failure — two pages answer the same
question with near-identical text.

**7. `en_exact_value_006`** — mrr@10=0.500
> "What are the fees for top up service?"

Expected `orange-money:089` ("What are the fees for using this service?"),
beaten at rank 1 by `orange-money:086` ("What are the minimum and maximum
top-up limits?") — two adjacent FAQ entries on the *same page* about the
*same feature*, one about fees and one about limits, with heavy shared
vocabulary. Same duplicate-content mechanism as #6, one page instead of two.

**8. `en_multi_chunk_002`** — mrr@10=0.500
> "Is fiber better than ADSL, and what happens to my old plan..."

Expects both `fiber-adsl:006` and `fiber-adsl:032`. The first source is
found at rank 2 (fine), but the second isn't found until rank 7 — a genuine
partial-recall case: one of the two sub-questions ("what happens to my old
plan") retrieves far worse than the other ("fiber vs ADSL"), because it's
the less prominent half of a compound question.

**9. `en_multi_chunk_008`** — mrr@10=0.500
> "What are my options if I run out of my internet bundle..."

Expects `mobile-lines:001` and `mobile-lines:002`. The first is found at
rank 2; **the second is not in the top 10 at all.** The single worst
multi-chunk partial-recall case in the dataset — only one of two required
answer components is retrievable within a normal top-k window.

**10. `en_informal_002`** — mrr@10=0.500
> "my phone got stolen, what happens to my wallet now"

Expected `orange-money:024` (general lost/stolen phone security FAQ), beaten
at rank 1 by `orange-money:080` ("What should I do if my device with an
active Orange Money Visa card on Google Wallet was Lost/stolen?") — which
is arguably an equally or more relevant answer, since the query explicitly
says "wallet." Worth flagging as a soft spot in the gold label itself
rather than a pure retrieval defect: a real user asking this would likely
be satisfied by either chunk.

**Failure taxonomy across these 10**: 5 of 10 (#1, 2, 3, 4, 5) trace to the
same root cause — **generic short-codes vocabulary ("balance", "top up",
"credit") is semantically overloaded with the much larger Orange Money
page**, and informal/dialect phrasing removes the few words that would
otherwise disambiguate them. 2 of 10 (#6, 7) are same-topic near-duplicate
content existing on two different pages or two adjacent FAQ entries — a
corpus issue, not a query-understanding one. 2 of 10 (#8, 9) are the
expected structural cost of `multi_chunk` items (partial recall). 1 of 10
(#10) is a borderline gold-label ambiguity, not a clean retrieval failure.

## Weakest language + type combination

**`ar/dialect_arabizi`, hit_rate@5 = 0.750, MRR@5 = 0.417** (n=4). It is the
only cell across every (language, type) combination measured that fails to
reach hit_rate=1.000 by k=5, and its MRR is roughly half of every other
cell's. Its closest relative, `en/informal_english`, shares the same
underlying mechanism (informal phrasing loses the corpus's disambiguating
vocabulary) but still reaches hit_rate=1.000 at k=5 — dialect Arabic
degrades further because it also crosses script/register (Levantine
dialect and Arabizi transliteration diverge from the corpus's Modern
Standard Arabic more than casual English diverges from the corpus's formal
English), stacking on top of the "balance/top-up" polysemy that already
hurts both languages.

## The Arabic-to-English retrieval gap: one number

**The blended, language-level gap is not the real number** — it's ±0.03
across every metric and k, and its sign flips depending on k (table above).
Quoting that number alone would say "no problem," which is false.

**The real gap lives in one cell: `ar/dialect_arabizi` vs. ceiling, hit_rate@5
gap = 0.250** (1.000 − 0.750), MRR@5 gap ≈ 0.46-0.54 against every other
cell (0.417 vs. 0.875-0.958 elsewhere). On the matched-pairs table, every
pair with any language gap at all favors Arabic, not English — so this
isn't "Arabic retrieval is worse than English," it's specifically
**dialectal/transliterated Arabic phrasing paired with lexical overload
in the corpus (the same short-code content competing against a much larger
Orange Money page) that the current hybrid retriever can't disambiguate.**
Fixing it means either enriching the short-codes chunks with more
paraphrase coverage ("line", "SIM", "credit" vs. "wallet", "account") so
BM25 has more to match against, or weighting embeddings to better separate
dialectal Arabic queries from Orange Money's dominant vocabulary — not a
general Arabic-language fix, a targeted fix for four specific short-code
FAQ entries.
