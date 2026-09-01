# Arabic Keyword Search Notes

## What the analyser does

`analyze(text, lang)` in `Ingestion/retrieval.py` is the single function
both the BM25 index (built once, at startup, over the whole corpus) and
every incoming query pass through:

```python
def analyze(text, lang):
    if lang == "ar":
        text = normalize_arabic(text)
    else:
        text = text.lower()
    return _TOKEN_RE.findall(text)  # \w+, Unicode-aware
```

For Arabic, that's the exact same `normalize_arabic()` from
`Ingestion/ingest.py` used at ingestion time (Task 1): alef forms unified
to bare alef, taa marbuta mapped to haa, tatweel and diacritics stripped,
Arabic-Indic digits converted to Western digits (full reasoning for each
rule is in `arabic-normalisation.md`). After normalizing, the text is
tokenized with a Unicode-aware `\w+` regex, which correctly splits Arabic
script into words (Python's `\w` matches Unicode letter categories, not
just ASCII).

## Why this matters: the corpus is normalized, so the query has to be too

The BM25 index is built over the **already-normalized** chunk text (Task 1
normalizes every Arabic record before it's stored). If a query were
tokenized without running through the same `normalize_arabic()` step first,
it would be searching for tokens that may not exist anywhere in the index -
not a crash, not a low score, just silent, wrong-looking results with no
error to point at the cause. This is exactly the failure mode the task
description warns about ("the keyword side will fail silently").

## Proof: a normalized query matches normalized content that an unnormalized one misses

Real query against the real index, not a synthetic example. Query:

> كيف افتح محفظة اورنج موني بدون رسوم؟
> ("how do I open an Orange Money wallet without fees?")

The query uses `محفظة` (wallet, spelled with taa marbuta ة). Every chunk in
the index stores this word as `محفظه` (spelled with haa ه instead) - Task
1's `normalize_arabic()` already converted every occurrence during
ingestion. So:

**Tokenized without normalization** (`محفظة` kept as-is): `['كيف', 'افتح',
'محفظة', 'اورنج', 'موني', 'بدون', 'رسوم']`. The token `محفظة` never appears
anywhere in the index - every stored instance is `محفظه`. Top BM25 result:
`ar:help-center_orange-money:073` (score 6.317) - a chunk that happens to
share other words with the query, **not** the one about wallet fees.

**Tokenized with `normalize_arabic()` applied** (matching the analyser's
real behavior): `['كيف', 'افتح', 'محفظه', 'اورنج', 'موني', 'بدون', 'رسوم']`
- `محفظة` became `محفظه`, now identical to what's actually indexed. Top BM25
result: `ar:help-center_orange-money:004`, *"كم رسوم فتح محفظه Orange
Money؟"* ("what are the fees to open an Orange Money wallet?", score
7.932) - exactly the right chunk, and it wasn't in the unnormalized run's
top 3 at all.

One normalization rule, one respelling choice a real user would make
without thinking about it, and the correct answer silently disappears from
keyword search unless the query goes through the same pipeline the corpus
did. This is why `analyze()` is one function shared by both sides, not two
separately-written tokenizers that happen to agree today.

## What's NOT handled by this analyser

- **Stemming/lemmatization.** Arabic is heavily inflected (broken plurals,
  verb conjugation patterns) and this analyser does none of that - it only
  normalizes spelling variants, not word forms. `محفظة` / `محفظه` (spelling)
  is handled; `فتح` / `يفتح` / `افتح` (open / he opens / I open - different
  verb forms of the same root) is not. This is a real recall gap for
  keyword search specifically; vector search's semantic matching largely
  covers for it, which is itself part of the case for hybrid over
  keyword-only (see `hybrid-results.md`).
- **Stop words.** No Arabic or English stop-word list is applied. Common
  short words (`من`, `في`, `and`, `the`) get indexed like any other token.
  BM25's own term-frequency weighting downweights very common terms
  naturally, so this wasn't found to cause problems in testing, but it's
  worth naming as a simplification rather than a deliberate design choice
  with evidence behind it.
