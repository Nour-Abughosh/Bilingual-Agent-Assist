# Cross-Language Retrieval

Question: if a contact-center agent asks in Arabic, does the system retrieve
the *English* document holding the same answer (and vice versa)? Measured
with the same 10 EN + 10 AR test queries from `embedding-comparison.md`, run
**without** a language filter, checking whether the other language appears
anywhere in the top-5 results.

## Measured

| Model | Arabic query -> English doc in top-5 | English doc ranked #1 | English query -> Arabic doc in top-5 | Arabic doc ranked #1 |
|---|---|---|---|---|
| MiniLM (English) | 0/10 | 0/10 | 2/10 | 0/10 |
| Multilingual E5 | 1/10 | **1/10** | 2/10 | 0/10 |

MiniLM barely shows this behavior at all - it doesn't understand Arabic well
enough to deliberately cross the language boundary; the couple of Arabic
chunks that surface for English queries look more like an accident of
superficial embedding overlap than genuine semantic matching (consistent
with its 0% Arabic hit rate in `embedding-comparison.md`).

Multilingual E5 is the interesting case. A concrete real example: the query
`شو الكود لمعرفة الدقائق المتبقية للهند؟` ("what's the code to check my
remaining minutes for India?") returned `en:help-center_short-codes:004`
(the **English** short-codes chunk) as its #1 result - ahead of the correct
Arabic chunk, which landed at rank 2. The model recognized the Arabic query
and the English chunk mean the same thing well enough to rank the
translation *above* the same-language original.

## Decision: filter by language

Retrieval for the answer the agent actually gets should be **filtered to
the query's detected language** (`search(..., language=lang)` in
`embed_store.py` already supports this).

**Reasoning:**

1. **This corpus doesn't need cross-language retrieval to find the answer.**
   Task 1's corpus is built as matched English/Arabic pairs on purpose -
   "every page has an Arabic twin at the same path." Cross-language
   retrieval here isn't recovering information that would otherwise be
   missing; it's finding the *same* fact in the *other* language. Filtering
   by language costs no real recall as long as the matched pair exists,
   which for this corpus it does.

2. **Traceability requirement from Task 4.** `/ask` has to return "sources
   with page and section" that the agent can "open and verify by hand." An
   Arabic-speaking agent handed an English citation for an Arabic question
   has to context-switch languages just to verify the answer they're about
   to read aloud to a customer - exactly the kind of friction this product
   is trying to remove, not add.

3. **The measured leak isn't rare enough to ignore.** The short-codes
   example above shows the English chunk *outranking* the correct Arabic
   one, not just appearing as a low-confidence alternative. Without a
   filter, an Arabic query about content that genuinely exists in Arabic
   could still surface an English-only citation purely from an embedding-
   space quirk - a UX inconsistency with no upside, since the Arabic answer
   was available all along.

4. **Translation drift risk.** Even matched pages aren't guaranteed to be
   word-for-word identical translations - Task 1 already found the Arabic
   content is written in Levantine dialect, not a literal translation of
   the English MSA-style phrasing (`ingestion-issues.md`, finding 11). Citing
   the English source for an Arabic query risks pointing at content whose
   exact wording doesn't quite match what a native Arabic reader will act
   on.

**Caveat worth flagging for later:** a hard per-language filter assumes the
matched pair always exists. If a future content change means one language's
version of a page gets rejected during ingestion (as a hard case) while the
other language's doesn't, a strict filter would silently return "no answer"
for a question that a cross-language search *could* have answered. None of
the current 14-page corpus has that asymmetry (`help-center.html` was
correctly rejected in *both* languages, for example), but the safer design
is to filter by language as the default, and fall back to a cross-language
search only if the same-language search returns nothing above the relevance
threshold - which ties directly into the threshold-tuning work in Task 6.
