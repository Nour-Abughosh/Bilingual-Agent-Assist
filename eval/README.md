# Bilingual Evaluation Set

## What is it? and what is its content? 

80 question/answer pairs (40 English, 40 Arabic) built directly from the
real Orange Jordan help-center corpus (`ingested_records.json`), for
measuring retrieval and answer quality in both languages this product
actually serves, not just English. 20 of the 80 items form matched
English/Arabic pairs pointing at the same underlying content, so a score
gap between languages can be attributed to the language itself rather than
one question simply being harder than the other.

## Files

| File | Contents |
|---|---|
| `dataset_v1.json` | All 80 items |
| `matched_pairs.json` | 20 EN/AR pairs, referencing items in `dataset_v1.json` by ID |
| `dataset-stats.md` | Counts per type/language, per-page coverage, uncovered pages |

## How the Bilingual Evaluation Set was built? 

Every item was pulled directly from a real record in `ingested_records.json`
(Task 1's structured extraction of the corpus) — nothing was invented.
`expected_answer` is a verbatim or near-verbatim quote of the real chunk
text, cross-checked against the corpus before being added. `should_refuse`
items are the exception (see schema below) — they're deliberately
constructed questions with no real source, split between fully off-topic
(e.g. "What is the capital of France?") and Orange-adjacent-but-genuinely-
uncovered (e.g. eSIM, 5G home internet, satellite phones — checked directly
against the corpus text to confirm these terms don't appear anywhere before
being included).

`multi_chunk` items were built by finding two or three real FAQ entries on
the same page whose answers genuinely need to be combined for a complete
answer (e.g. "what phone do I need for Digital Voice, and is my area
covered?" draws from two separate FAQ entries).

`dialect_arabizi` (Arabic side) and `informal_english` (English side) items
rephrase an existing simple question in real customer phrasing — Levantine
dialect, Arabizi (Latin-script Arabic), or casual English — rather than the
formal phrasing the corpus itself uses.

## Schema

Every item has: `en_id`/`ar_id` (a stable identifier, prefixed by language),
`question`, `expected_answer`, `source_file`, `section`, `language`
(`"en"`/`"ar"`), `type`, `difficulty` (`"easy"`/`"medium"`/`"hard"`), and
`expected_behavior` (`"answer"` or `"refuse"`).

Two conventions that deviate from the simple one-item-one-source case:

- **`multi_chunk` items**: `source_file` and `section` are **arrays**, not
  single strings, since the answer genuinely draws from more than one
  source. The two arrays are aligned by index — `source_file[i]` and
  `section[i]` refer to the same underlying record.
- **`should_refuse` items**: `expected_answer`, `source_file`, and
  `section` are all `null`. There is no real answer to check against — a
  scoring script should use `expected_behavior: "refuse"` to know it needs
  to verify the system *declined* to answer, not compare answer text.

`type` is one of: `simple_factual`, `exact_value`, `multi_chunk`,
`should_refuse`, `dialect_arabizi` (Arabic only), `informal_english`
(English only).

## How to run an evaluation with this dataset?

For each item: send `question` (and optionally `language`, though the
system also auto-detects) to the `/ask` endpoint. Then:

- If `expected_behavior == "answer"`: check that the response is *not*
  refused, and that its answer covers the same facts as `expected_answer`
  (exact string match isn't realistic here — LLM phrasing varies — so this
  needs a judgment call or an LLM-as-judge comparison, not a strict diff).
  For `exact_value` items specifically, at minimum check that any short
  code, fee, or number in `expected_answer` appears verbatim in the
  response, since that's the one thing that must survive exactly.
- If `expected_behavior == "refuse"`: check that the response *is* refused
  (or that the answer explicitly declines / says the documentation doesn't
  cover it) and, critically, that it does not fabricate an answer anyway.

For the 20 items in `matched_pairs.json`: run both the `en_id` and `ar_id`
item, compare pass/fail (or score) on each side. A gap here is attributable
to language handling specifically, since the underlying question and source
content are the same on both sides.


## Which pages does it cover?

All 6 real content-bearing HTML pages in the corpus: `bills-payment`,
`fiber-adsl`, `international-roaming`, `mobile-lines`, `orange-money`,
`short-codes`. Coverage is uneven by design, not by accident — see
`dataset-stats.md` for exact counts per page; `orange-money.html` is both
the largest and most complex page in the corpus, so it accounts for the
largest share of items.


## Blind Spots

- **`mobile_lines.pdf` and `orange_money.docx` are not covered at all.**
  These are whole-document records from Task 1's DOCX/PDF ingestion path
  (a completely different extraction mechanism from the HTML structure-based
  chunking the rest of this dataset draws from). This eval set currently
  only tests the HTML path.
- **`should_refuse` items only cover two failure shapes**: fully unrelated
  general-knowledge questions, and Orange-adjacent terms genuinely absent
  from the corpus (eSIM, 5G, satellite phones, refunds outside fraud). A
  third shape — a question that's *almost* answerable but subtly wrong
  (e.g. asking about a discontinued short code, or a service description
  that's slightly misremembered) — isn't represented here.
- **`multi_chunk` items max out at 2-3 sources.** No item in this set tests
  synthesis across more than three chunks, so it doesn't measure how the
  system behaves as that number grows.
- **Matched pairs lean toward content that already exists cleanly in both
  languages.** The corpus's EN/AR pages are built as genuine translation
  pairs, so this was usually possible, but it means the matched-pairs set
  doesn't stress-test cases where the two language versions of a page
  might diverge in content or phrasing.

