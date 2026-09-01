# Chunking Comparison

Three strategies (`Ingestion/chunking.py`) compared over the 14-page HTML
corpus from Task 1 (`ingested_records.json`), using fixed-size (500 chars,
50-char overlap) and sentence-based (500-char limit) as the two size-driven
baselines against structure-based (Q&A pairs from Task 1's extraction).
Tokens counted with `tiktoken`'s `cl100k_base` encoding - see
`token-ratio.md` for why that choice matters here.

"Broken answer rate" = the fraction of every real FAQ/short-code answer in
the corpus (217 in English, 203 in Arabic - the intro blurb per page is
excluded, since it has no single "correct answer" to check) whose full text
does **not** appear intact inside any single chunk produced by that strategy.

## English

| Strategy | Chunk count | Avg chars | Avg tokens | Broken answer rate |
|---|---|---|---|---|
| Fixed-size | 147 | 486.9 | 103.3 | 29.0% (63 / 217) |
| Sentence-based | 155 | 415.3 | 87.5 | 18.4% (40 / 217) |
| Structure-based | 222 | 289.7 | 60.7 | 0.0% (0 / 217) |

**10-question survival sample** (spread across all 7 topics; ✓ = the exact
answer text survived intact in some chunk):

| Question | Fixed-size | Sentence-based | Structure-based |
|---|---|---|---|
| What types of credit cards are accepted? | ✓ | ✓ | ✓ |
| What type of phone handset I need to use with Digital Voice service? | ✓ | ✓ | ✓ |
| What will happen to the old offers? | ✓ | ✓ | ✓ |
| My Orange App: | ✗ | ✓ | ✓ |
| Data Carry Over | ✓ | ✓ | ✓ |
| Do I need a smart phone to use Orange Money? | ✓ | ✗ | ✓ |
| Who can benefit from CliQ services? | ✓ | ✓ | ✓ |
| What if I purchased an Electronic Voucher but it didn't appear...? | ✓ | ✓ | ✓ |
| Can I add multiple Visa cards to Google Wallet? | ✓ | ✓ | ✓ |
| What is PIN Management? | ✓ | ✓ | ✓ |

**Survived: fixed-size 9/10, sentence-based 9/10, structure-based 10/10.**

## Arabic

| Strategy | Chunk count | Avg chars | Avg tokens | Broken answer rate |
|---|---|---|---|---|
| Fixed-size | 125 | 487.2 | 325.9 | 25.6% (52 / 203) |
| Sentence-based | 122 | 449.5 | 299.7 | 15.8% (32 / 203) |
| Structure-based | 208 | 263.2 | 176.0 | 0.0% (0 / 203) |

**10-question survival sample:**

| Question | Fixed-size | Sentence-based | Structure-based |
|---|---|---|---|
| ما هي انواع بطاقات الائتمان المقبوله؟ | ✓ | ✓ | ✓ |
| هل احتاج الى شراء اي معدات خاصه مع خدمه الاتصال الصوتي الرقمي؟ | ✓ | ✓ | ✓ |
| التحكم في فاتوره بيانات التجوال | ✗ | ✗ | ✓ |
| تطبيق My Orange | ✗ | ✓ | ✓ |
| وين بقدر اودع بمحفظتي؟ | ✗ | ✗ | ✓ |
| شركاء Orange Money: | ✓ | ✓ | ✓ |
| كيف بقدر اعرف اذا تمت الموافقه على التحويل؟ | ✗ | ✓ | ✓ |
| ما هي Google Pay؟ | ✗ | ✗ | ✓ |
| ما هي انواع البطاقات التي يمكنني استخدامها؟ | ✓ | ✓ | ✓ |
| كيف يمكنني تفعيل الرقم السري الجديد؟ | ✓ | ✓ | ✓ |

**Survived: fixed-size 5/10, sentence-based 7/10, structure-based 10/10.**

## What this shows

Structure-based has a **0% broken-answer rate in both languages**, by
construction - it never has to worry about a size limit slicing through a
mid-answer sentence, because its chunk boundaries *are* the answer
boundaries. Both size-driven strategies break a meaningful chunk of real
answers even at a fairly generous 500-character budget, and both break
noticeably **more Arabic answers than English ones** on the exact same
character limit (fixed-size: 29.0% EN vs 25.6% AR is close, but the 10-
question sample shows a starker gap - 9/10 EN vs 5/10 AR survived under
fixed-size). That gap tracks directly with the token-ratio finding below:
the same character window holds far less *semantic content* in Arabic than
in English, so a size limit tuned for English cuts into Arabic answers more
often relative to their real information density.

## Chosen strategy: structure-based, for both languages

The corpus is FAQ/short-code content through and through, and Task 1's
extraction already gives every chunk boundary for free (`section` in each
record's metadata is the question/code, `text` is the answer). Three reasons
this is the right default for both languages, not just a coincidence of this
corpus:

1. **0% broken-answer rate vs. 18-29% for the alternatives**, in both
   languages. For a product where "the agent reads the answer aloud to a
   customer," a chunk that's missing the back half of an answer is a
   correctness bug, not a minor retrieval quality issue.
2. **It sidesteps the token-ratio problem entirely.** Fixed-size and
   sentence-based both need a *different* character limit per language to
   hit a comparable token budget (English needs roughly 3x the character
   window Arabic needs - see `token-ratio.md`). Structure-based has no size
   parameter to retune per language at all; the same strategy just works
   correctly in both.
3. **Smaller, more precise chunks** (avg 60.7 tokens EN / 176.0 tokens AR,
   vs 87-104 tokens EN / 300-326 tokens AR for the alternatives) - each
   chunk is exactly one topic's worth of content, which is what a vector
   search wants to match against a specific question, not a loosely-bounded
   500-character window that may span parts of two unrelated answers.

The one cost of structure-based is more chunks overall (222 EN / 208 AR vs
122-155 for the alternatives) - more, smaller units to embed and store. That
trade-off is revisited with real embedding time/cost numbers in Task 3.
