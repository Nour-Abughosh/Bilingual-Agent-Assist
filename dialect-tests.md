# Dialect and Arabizi Tests

The documentation corpus is formal-ish Levantine Arabic (Task 1 already
found this - the FAQ answers use colloquial phrasing like `هلأ صار بإمكانك`,
not textbook MSA). Real customers write even less formally than that: full
dialect, and often Arabic transliterated into Latin letters (Arabizi) -
`kif ba3mal top up` instead of `كيف بعمل شحن`. Tested both against the live
`/ask` endpoint, not just the language detector in isolation, since
detecting the language correctly and actually answering correctly are two
different things.

## 10 dialect queries (Levantine, Arabic script)

| Query | Detected | Refused? | Score | Result |
|---|---|---|---|---|
| كيف بقدر افتح محفظة أورنج موني؟ | ar | No | 0.878 | Correct, complete answer |
| شو بدي اعمل لأشحن خطي؟ | ar | No | 0.840 | Correct (`*150*<card>#`), one garbled word mid-sentence (see below) |
| وين بقدر ادفع فاتورتي؟ | ar | No | 0.834 | Correct, detailed |
| كيف بقدر أعرف رصيدي؟ | ar | No | 0.862 | Correct (`*155#` + WhatsApp option) |
| شو الكود لأعرف باقة الانترنت متاعي؟ | ar | No | 0.840 | Honest "not covered" - plausible, docs may genuinely lack this |
| كيف بلغي التجوال الدولي؟ | ar | No | 0.832 | Plausible answer, not independently verified |
| ليش ما زبط معي الدفع؟ | ar | No | 0.822 | Generic but safe, no fabrication |
| بدي أبدل الشريحة تبعتي، كيف؟ | ar | No | 0.837 | **Wrong** - says "not covered," but the docs do cover SIM replacement |
| شو أرخص باقة انترنت عندكم؟ | ar | No | 0.840 | Honest "not covered" - plausible |
| كيف بقدر أوقف نغمة الانتظار؟ | ar | No | 0.806 | **Wrong** - says "not covered," but the ringback-tone short code exists |

**10/10 correctly detected as Arabic. 10/10 passed the relevance threshold
(none refused).** But passing the threshold isn't the same as answering
correctly: **2 of 10 (20%) incorrectly claimed the documentation doesn't
cover something it actually does** - `Ingestion/retrieval.py`'s hybrid
search retrieved the wrong chunk for that specific dialect phrasing, scored
it high enough to clear the threshold, and the model then honestly (but
wrongly) reported no coverage rather than hallucinating a wrong answer.
That's the safer failure mode, but it's still a real answer the agent
didn't get.

**What actually broke, specifically:** both misses trace to vocabulary, not
grammar. `بدي أبدل الشريحة تبعتي` uses `تبعتي` (a Levantine possessive
particle - "mine/my [thing]") instead of the possessive suffix the indexed
FAQ heading uses (`استبدال شريحه الخط`, no `تبعتي`-style construction at
all); `نغمة الانتظار` ("waiting/hold tone" - a generic description) doesn't
share vocabulary with the documentation's actual product name, `دندنة`
("Dandana," a brand name for the ringback-tone service). Dialect grammar
itself (verb forms like `بقدر`/`بدي`, question words like `شو`/`وين`) caused
zero failures across all 10 queries - every miss was a case where the
dialect speaker's *word choice* for a concept diverged from the specific
term the documentation happens to use, which would arguably trip up a
literal-minded MSA speaker too.

**A second occurrence of the foreign-language-leak glitch** (first seen in
Task 4's `ask-examples.md`): the top-up answer above rendered as `بحذاف`
followed by a garbled `irl` fragment mid-word, where the intended word was
almost certainly `بحذافيرها` ("precisely/exactly"). Same category of defect
as the stray Chinese phrase found earlier and in this task's synthetic
conflict test (see `edge-cases.md`) - a real, if infrequent, generation
reliability issue with this model, not specific to dialect input.

## 5 Arabizi queries (Latin script)

| Query | Detected | Refused? | Score | Result |
|---|---|---|---|---|
| kif ba3mal top up la mahfazti | ar | **Yes** | 0.800 | Refused - borderline, just under threshold |
| shu el code la ma3rifat el rasid | ar | No | 0.805 | **Correct** (`*155#`) |
| kifak bado ghayer el sim | ar | **Yes** | 0.785 | Refused |
| wein badfa3 el fatora | ar | **Yes** | 0.778 | Refused |
| kif ba9dar aw2af el ringback tone | ar | **Yes** | 0.785 | Refused |

**5/5 correctly detected as Arabic** - the heuristic in
`api/language_detect.py` (`looks_like_arabizi()`: digits standing in for
Arabic letters mid-word, plus a short list of common Levantine-Arabizi
words) works exactly as intended here; without it, every one of these would
have silently gone to the English pipeline instead. **But only 1 of 5 (20%)
actually retrieved the correct answer.** Detection is not the bottleneck for
Arabizi - retrieval is.

**The direct, controlled comparison that proves it:** `وين بقدر ادفع فاتورتي؟`
(dialect, Arabic script - row 3 in the table above) scored 0.834 and
answered correctly. Its Arabizi equivalent, `wein badfa3 el fatora`, scored
0.778 and was refused. Same question, same underlying documentation, same
detected language - the only thing that changed is the script the query was
typed in, and that alone was enough to drop the retrieval score below
threshold. `multilingual-e5-base` has some tolerance for transliterated
Arabic (query 2 above proves it can work), but not consistently enough to
trust for this corpus.

## The measured cost, stated as a number

| | Detected correctly | Retrieved/answered correctly |
|---|---|---|
| Dialect (Arabic script) | 10/10 (100%) | 8/10 (80%) |
| Arabizi (Latin script) | 5/5 (100%) | 1/5 (20%) |

Dialect costs relatively little - the documentation is already dialectal
enough, and the ~20% miss rate traces to specific vocabulary gaps, not
grammar, the kind of gap that would affect a literal MSA reader too.
**Arabizi costs far more - an 80% failure rate on retrieval**, even though
every single query was correctly *routed* to the Arabic pipeline. Detecting
the language was the easy 20% of this problem; matching a Latin-script
query against an Arabic-script index is the hard 80% that a heuristic
detector can't fix, because it isn't a detection problem at all.

**Not fixed here, stated plainly:** a real fix would mean transliterating
Arabizi to Arabic script before retrieval (a rule-based mapping table, or a
dedicated LLM call), not just detecting that it's Arabic. That's follow-up
work, not something this task's scope covers - what this task does is what
it asks for: measure the real cost, honestly, rather than claim the
heuristic "solves" Arabizi because it stops the system from crashing or
mislabeling the language.
