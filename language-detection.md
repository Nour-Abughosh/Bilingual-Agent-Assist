# Language Detection

## Method

`detect_language()` in `api/language_detect.py` is a ratio-based Unicode
script check, not a general-purpose language-detection library
(`langdetect`, `fasttext`, etc.). Reasoning: this project only ever needs to
distinguish exactly two languages, and generic detectors are built and
tuned for dozens of languages on longer text - they're routinely unreliable
on the short, few-word questions an agent actually types. Counting Arabic
vs. Latin script characters directly is simpler, faster (no model to load),
and more accurate for this specific two-language problem.

```python
arabic_chars = count of characters in the Arabic Unicode blocks
latin_chars  = count of A-Za-z characters
ratio = arabic_chars / (arabic_chars + latin_chars)
return "ar" if ratio > 0.3 else "en"
```

If there's no alphabetic signal at all (e.g. a bare short code like `*949#`),
it defaults to `"en"`.

**Why 0.3, not 0.5:** real questions in this market code-switch - Arabic
questions routinely contain English brand/product names (`Orange Money`,
`QR code`, `WiFi`) that would drag a 50% threshold toward misclassifying a
mostly-Arabic question as English. A lower bar for "this is Arabic" better
matches how people actually type here, at the cost of being more willing to
call something Arabic when it's genuinely closer to 50/50.

**Update, Task 6:** a second, independent check was added,
`looks_like_arabizi()` - Arabic written in Latin letters/digits has zero
Arabic-Unicode signal, so no amount of tuning the ratio above could ever
catch it; a genuinely different signal was needed, not a threshold change.
It checks for (a) a digit standing in for an Arabic letter in the middle of
a word (`ba3mal`, `sh8al` - 2/3/5/6/7/8/9 for ء/ع/خ/ط/ح/ق/ص, extremely
common in Arabizi and extremely rare in real English words), and (b) a
short list of very common Levantine-Arabizi function words (`kif`, `shu`,
`wein`, `mesh`, ...). Full reasoning and what it still misses in
`dialect-tests.md`.

## Accuracy: 96.7% (29/30), up from 83.3% (25/30) before Task 6

Full 30-case labelled test set and a permanent regression test are in
`tests/test_language_detect.py`.

| Category | Cases | Correct |
|---|---|---|
| Pure English | 8 | 8/8 |
| Pure Arabic (MSA) | 5 | 5/5 |
| Arabic (Levantine dialect) | 5 | 5/5 |
| Mixed / code-switched | 5 | 4/5 |
| Arabizi (Arabic in Latin script) | 4 | **4/4** (was 0/4) |
| Edge cases (short code, single word) | 3 | 3/3 |

**On real script text - English, MSA, and dialect alike - it's perfect:
21/21, unchanged.** Adding `looks_like_arabizi()` closed the entire Arabizi
category without touching anything else - the one remaining miss is the
same pre-existing mixed-language edge case that existed before this change
(see below), not a new one.

**Detecting Arabizi correctly is necessary but not sufficient.** Routing an
Arabizi query to the Arabic pipeline gets the language right, but the query
text itself is still Latin-script, and retrieval still has to match it
against an Arabic-script index - a separate, harder problem this detector
doesn't solve. Measured directly in `dialect-tests.md`: even with detection
now at 100% for Arabizi, only 20% of Arabizi test queries retrieved the
correct answer (vs. 80% for the equivalent dialect queries written in
Arabic script). Detection was the easy part of this problem.

**The one remaining miss, unchanged by the Arabizi fix.** `"Can I pay بالفلوس نقدا at an Orange shop?"`
(expected English - the sentence is structurally an English question with
an inserted Arabic phrase) was classified `ar`, because `بالفلوس نقدا` is
enough Arabic-script characters to cross the 0.3 ratio threshold on a short
sentence. This is a real, defensible edge of a character-counting approach:
it measures script density, not which language actually carries the
sentence's grammatical structure. A genuinely ambiguous case, not a bug.

## What happens with mixed-language input in practice

For code-switched input that *does* have enough Arabic-script signal
(4 of 5 mixed test cases), detection lands on the language that has more
characters in it, and the rest of the pipeline proceeds normally from
there: that detected language picks the prompt file (`rag_answer_en.txt` /
`rag_answer_ar.txt`) and filters retrieval to same-language sources (per
`cross-language.md`'s decision). There's no separate "mixed" code path -
mixed input is not rejected or flagged, it's simply routed to whichever of
the two languages the script-ratio heuristic favors. Verified directly in
`tests/test_api.py::test_mixed_language_question_does_not_crash` - the
system always returns a coherent, non-crashing response either way, even
when the language call is the "wrong" one for a genuinely ambiguous input.
