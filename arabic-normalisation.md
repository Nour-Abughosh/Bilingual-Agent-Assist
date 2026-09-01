# Arabic Normalisation Rules

Applied in `normalize_arabic()` in [Ingestion/ingest.py](Ingestion/ingest.py), to Arabic
records only (`language == "ar"`) — both the section body text and the section
heading (FAQ question), since both get indexed and searched later.

Every example below is real text pulled from the corpus (`corpus/ar/*.html`), not
synthetic.

## Rule 1: Alef forms -> bare alef

Unify أ (hamza above), إ (hamza below), آ (madda), ٱ (wasla alef) into plain ا.

- Before: `إجابات`
- After: `اجابات`

**Why:** These are the same letter with different hamza/madda marks that are
frequently dropped, added inconsistently, or mistyped by users and by some
OCR/PDF extraction paths. A query typed as `اجابات` should still match content
written as `إجابات`. Without this rule, keyword/exact-match search would treat
them as different words.

## Rule 2: Taa marbuta -> haa

Map word-final ة to ه.

- Before: `مساعدة`
- After: `مساعده`

**Why:** ة and ه are visually near-identical and are routinely confused in
casual typing (and in some fonts they render almost the same). Normalising
both to one form means a query using either spelling still matches. This does
lose a grammatical distinction (ة marks feminine nouns), but for retrieval
purposes recall matters more than that distinction.

## Rule 3: Remove tatweel

Strip the tatweel/kashida character (ـ, U+0640) entirely.

- Before: `لـ Orange Money`
- After: `ل Orange Money`

**Why:** Tatweel is a pure justification/stretching character with no
semantic content. Its presence or absence is a typographic choice, not a
spelling difference, so it should never affect matching.

## Rule 4: Remove diacritics (tashkeel)

Strip fatha, damma, kasra, sukun, shadda, and tanween marks
(U+064B-U+065F, U+0670).

- Before: `لتفعّل` (with shadda)
- After: `لتفعل`

**Why:** This corpus is undiacritized web content almost everywhere, but a
handful of diacritic marks do slip in (85 occurrences in the Orange Money
page alone). Diacritics are optional pronunciation guides in Arabic, not
required for meaning, and a query will essentially never include them. Any
stray diacritics in the source must be stripped or they'll silently break
exact-string and keyword matching against undiacritized queries.

## Digits: Arabic-Indic vs Western - decision

**Decision: normalize Arabic-Indic digits (٠١٢٣٤٥٦٧٨٩) to Western digits
(0123456789).**

**Finding:** I scanned all 7 Arabic corpus pages for Arabic-Indic digits
(U+0660-U+0669) before deciding anything. Count: **zero** occurrences,
anywhere. Every price, short code, and phone number in the Arabic pages is
already written in Western digits (e.g. `*949#`, `5 JOD`, `600500900`).

**Reason for normalizing anyway:** the corpus never uses Arabic-Indic digits,
but that doesn't mean a contact-center agent's *query* won't. Arabic-Indic
digits are common in some Arabic keyboard layouts and locales, and this
product explicitly cares about exact values (fees, transfer limits, short
codes) surviving retrieval intact. If an agent types a short code or amount
using Arabic-Indic digits, normalizing at both ingestion and query time is
what keeps that query matching Western-digit content. The rule costs nothing
(pure numeral mapping, fully reversible in meaning, no information loss) and
protects against a failure mode that just happens not to appear in this
particular 14-page corpus.

## Rule considered and not applied: alef maksura -> yaa

Common Arabic-IR normalization also unifies ى (alef maksura) with ي (yaa),
since the two are visually similar and often confused. I did **not** apply
this rule — it wasn't part of the assignment's required rule set (alef forms,
taa marbuta/haa, tatweel, diacritics, digits), and unlike the taa
marbuta/haa merge it isn't mentioned as a paired confusion the task wants
handled. Noting it here in case retrieval testing later shows it's needed.
