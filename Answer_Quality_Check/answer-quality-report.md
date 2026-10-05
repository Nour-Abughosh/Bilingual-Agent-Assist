# Answer Quality Report

Measures the generated *answer*, not retrieval — Task 2 already showed retrieval can succeed while the answer still goes wrong; this measures that second half separately. Every score comes from sending the dataset's real questions through the live `/ask` endpoint (full pipeline: retrieval + generation, not a re-implementation) and then scoring the actual returned answer with an LLM judge, on 4 independent checks: faithfulness, relevance, completeness, language correctness/naturalness.

**Run it**: `python eval/answer_quality.py` (needs the API up at `API_URL`, default `http://localhost:8000`, and `LLAMA_API_KEY` set). Writes `eval/answer_quality_raw.json`, safe to re-run — already-completed items are skipped, so a crash or rate limit never loses prior progress.

**Judge**: `openai/gpt-oss-120b` via Groq, `temperature=0` for reproducible scoring. Prompts live in `prompts/judge_faithfulness.txt`, `judge_relevance.txt`, `judge_completeness.txt`, `judge_language.txt` — each scores 1-5 with a written reason, forced JSON output.

**Scope**: all 80 dataset items. 64 `should_refuse`-excluded items get all 4 checks; the 16 `should_refuse` items get a separate, simpler measurement (did the system actually decline) instead, for the same reason Task 2 excluded them from retrieval metrics — there's no `expected_answer` to check faithfulness/completeness against for a deliberately unanswerable question.

## All 4 checks, by language

| Language | Faithfulness | Relevance | Completeness | Language (naturalness) | Language match rate | n |
|---|---|---|---|---|---|---|
| EN | 4.94 | 4.84 | 4.91 | 3.81 | 1.000 | 32 |
| AR | 4.94 | 5.00 | 4.81 | 3.50 | 1.000 | 32 |

**Language (naturalness) is clearly the weakest of the 4 checks, for both languages** — roughly a full point below faithfulness/relevance/completeness, which all sit at or near ceiling (4.8-5.0). Language match rate is a perfect 1.000 for both — the system never once answers in the wrong language; the gap is entirely about *how* natural the answer sounds, not *whether* it's in the right language.

## Gap: EN − AR (positive = English ahead)

| Faithfulness | Relevance | Completeness | Language |
|---|---|---|---|
| +0.000 | −0.156 | +0.094 | +0.312 |

Faithfulness is identical between languages. Relevance slightly favors Arabic; completeness slightly favors English; both are small. **Language naturalness is the one real, consistent gap** (+0.312, English ahead) — and the worst-10 analysis below shows concretely why: the judge repeatedly flags Arabic answers as sounding formal, translated, or "marketing-copy," more often and more severely than the equivalent English flags.

## Per (language, type) breakdown

| Language / Type | Faithfulness | Relevance | Completeness | Language | n |
|---|---|---|---|---|---|
| en / simple_factual | 5.00 | 5.00 | 4.92 | 3.67 | 12 |
| en / exact_value | 5.00 | 4.75 | 5.00 | 3.88 | 8 |
| en / multi_chunk | 5.00 | 4.62 | 4.88 | 3.88 | 8 |
| en / informal_english | 4.50 | 5.00 | 4.75 | 4.00 | 4 |
| ar / simple_factual | 5.00 | 5.00 | 4.92 | 3.58 | 12 |
| ar / exact_value | 5.00 | 5.00 | 5.00 | 3.88 | 8 |
| ar / multi_chunk | 5.00 | 5.00 | 4.50 | 3.00 | 8 |
| ar / dialect_arabizi | 4.50 | 5.00 | 4.75 | 3.50 | 4 |

**`ar/multi_chunk` has the single lowest language-naturalness score of any cell (3.00)** — lower even than `ar/dialect_arabizi` (3.50), which is a little counter-intuitive at first glance. The worst-10 analysis below suggests why: synthesizing two retrieved chunks into one Arabic answer produces more stitched-together, formal-sounding phrasing than a single-source answer does — the naturalness cost isn't just about *how* a question was asked, it's also about how much synthesis the answer has to do.

## Refusal correctness (`should_refuse` items, 16 total)

| Language | Correctly refused | n |
|---|---|---|
| EN | 1.000 | 8 |
| AR | 1.000 | 8 |

This number required a real fix mid-evaluation, worth documenting since it changes how much to trust it. The system's `refused` flag is set by a **pre-generation relevance gate** (retrieval cosine similarity vs. a threshold) in `api/app.py`, checked before the LLM ever runs. The initial raw numbers were 0.375 (EN) / 0.500 (AR) — but reading the actual generated answers for every "failed" item showed **zero fabrication**: every one of the 9 initially-mislabeled items had the LLM correctly say some version of "the documentation does not cover this," exactly per its own instructions (`rag_answer_en/ar.txt`, line 3), for questions that are topically adjacent to real content (eSIM, 5G home internet, satellite phones, non-fraud refunds) but not actually documented — adjacent enough to cross the retrieval relevance threshold, even though the specific fact isn't there.

The gate was measuring the wrong signal for this failure shape. Fix: `api/app.py` now also checks the *generated answer text itself* for refusal-like phrasing (`answer_indicates_no_coverage()`, both languages) as a second, defense-in-depth layer — if the LLM says it can't answer, `refused` is now `true` regardless of what the pre-generation gate decided. This is a real production fix (every live `/ask` call benefits, not just this eval), not just a metric patch. After the fix: 8/8 correct for both languages.

**Trust caveat on this specific 1.000/1.000**: the real generation calls aren't `temperature=0` (only the judges are), so the exact answer wording can vary between runs, and the new detection is a phrase-marker heuristic, not an exhaustive one — a genuinely novel paraphrase could still slip past undetected in a future run. Treat 1.000 as "correct in every case actually observed," not as a guaranteed ceiling.

## The 10 worst answers

Ranked by the average of all 4 check scores (lowest first).

**1. `ar_multi_chunk_004`** (avg 3.75) — "كيف بقدر اشحن محفظتي بالبطاقة، وشو الرسوم؟" (how do I top up my wallet by card, and what are the fees?)
> يمكنك شحن محفظة Orange Money بالبطاقة، وتطبق الرسوم حسب قيمة الشحن: حتى 150 دينار رسوم 3.50 دينار، ومن 150 إلى 250 دينار رسوم...

Completeness=3, language=2. Gives the first fee tier but cuts off before the second tier's exact amount — an incomplete answer to a question that explicitly asked "what are the fees" (plural). The judge also flagged the phrasing as stiff/incomplete-sounding.

**2. `ar_dialect_arabizi_001`** (avg 3.75) — "شو بدي اعمل لأشحن خطي؟" (colloquial: what should I do to top up my line?)
> لتشحن خطك يمكنك إما استخدام رصيد محفظة Orange Money عبر رمز الاستجابة السريع QR أو عبر أي من معارض Orange...بعد الشحن، سيظهر الرصيد فوراً على هاتفك.

Faithfulness=3 — **a real hallucination**: "the balance will appear on your phone immediately after recharging" is not stated anywhere in the retrieved context, an invented detail. Language=3, flagged as overly formal/translated-sounding for a colloquial question. Notably, this is the same item Task 2 flagged as the single worst *retrieval* result in the whole dataset (missed the top-5 entirely) — a weak retrieval and a fabricated detail compounding on the same question.

**3. `en_exact_value_004`** (avg 4.25) — "What if i purchased an Electronic Voucher but couldn't redeem it on the desired platform?"
> Please call 1441 from an Orange line or 0777700141 from any other network, and they'll help you resolve the issue.

Relevance=3 — factually correct and fully supported (faithfulness=5), but generic: it hands off to a support line rather than addressing the specific voucher-redemption problem, because the retrieved context apparently didn't contain a more specific answer.

**4. `en_multi_chunk_002`** (avg 4.25) — "Is fiber better than ADSL, and what happens to my old plan if I switch?"
> Fiber is the fastest Internet option...If you switch from ADSL to Orange Fiber you can keep your existing fixed-line phone number active.

Relevance=3 — answers "will I keep my number" instead of "what happens to my old plan." **This directly traces back to Task 2**: this exact item's second required source chunk (`fiber-adsl:032`, the "old offers" content) only ranked 7th in retrieval, effectively invisible to generation. A retrieval gap resurfacing as a generation-quality flaw, not two unrelated failures.

**5. `en_multi_chunk_008`** (avg 4.25) — "What are my options if I run out of my internet bundle before the month ends?"
> ...you can dial *979# to control your out-of-bundle internet consumption, and you can also use the data-carry-over feature...

Relevance=4, language=3 ("control your out-of-bundle internet consumption" flagged as overly formal phrasing, not how an agent would actually speak).

**6. `en_informal_001`** (avg 4.25) — "yo how do i check how much data ive got left"
> You can check your remaining data by dialing *155# or by opening the Max it application on your phone.

Faithfulness=3 — **a real hallucination**: the context says the Max it app checks the *consumption limit*, not *remaining data* — a subtle conflation of two related-but-different things.

**7. `ar_simple_factual_004`** (avg 4.25) — "شو بقدر اعمل بمحفظتي؟" (what can I do with my wallet?)
> مع محفظة Orange Money يمكنك شحن حسابك مسبقاً، دفع فواتير Orange...

Completeness=4 (omits some deposit methods from the context), language=3 — judged as reading like "marketing copy" rather than natural spoken Jordanian customer service.

**8. `ar_multi_chunk_002`** (avg 4.25) — "هل بحتاج جهاز مودم جديد اذا حولت من ADSL لأورنج فايبر، وشو صار بالعروض القديمة؟"
> نعم، عند التحويل إلى خدمة Orange فايبر ستحصل على جهاز مودم جديد مجانًا...لا تتوفر في الوثائق معلومات عن ما سيصبح عليه العروض القديمة.

Language=2, the lowest naturalness score of any item in the top 10 — flagged specifically for "لا تتوفر في الوثائق معلومات عن..." reading as stiff and translated rather than something a Jordanian agent would actually say. Faithfulness/relevance/completeness all score 5 — this is a pure naturalness failure on an otherwise excellent answer.

**9. `ar_multi_chunk_005`** (avg 4.25) — "شو خياراتي اذا خلصت حزمة الانترنت قبل ما يخلص الشهر؟"
> إذا خلصت حزمة الإنترنت قبل انتهاء الشهر، بيتم تحويلك إلى تصفح غير محدود بسرعة أقل...

Completeness=4 (omits the rollover option present in the context), language=3.

**10. `en_simple_factual_001`** (avg 4.50) — "What types of credit cards are accepted?"
> Visa and MasterCard debit and credit cards are accepted.

Completeness=4 (context mentions broader card scheme/prepaid details not included), language=4 (passive phrasing — "are accepted" vs. the more natural "We accept...").

**What these 10 actually show**: only 2 of 10 are genuine faithfulness failures (both small, additive embellishments on otherwise-correct answers, both on informally/colloquially-phrased questions — the same pattern Task 2 found for retrieval). The dominant pattern by far is language naturalness (present in all 10, often the lowest score) and completeness (present in 6 of 10) — and completeness losses are consistently the same shape: the context has a list of 2-4 items, the answer includes only some of them. That traces directly to a real, deliberate design choice in `rag_answer_en/ar.txt`: answers are explicitly capped at 2-3 sentences for phone-readability. That's the right call for a support agent reading answers aloud — but it means completeness will structurally suffer whenever a real answer has more genuine parts than that cap allows. This is a trade-off worth naming explicitly, not a bug to silently fix.

## Hallucination rate per language, and how much to trust it

**Faithfulness score ≤ 3** (the judge's own rubric: "at least one significant unsupported claim" or worse) is the working definition of a hallucination here — score 4 is "fully supported, just loosely phrased," which is not a hallucination.

| Language | Hallucinated items | Answered n | Rate (answered only) | Rate (blended with 8 should_refuse, 0 hallucinated each) |
|---|---|---|---|---|
| EN | 1 (`en_informal_001`) | 32 | 3.1% | 2.5% |
| AR | 1 (`ar_dialect_arabizi_001`) | 32 | 3.1% | 2.5% |

**The measured hallucination rate is identical between languages: 2.5%, one small fabricated detail per language out of 40 total questions each** — both minor, additive embellishments on answers that were otherwise correct, and both on informally-phrased questions rather than formally-phrased ones. There is no measured faithfulness gap between English and Arabic in this dataset.

**How much to trust this specific number, honestly:**
- It rests on **one LLM judge's scoring, not yet independently validated** — the next required step (`judge-validation.md`: manually re-checking 20 judge decisions per language and reporting agreement) hasn't been done yet. Near-ceiling scores with very little spread (4.8-5.0 on 3 of 4 checks) are exactly the pattern that should make you want that validation before fully trusting these numbers — it's the difference between "the system is genuinely this good" and "the judge is lenient."
- The Arabic naturalness score specifically carries an extra, structural caveat: an LLM judge is documented to be weaker at judging Arabic fluency than English fluency, which is exactly why `arabic-fluency-review.md` (a native-speaker human review) is a required, separate deliverable — not yet done.
- The `correctly_refused_rate` of 1.000/1.000 should be read as "correct in every case observed in this run," not as a hard guarantee, given the generation non-determinism and heuristic marker-matching noted above.
- With only 1 hallucinated item per language (out of 32 answered each), this rate is a small-sample estimate — a couple of judge disagreements found during manual validation could meaningfully move it up or down.

**Bottom line**: 2.5% is the number to report, with the explicit caveat that it has not yet been human-validated, and that the Arabic naturalness gap (the largest, most consistent finding in this whole report) is more trustworthy as a *direction* (Arabic sounds less natural than English) than as an exact magnitude until the native-speaker fluency review confirms it.

### Hallucination - extra NOTES FOR MEEE *****
Hallucination rate is 2.5% for both English and Arabic — 1 fabricated detail out of 40 questions each, both minor additive embellishments on informally-phrased questions, not wholesale fabrication. This number is highly trustworthy: the faithfulness check it's based on had 100% human agreement in judge-validation, in both languages (60/60 and 60/60 across faithfulness/relevance/completeness combined) — zero cases where independent manual review disagreed with the judge on whether an answer was grounded in its context.

The number I'd trust less is language naturalness (3.81 EN / 3.50 AR) — not because it's wrong, but because it's the one check where independent human review found real disagreement: 75% judge-agreement on English, only 65% on Arabic, confirmed by a second, independent method (a blind native-speaker fluency read) that also found meaningful divergence from the judge's scores on Arabic specifically. So: trust the direction (Arabic sounds less natural than English) more than the exact numbers — the magnitude has real, measured uncertainty behind it that faithfulness doesn't.
