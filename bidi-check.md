# Bidi Check: PDF vs HTML Arabic Extraction

## Method

Took one topic page that exists in both formats (`corpus/ar/help-center_mobile-lines.html`
and the Word-exported `corpus/ar/mobile_lines.pdf`, same source content) and compared
the extracted Arabic text word-for-word between the two. HTML extraction
(`extract_sections()` in `Ingestion/ingest.py`) uses BeautifulSoup on the original
markup and was treated as the ground truth, since it reads the raw text nodes
directly with no rendering/rasterization step in between. PDF extraction goes
through PyMuPDF's `get_text()` on Word's PDF export, which does depend on how the
PDF encodes and orders glyphs - the thing actually being checked.

## Finding: reversal did occur, but narrowly, not as a full-line flip

The classic bidi failure is an entire right-to-left run coming out in visual
(left-to-right reading) order instead of logical order - a whole sentence or
paragraph backwards. That did **not** happen here: paragraph order, word order,
and sentence order all came out correct and readable end-to-end in the PDF
extraction.

What was found instead is a small, consistent, localized defect: whenever the
definite article "ال" (alef + lam) is immediately followed by a hamza-bearing
alef (أ / إ / آ) - i.e. "ال" attached to a word that itself starts with a
hamza - the lam and the hamza-alef come out of PyMuPDF swapped.

| Word (meaning) | HTML extraction (correct) | PDF extraction (before fix) |
|---|---|---|
| "the internet" | `الإنترنت` (ا-ل-إ-ن-ت-ر-ن-ت) | `اإلنترنت` (ا-إ-ل-ن-ت-ر-ن-ت) |
| "Jordan" | `الأردن` (ا-ل-أ-ر-د-ن) | `األردن` (ا-أ-ل-ر-د-ن) |

In both cases the ل and the following hamza-alef trade places - a 2-character
transposition, not a reversal of the whole word or line. It reproduced
consistently everywhere this letter combination appeared in the document, not
as an isolated one-off.

## How it was detected

By direct comparison, not by inspection alone: extracted the same topic page
via both `extract_sections()` (HTML) and `extract_pdf()` (PDF) and diffed the
text. The corruption was visually obvious once both were printed side by side -
words that should have read identically didn't, and the specific letters that
differed were always the same two (ل and a hamza-alef) in the same relative
position.

## Likely cause

Word's PDF export embeds a font subset and a ToUnicode CMap that PyMuPDF uses
to map glyph IDs back to characters. The lam-alef combination is a standard
Arabic typographic ligature (rendered as a single joined glyph); it's likely
that Word's export encodes the ligature glyph for "لا"-family combinations in
a way that PyMuPDF's text-extraction order doesn't fully unwind for the
specific case of a hamza-bearing alef following the lam. This is speculative -
what's confirmed is the pattern and its consistency, not the exact mechanism
inside Word's PDF generator.

## What was NOT affected

- English text in the same PDF - unaffected, as expected (the bug is specific
  to this Arabic letter-shaping context).
- Digits/short codes/numbers - unaffected. These are Western digits throughout
  this corpus (see `arabic-normalisation.md`) and don't interact with Arabic
  letter shaping at all.
- Any other Arabic letter combination checked - no other transposition or
  reversal pattern was found. Words without a "ال + hamza-word" boundary
  extracted correctly.
- Text order at the paragraph/sentence level - confirmed correct (logical
  order preserved), only this specific 2-letter context was affected.

## Fix applied

`fix_pdf_arabic_bidi()` in `Ingestion/ingest.py`, applied to every block kept by
`extract_pdf()`:

```python
_PDF_LAM_HAMZA_ALEF_SWAP = re.compile("ا([أإآ])ل")

def fix_pdf_arabic_bidi(text: str) -> str:
    return _PDF_LAM_HAMZA_ALEF_SWAP.sub(lambda m: "ال" + m.group(1), text)
```

Deliberately scoped to the exact 3-character window (bare alef, then a
hamza-alef, then lam) rather than a blanket swap of any أل/إل substring
anywhere in the text. A blanket swap would corrupt real words that legitimately
contain that letter sequence without a preceding bare alef - e.g. `سأل`
("asked": س-أ-ل) does contain "أل" but is not a bidi artifact and must not be
touched. Verified directly:

- `اإلنترنت` → `الإنترنت` (fixed)
- `األردن` → `الأردن` (fixed)
- `سأل` → `سأل` (unchanged, as required)

Confirmed against the actual corpus by re-running extraction on
`ar/mobile_lines.pdf` after the fix - `corpus/ar` sample output now reads
`الإنترنت`, `الأردن`, `الآن` correctly (see `extraction-samples/ar_mobile_lines.cleaned.txt`).

## Scope note

This check and fix cover the PDF fixture generated from Word's PDF export
specifically (`Ingestion/prepare_formats.py`). A different PDF generator
(e.g. weasyprint) uses a different rendering/font-shaping stack and would need
this comparison redone - there's no guarantee the same defect, or any bidi
defect, would reproduce there. See `ingestion-issues.md` for the broader
tooling-substitution context.
