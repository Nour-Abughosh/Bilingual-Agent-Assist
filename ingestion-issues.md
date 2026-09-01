# Ingestion Issues

Every problem found while building the pipeline, how it was handled, and which
inputs the pipeline rejects outright with a clear error.

## 1. HTML pages are mostly boilerplate

The Orange Jordan help-center pages carry a large multi-level navigation menu,
an apps menu repeated per section, a footer, a breadcrumb, an exposed FAQ
search form, a cross-topic link list, and four CTA blocks ("ask a new
question", "was this helpful", "report a problem", "still need more help") -
all surrounding a comparatively small amount of real content. Several of these
(breadcrumb, search form, cross-topic links, CTAs) sit *inside* the page's
main-content container, so a naive "keep everything inside `<main>`" rule
would still index most of the boilerplate.

**Handled by:** structure-aware extraction (`extract_sections()` in
`Ingestion/ingest.py`) that targets the specific elements holding real content
(`views-accordion-header`/`views-field-body` for FAQ pairs, `eck-entity` for
short codes) rather than trying to strip boilerplate by tag name. Everything
else is excluded by construction, not detected and removed.

## 2. `short-codes.html` was initially misdetected as boilerplate-only

First pass of the pipeline reported 0 sections for `help-center_short-codes.html`
in both languages, the same as the genuinely-empty landing page. Investigation
showed this page uses a completely different Drupal content type (`eck-entity`
records, not the FAQ accordion pattern) - it has dense, high-value content
(exact dial codes like `*949#`), not boilerplate. Missing this would have
silently dropped exactly the kind of exact-value content the project cares
most about.

**Handled by:** `extract_short_code_sections()`, a second extraction pattern
tried alongside the FAQ pattern, keyed on the `eck-entity` / `field--name-field-label`
/ `field--name-title` / `field--name-field-body` classes.

## 3. Each short code is rendered twice on the page

The short-codes page shows every code in two places: a compact tab-list widget
(code + short title only) and a fuller detail block (code + title + a longer
body sentence). Naive extraction would index each code twice.

**Handled by:** dedup by code in `extract_short_code_sections()`, preferring
the entity that has a body field when both exist.

## 4. Short-code label/body inconsistency in the source data

Some codes' label field omits the `*`/`#` that the body text uses, e.g. label
`979` vs. body text `"Press *979# to control your out of bundle internet
consumption."`. This is a real inconsistency in Orange's own content, not an
extraction bug - not "fixed" since it's not clear which form is authoritative.
Noted here so it isn't mistaken for a pipeline defect later.

## 5. `help-center.html` (the topic-index/landing page) is genuinely boilerplate-only

Unlike `short-codes.html`, this one really has no content of its own -
`main#content` on this page is topic links and CTA prompts, nothing else, in
both languages. This became the real-world example for the boilerplate-only
hard case rather than a synthetic one.

**Handled by:** rejected with `BoilerplateOnlyError` - "extracted no
FAQ/short-code content - only navigation and boilerplate."

## 6. The assignment's fixture-generation tools don't exist on Windows

`pandoc`, `weasyprint`, `poppler-utils` (`pdftoppm`, `pdftotext`), and
`imagemagick` are Linux/apt packages with no direct Windows equivalent
available in this environment. Substituted, per tool:

| Assignment tool | Used instead |
|---|---|
| `pandoc` (html→docx) | Microsoft Word COM automation (`win32com`) |
| `weasyprint` (html→pdf) | Word COM automation (`SaveAs2`, PDF format) |
| `pdftoppm` (pdf→png) | PyMuPDF `page.get_pixmap()` |
| `imagemagick` (png→pdf) | PyMuPDF, pasting each image onto a new PDF page |
| `pdftotext` (sanity check) | PyMuPDF `get_text()`, summed across pages |

Full reasoning and the two dead ends hit before landing on Word COM (Edge
headless `--print-to-pdf` was flaky under this environment - worked once, then
started exiting instantly with no output on repeat runs; `xhtml2pdf` ran
reliably but silently wrote literal `"I"` characters for every Arabic letter
because reportlab had no Arabic font registered) are documented at the top of
`Ingestion/prepare_formats.py`.

**Consequence for extraction:** `extract_docx()` and `extract_pdf()` in
`ingest.py` are built against *Word's specific* conversion output (its
paragraph style names, its font-size landmarks). They are not generic
DOCX/PDF parsers and would need re-deriving against a different tool's output
structure (see `bidi-check.md`'s scope note).

## 7. DOCX/PDF exports drop all CSS structure

Word's HTML→DOCX/PDF conversion discards the class attributes that
`extract_sections()` relies on for HTML. Word does preserve *some* structural
signal - custom paragraph styles derived from CSS class names in DOCX
(`ultimenu__item`, `menu-item`, etc.), and font-size differences in PDF
(24pt page title, 13.4pt sidebar headings, a `"Footer"`-labelled 18pt block) -
enough to find the article body and drop menu chrome, but not enough to
recover FAQ-level structure the way HTML's CSS classes allowed.

**Handled by:** landmark-based region bounding (Heading-1-equivalent to a
`"Footer"` marker) plus a short-phrase heuristic (`looks_like_nav_link()`) to
bound sidebar/CTA sections that don't have a clean closing marker. Full
reasoning inline in `extract_docx()`/`extract_pdf()` docstrings.

## 8. DOCX/PDF conversion loses the visual distinction between FAQ headings and nav links

Checked directly: FAQ headings phrased as noun phrases rather than literal
questions (e.g. "Customer service", "Golden Numbers") render with **identical
font, size, and weight** to actual navigation link labels (e.g. "Mobile
Lines", "Fiber and ADSL") in both the DOCX and the PDF. On the live site these
are visually distinct (accordion styling vs. plain links); that distinction is
lost entirely in the Word conversion, not just hard to detect. Confirmed by
inspecting span-level font/size/bold attributes directly - there is no signal
left to recover this with.

**Consequence:** `looks_like_nav_link()`'s short-phrase heuristic, needed to
filter real nav links, also drops these non-question-phrased FAQ headings.
Only FAQ items phrased as literal questions (ending in `?`) reliably keep
their heading in the DOCX/PDF extraction. This is a real, structural fidelity
gap between HTML and DOCX/PDF extraction for this corpus - not something a
better heuristic can close, since the information genuinely isn't there
anymore. The underlying answer text is still extracted correctly in both
cases; only the standalone heading paragraph is at risk.

## 9. Known residual leaks, accepted rather than chased with more heuristics

- **DOCX:** one CTA line ("Have a New Question? Post your question HERE and
  we'll answer") leaks through as if it were content - it's long enough to
  dodge the short-phrase filter. A few short real contact-info lines (phone
  numbers) are conversely wrongly excluded as nav-like in the same zone.
- **PDF:** the Arabic exposed FAQ-search-filter dropdown leaks through
  (garbled concatenated option text). The English version is caught by a
  literal `"- Any -"` placeholder-text match; the Arabic placeholder text is
  different and there's no font/size signal to key off instead (checked
  directly - identical font and size to real content).

Each of these affects a handful of lines out of several hundred per document.
Given no reliable structural signal exists to fix them safely without risking
false positives elsewhere, they're documented here rather than patched with
increasingly specific, fragile pattern matches.

## 10. A real Arabic bidi/reordering bug in PDF extraction

Found and fixed - full detail in `bidi-check.md`. Summary: Word's PDF export
of Arabic text swaps ل (lam) and a following hamza-bearing alef whenever the
definite article "ال" precedes a hamza-initial word (e.g. `الإنترنت` extracted
as `اإلنترنت`). Verified against the HTML source of the same page, fixed with
`fix_pdf_arabic_bidi()`, a narrowly-scoped correction confirmed not to affect
unrelated real words containing the same two letters.

## 11. The Arabic corpus content is Levantine dialect, not formal MSA

Noticed while reviewing extracted FAQ answers (e.g. `هلأ صار بإمكانك تفتح
محفظة` - "now you can open a wallet" - uses colloquial Jordanian phrasing).
Orange's own documentation isn't written in formal Arabic. Not an ingestion
problem, but relevant later: it means the corpus itself already contains
dialect, which matters for Task 6 (dialect/Arabizi handling in the `/ask`
endpoint).

## Inputs the pipeline rejects, with a clear error

Three typed exceptions (all subclasses of `IngestionError`), caught per-file
in `main()`, printed as `REJECTED - <reason>`, and skipped rather than
crashing the run or indexing empty/bad content:

| Case | Exception | Real fixture |
|---|---|---|
| 0-byte file | `EmptyFileError` | `corpus/en/empty.html` |
| PDF with no extractable text on any page (scanned/image-only) | `NoTextLayerError` | `corpus/ar/scanned_no_text.pdf` |
| Extraction succeeds structurally but cleaning removes everything | `BoilerplateOnlyError` | `corpus/en/help-center.html` and `corpus/ar/help-center.html` |

Covered by `tests/test_hard_cases.py` (5 tests, including a sanity check that
real content is *not* rejected).

## Windows console encoding

Default Windows console codepage is cp1252, not UTF-8, so `print()`-ing
Arabic text crashes with `UnicodeEncodeError` unless `PYTHONIOENCODING=utf-8`
is set (or output is written to a file, which is what this project's
exploration scripts did throughout to sidestep it). Confirmed Arabic prints
correctly - right-to-left, no mangling - once that's set. Not a pipeline bug;
noted here since it's an easy trap when demoing this project on Windows.

## Idempotency

`main()` rebuilds the full record set from scratch on every run and
overwrites `ingested_records.json` (not append), with each record's `id`
derived from `(language, source file, position within file)` rather than a
counter or timestamp - so re-running produces byte-identical output. Verified
by hashing two consecutive runs (identical) and covered by
`tests/test_idempotency.py`.
