import json
import re
from datetime import date
from pathlib import Path
import pymupdf
import docx
import fitz
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
SAMPLES = ROOT / "extraction-samples"
OUTPUT_PATH = ROOT / "ingested_records.json"

INGESTION_DATE = date.today().isoformat()


class IngestionError(Exception):
    """A document the pipeline refuses to index. Caught and logged per-file
    in main() rather than crashing the run."""


class EmptyFileError(IngestionError):
    """The file has zero bytes - nothing to parse."""


class NoTextLayerError(IngestionError):
    """A PDF with no extractable text on any page, e.g. a scanned image
    with no OCR text layer."""


class BoilerplateOnlyError(IngestionError):
    """Extraction ran without error but the cleaning step removed
    everything - the page had no content beyond nav/menus/footer."""


def check_file_not_empty(path: Path) -> None:
    if path.stat().st_size == 0:
        raise EmptyFileError(f"{path.name} is a 0-byte file")

_ALEF_FORMS = re.compile("[أإآٱ]")  # أ إ آ ٱ
_TATWEEL = re.compile("ـ")
_DIACRITICS = re.compile("[ً-ٰٟ]")
_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_arabic(text: str) -> str:
    """Alef forms -> bare alef, taa marbuta -> haa, tatweel and diacritics
    removed, Arabic-Indic digits -> Western digits. See arabic-normalisation.md
    for the reasoning behind each rule."""
    if not text:
        return text
    text = _TATWEEL.sub("", text)
    text = _DIACRITICS.sub("", text)
    text = _ALEF_FORMS.sub("ا", text)  # -> ا
    text = text.replace("ة", "ه")  # ة -> ه
    text = text.translate(_ARABIC_INDIC_DIGITS)
    return text


_PDF_LAM_HAMZA_ALEF_SWAP = re.compile("ا([أإآ])ل")


def fix_pdf_arabic_bidi(text: str) -> str:
    """Word's PDF export swaps ل (lam) and a following hamza-bearing alef
    whenever the definite article "ال" precedes a hamza-initial word - e.g.
    "الإنترنت" (the internet) comes out of PyMuPDF as "اإلنترنت". Verified
    against the HTML source of the same page; see bidi-check.md. Scoped to
    the exact ا + hamza-alef + ل context (not a blanket أل/إل swap) so it
    doesn't touch legitimate words like سأل ("asked"), which contain the
    same two letters but not preceded by a bare alef."""
    return _PDF_LAM_HAMZA_ALEF_SWAP.sub(lambda m: "ال" + m.group(1), text)


def topic_from_filename(stem: str) -> str:
    if stem == "help-center":
        return "help-center"
    if stem.startswith("help-center_"):
        return stem.removeprefix("help-center_")
    return stem.replace("_", "-")  # e.g. orange_money.docx / mobile_lines.pdf -> orange-money / mobile-lines


def extract_html_raw(path: Path) -> str:
    """Whole-page text, boilerplate included. Used only for the raw extraction samples."""
    with open(path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    return soup.get_text("\n")


INTRO_CLASSES = ("faqs-main-category-description", "short-code-descreption")


def extract_faq_sections(soup: BeautifulSoup) -> list[dict]:
    """FAQ accordion pages: each views-accordion-header is a question, paired
    with its sibling views-field-body answer."""
    sections = []
    for header in soup.find_all(class_="views-accordion-header"):
        question = header.get_text(" ", strip=True)
        answer_el = header.find_next_sibling(class_="views-field-body")
        answer = answer_el.get_text(" ", strip=True) if answer_el else ""
        sections.append({"heading": question, "text": answer})
    return sections


def extract_short_code_sections(soup: BeautifulSoup) -> list[dict]:
    """Short-codes page: a different content type (eck-entity records), each
    short code rendered twice on the page (a compact tab list with just the
    code + title, and a fuller block that also has a body sentence). Dedupe by
    code, keeping the entity with a body field when both exist."""
    entities = soup.find_all(class_="eck-entity")

    def has_body(entity):
        body = entity.find(class_="field--name-field-body")
        return bool(body and body.get_text(strip=True))

    sections = []
    seen_codes = set()
    for entity in sorted(entities, key=lambda e: not has_body(e)):
        code_el = entity.find(class_="field--name-field-label")
        code = code_el.get_text(strip=True) if code_el else None
        if not code or code in seen_codes:
            continue
        seen_codes.add(code)

        title_el = entity.find(class_="field--name-title")
        title = title_el.get_text(strip=True) if title_el else ""
        body_el = entity.find(class_="field--name-field-body")
        body = body_el.get_text(" ", strip=True) if body_el else ""

        text = f"{code}: {title}" + (f". {body}" if body else "")
        sections.append({"heading": title or code, "text": text})

    return sections


def extract_sections(path: Path) -> list[dict]:
    """Structure-aware extraction: the topic intro blurb plus the topic's real
    content, using whichever content-type pattern the page actually uses.

    Everything else on the page (nav, footer, breadcrumb, search box, cross-topic
    link list, feedback/report/contact CTAs) lives outside these elements and is
    dropped by construction rather than stripped by tag name.
    """
    with open(path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    sections = []

    for intro_class in INTRO_CLASSES:
        intro = soup.find(class_=intro_class)
        if intro and intro.get_text(strip=True):
            sections.append({"heading": None, "text": intro.get_text(" ", strip=True)})
            break

    sections.extend(extract_faq_sections(soup))
    sections.extend(extract_short_code_sections(soup))

    return sections


def looks_like_nav_link(text: str) -> bool:
    """Short phrase with no sentence-ending punctuation - the shape of a menu
    label or topic link, not a sentence. This is an imperfect proxy: it also
    catches genuine FAQ headings that are noun phrases rather than literal
    questions (e.g. "Customer service", "Golden Numbers"). See
    ingestion-issues.md for why that can't be fixed for PDF/DOCX - the
    formatting that would tell them apart doesn't survive the export."""
    if not text:
        return True
    if text.endswith(("?", ".", ":")):
        return False
    return len(text.split()) <= 6


DOCX_NOISE_STYLES = {
    "ultimenu__item",
    "menu-item",
    "nav-item",
    "settings-menu-item",
    "breadcrumb-item",
    "thank-you-message",
}


def extract_docx(path: Path) -> str:
    """Word preserves the original page's CSS class names as paragraph
    styles, which is enough to find the article body (between the page's
    Heading 1 title and the Heading 2 'Footer' marker) and drop menu/nav
    paragraphs by style. Sidebar widgets (Heading 3 sections like "Useful
    FAQs") and search-filter forms don't have a clean end marker, so they're
    bounded by the same short-phrase heuristic used for PDF."""
    doc = docx.Document(str(path))
    paragraphs = list(doc.paragraphs)

    start = next((i for i, p in enumerate(paragraphs) if p.style.name == "Heading 1"), None)
    if start is None:
        return ""
    end = next(
        (i for i, p in enumerate(paragraphs) if p.style.name == "Heading 2" and p.text.strip() == "Footer"),
        len(paragraphs),
    )

    kept = []
    exclude_nav_zone = False
    in_form = False
    for p in paragraphs[start + 1 : end]:
        style = p.style.name
        text = p.text.strip()

        if style == "HTML Top of Form":
            in_form = True
            continue
        if style == "HTML Bottom of Form":
            in_form = False
            continue
        if in_form:
            continue

        if style == "Heading 3":
            exclude_nav_zone = True
            continue
        if style in DOCX_NOISE_STYLES:
            continue

        if exclude_nav_zone:
            if looks_like_nav_link(text):
                continue
            exclude_nav_zone = False

        if text:
            kept.append(text)

    return "\n".join(kept)


def _pdf_blocks(path: Path) -> list[tuple]:
    doc = fitz.open(str(path))
    blocks = []
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            spans = [s for line in block["lines"] for s in line["spans"]]
            if not spans:
                continue
            text = "".join(s["text"] for s in spans).strip()
            if not text:
                continue
            size = round(max(s["size"] for s in spans), 1)
            blocks.append((size, text))
    doc.close()
    return blocks


PDF_HEADING1_MIN_SIZE = 20.0
PDF_HEADING3_SIZE = 13.4
PDF_FOOTER_SIZE = 18.0


def extract_pdf(path: Path) -> str:
    """Word's PDF export has no paragraph styles at all, only font size per
    span. Same landmark strategy as DOCX (Heading-1-sized title to a
    Footer-labelled Heading-2-sized block), using font size in place of
    style name. Sidebar headings (Useful FAQs/Useful Links/etc, size 13.4)
    are reliably followed by exactly one content block, so both are dropped
    together; the exposed FAQ search filter is dropped by its distinctive
    "- Any -" placeholder text."""
    blocks = _pdf_blocks(path)

    start = next((i for i, (size, _) in enumerate(blocks) if size >= PDF_HEADING1_MIN_SIZE), None)
    if start is None:
        return ""
    end = next(
        (i for i, (size, text) in enumerate(blocks) if size == PDF_FOOTER_SIZE and text == "Footer"),
        len(blocks),
    )

    kept = []
    skip_next = False
    for size, text in blocks[start + 1 : end]:
        if skip_next:
            skip_next = False
            continue
        if abs(size - PDF_HEADING3_SIZE) < 0.2:
            skip_next = True
            continue
        if text.startswith(("- Any -", "- All -")) or "- Any -" in text[:20]:
            continue
        if looks_like_nav_link(text):
            continue
        kept.append(fix_pdf_arabic_bidi(text))

    return "\n".join(kept)


def extract_docx_raw(path: Path) -> str:
    doc = docx.Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def extract_pdf_raw(path: Path) -> str:
    doc = fitz.open(str(path))
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text


def record_id(lang: str, path: Path, index: int) -> str:
    """Stable per (file, position), not content - re-ingesting an edited page
    reuses the same ids instead of minting new ones, so a JSON dump (or later,
    a vector store) can be overwritten/upserted instead of appended to."""
    return f"{lang}:{path.stem}:{index:03d}"


def build_whole_document_record(lang: str, path: Path, text: str) -> list[dict]:
    if lang == "ar":
        text = normalize_arabic(text)
    return [
        {
            "id": record_id(lang, path, 0),
            "text": text,
            "metadata": {
                "source_file": path.name,
                "language": lang,
                "topic": topic_from_filename(path.stem),
                "section": None,
                "ingestion_date": INGESTION_DATE,
            },
        }
    ]


def build_records(lang: str, path: Path, sections: list[dict]) -> list[dict]:
    topic = topic_from_filename(path.stem)
    records = []
    for i, section in enumerate(sections):
        text = section["text"]
        heading = section["heading"]
        if lang == "ar":
            text = normalize_arabic(text)
            heading = normalize_arabic(heading) if heading else heading
        records.append(
            {
                "id": record_id(lang, path, i),
                "text": text,
                "metadata": {
                    "source_file": path.name,
                    "language": lang,
                    "topic": topic,
                    "section": heading,
                    "ingestion_date": INGESTION_DATE,
                },
            }
        )
    return records


def iter_html_files():
    for lang in ("en", "ar"):
        for path in sorted((CORPUS / lang).glob("*.html")):
            yield lang, path


def iter_docx_files():
    for lang in ("en", "ar"):
        for path in sorted((CORPUS / lang).glob("*.docx")):
            yield lang, path


def iter_pdf_files():
    for lang in ("en", "ar"):
        for path in sorted((CORPUS / lang).glob("*.pdf")):
            yield lang, path


def render_cleaned_text(sections: list[dict]) -> str:
    lines = []
    for section in sections:
        if section["heading"]:
            lines.append(f"## {section['heading']}")
        lines.append(section["text"])
        lines.append("")
    return "\n".join(lines)


def write_samples(lang: str, path: Path, raw_text: str, sections: list[dict], sample_counts: dict) -> None:
    if sample_counts[lang] >= 3:
        return
    (SAMPLES / f"{lang}_{path.stem}.raw.txt").write_text(raw_text, encoding="utf-8")
    (SAMPLES / f"{lang}_{path.stem}.cleaned.txt").write_text(render_cleaned_text(sections), encoding="utf-8")
    sample_counts[lang] += 1


def process_html(lang: str, path: Path) -> tuple[list[dict], str, list[dict]]:
    """Returns (records, raw_text, sections). Raises IngestionError to reject."""
    check_file_not_empty(path)
    sections = extract_sections(path)
    if not sections:
        raise BoilerplateOnlyError(f"{path.name} extracted no FAQ/short-code content - only navigation and boilerplate")
    return build_records(lang, path, sections), extract_html_raw(path), sections


def process_docx(lang: str, path: Path) -> tuple[list[dict], str, str]:
    """Returns (records, raw_text, cleaned_text). Raises IngestionError to reject."""
    check_file_not_empty(path)
    cleaned_text = extract_docx(path)
    if not cleaned_text.strip():
        raise BoilerplateOnlyError(f"{path.name} extracted no content after removing boilerplate")
    return build_whole_document_record(lang, path, cleaned_text), extract_docx_raw(path), cleaned_text


def process_pdf(lang: str, path: Path) -> tuple[list[dict], str, str]:
    """Returns (records, raw_text, cleaned_text). Raises IngestionError to reject."""
    check_file_not_empty(path)
    raw_text = extract_pdf_raw(path)
    if not raw_text.strip():
        raise NoTextLayerError(f"{path.name} has no extractable text on any page - likely a scanned PDF with no text layer")
    cleaned_text = extract_pdf(path)
    if not cleaned_text.strip():
        raise BoilerplateOnlyError(f"{path.name} extracted no content after removing boilerplate")
    return build_whole_document_record(lang, path, cleaned_text), raw_text, cleaned_text


def main() -> list[dict]:
    SAMPLES.mkdir(exist_ok=True)
    sample_counts = {"en": 0, "ar": 0}
    all_records = []

    for lang, path in iter_html_files():
        try:
            records, raw_text, sections = process_html(lang, path)
        except IngestionError as e:
            print(f"{lang}/{path.name}: REJECTED - {e}")
            continue
        all_records.extend(records)
        print(f"{lang}/{path.name}: {len(sections)} sections")
        write_samples(lang, path, raw_text, sections, sample_counts)

    for lang, path in iter_docx_files():
        try:
            records, raw_text, cleaned_text = process_docx(lang, path)
        except IngestionError as e:
            print(f"{lang}/{path.name}: REJECTED - {e}")
            continue
        all_records.extend(records)
        print(f"{lang}/{path.name}: {len(cleaned_text)} chars cleaned (from {len(raw_text)} raw)")
        (SAMPLES / f"{lang}_{path.stem}.raw.txt").write_text(raw_text, encoding="utf-8")
        (SAMPLES / f"{lang}_{path.stem}.cleaned.txt").write_text(cleaned_text, encoding="utf-8")

    for lang, path in iter_pdf_files():
        try:
            records, raw_text, cleaned_text = process_pdf(lang, path)
        except IngestionError as e:
            print(f"{lang}/{path.name}: REJECTED - {e}")
            continue
        all_records.extend(records)
        print(f"{lang}/{path.name}: {len(cleaned_text)} chars cleaned (from {len(raw_text)} raw)")
        (SAMPLES / f"{lang}_{path.stem}.raw.txt").write_text(raw_text, encoding="utf-8")
        (SAMPLES / f"{lang}_{path.stem}.cleaned.txt").write_text(cleaned_text, encoding="utf-8")

    ids = [r["id"] for r in all_records]
    assert len(ids) == len(set(ids)), "duplicate record ids produced within a single run"

    OUTPUT_PATH.write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nTotal records: {len(all_records)}")
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)}")
    return all_records


if __name__ == "__main__":
    main()
