"""
Generate the DOCX/PDF/scanned-PDF fixtures the assignment expects.

  pandoc html->docx      ->  Microsoft Word COM automation (win32com)
  weasyprint html->pdf   ->  Microsoft Word COM automation, SaveAs2 as PDF
                              (tried Edge headless --print-to-pdf first; it
                              was flaky under this environment - sometimes
                              exited in <0.2s with no output. Also tried
                              xhtml2pdf, a pure-Python HTML->PDF converter,
                              but reportlab has no Arabic glyphs registered
                              by default and silently emitted literal "I"
                              placeholders for every Arabic character. Word
                              handles Arabic shaping correctly and was
                              already proven reliable for the DOCX step.)
  pdftoppm (pdf->png)    ->  PyMuPDF page.get_pixmap()
  imagemagick (png->pdf) ->  PyMuPDF: paste each page image onto a new PDF page
  pdftotext sanity check ->  PyMuPDF get_text()

Run once to (re)create the fixture files. Safe to re-run; it overwrites.
"""

from pathlib import Path

import fitz  # pymupdf
import win32com.client as win32

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"

WD_FORMAT_DOCX = 12  # wdFormatXMLDocument
WD_FORMAT_PDF = 17  # wdFormatPDF


def html_to_docx(html_path: Path, docx_path: Path, word_app) -> None:
    doc = word_app.Documents.Open(str(html_path.resolve()))
    try:
        doc.SaveAs2(str(docx_path.resolve()), FileFormat=WD_FORMAT_DOCX)
    finally:
        doc.Close(False)
    print(f"  wrote {docx_path.relative_to(ROOT)}")


def html_to_pdf(html_path: Path, pdf_path: Path, word_app) -> None:
    doc = word_app.Documents.Open(str(html_path.resolve()))
    try:
        doc.SaveAs2(str(pdf_path.resolve()), FileFormat=WD_FORMAT_PDF)
    finally:
        doc.Close(False)
    print(f"  wrote {pdf_path.relative_to(ROOT)}")


def make_scanned_pdf(source_pdf: Path, out_pdf: Path, num_pages: int = 3, dpi: int = 150) -> None:
    src = fitz.open(str(source_pdf))
    out = fitz.open()
    n = min(num_pages, len(src))
    for i in range(n):
        pix = src[i].get_pixmap(dpi=dpi)
        page = out.new_page(width=pix.width, height=pix.height)
        page.insert_image(page.rect, pixmap=pix)
    out.save(str(out_pdf), garbage=4, deflate=True, deflate_images=True)
    out.close()
    src.close()
    print(f"  wrote {out_pdf.relative_to(ROOT)} ({n} pages, image only, no text layer)")


def extracted_char_count(pdf_path: Path) -> int:
    doc = fitz.open(str(pdf_path))
    total = sum(len(p.get_text()) for p in doc)
    doc.close()
    return total


def main() -> None:
    word = win32.gencache.EnsureDispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        print("1. HTML -> DOCX (Word COM)")
        html_to_docx(CORPUS / "en" / "help-center_orange-money.html", CORPUS / "en" / "orange_money.docx", word)
        html_to_docx(CORPUS / "ar" / "help-center_orange-money.html", CORPUS / "ar" / "orange_money.docx", word)

        print("2. HTML -> PDF (Word COM)")
        html_to_pdf(CORPUS / "en" / "help-center_mobile-lines.html", CORPUS / "en" / "mobile_lines.pdf", word)
        html_to_pdf(CORPUS / "ar" / "help-center_mobile-lines.html", CORPUS / "ar" / "mobile_lines.pdf", word)
    finally:
        word.Quit()

    print("3. Scanned PDF with no text layer (first 3 pages of ar/mobile_lines.pdf, rasterized)")
    make_scanned_pdf(CORPUS / "ar" / "mobile_lines.pdf", CORPUS / "ar" / "scanned_no_text.pdf")

    print("4. Sanity check: extracted text length from the scanned PDF (expect near 0)")
    n = extracted_char_count(CORPUS / "ar" / "scanned_no_text.pdf")
    print(f"  {n} characters extracted")
    assert n < 20, "scanned_no_text.pdf unexpectedly has a text layer"

    print("Done.")


if __name__ == "__main__":
    main()
