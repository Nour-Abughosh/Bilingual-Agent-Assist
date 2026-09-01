import pytest

from Ingestion.ingest import (
    CORPUS,
    BoilerplateOnlyError,
    EmptyFileError,
    NoTextLayerError,
    process_html,
    process_pdf,
)


def test_empty_file_is_rejected():
    path = CORPUS / "en" / "empty.html"
    assert path.stat().st_size == 0
    with pytest.raises(EmptyFileError):
        process_html("en", path)


def test_scanned_pdf_with_no_text_layer_is_rejected():
    path = CORPUS / "ar" / "scanned_no_text.pdf"
    with pytest.raises(NoTextLayerError):
        process_pdf("ar", path)


def test_boilerplate_only_page_is_rejected():
    path = CORPUS / "en" / "help-center.html"
    with pytest.raises(BoilerplateOnlyError):
        process_html("en", path)


def test_boilerplate_only_page_is_rejected_in_arabic_too():
    path = CORPUS / "ar" / "help-center.html"
    with pytest.raises(BoilerplateOnlyError):
        process_html("ar", path)


def test_real_content_page_is_not_rejected():
    path = CORPUS / "en" / "help-center_orange-money.html"
    records, raw_text, sections = process_html("en", path)
    assert len(sections) > 0
    assert len(records) == len(sections)
