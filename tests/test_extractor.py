import pytest

from services.extractor import NoTextInPDFError, extract_pages


def test_pages_are_numbered_and_blank_pages_skipped(make_pdf):
    pages = extract_pages(make_pdf(["First page text.", "", "Third page text."]))

    assert [p["page"] for p in pages] == [1, 3]
    assert pages[0]["text"] == "First page text."
    assert pages[1]["text"] == "Third page text."


def test_pdf_without_text_raises_friendly_error(make_pdf):
    with pytest.raises(NoTextInPDFError, match="scanned"):
        extract_pages(make_pdf(["", ""]))


def test_sample_pdf_is_extractable(sample_pdf):
    pages = extract_pages(sample_pdf)

    assert len(pages) == 5
    assert "42.5 MPa" in pages[0]["text"]


def test_unmapped_glyph_codes_are_removed(make_pdf):
    pages = extract_pages(make_pdf(["Header (cid:350)(cid:341) text (cid:12) here."]))

    assert pages[0]["text"] == "Header text here."
