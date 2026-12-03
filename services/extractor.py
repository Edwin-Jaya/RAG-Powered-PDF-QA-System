import logging

import pdfplumber

# pdfminer logs harmless font warnings (e.g. "Could get FontBBox") for many PDFs
logging.getLogger("pdfminer").setLevel(logging.ERROR)


class NoTextInPDFError(ValueError):
    """PDF has no extractable text (likely scanned images)."""


def extract_pages(file) -> list[dict]:
    pages = []
    with pdfplumber.open(file) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"page": i, "text": text})
    if not pages:
        raise NoTextInPDFError(
            "No text found in this PDF. It may be a scanned document; "
            "try a PDF with selectable text."
        )
    return pages
