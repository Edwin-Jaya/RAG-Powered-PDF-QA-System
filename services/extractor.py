import logging
import re

import pdfplumber

# pdfminer logs harmless font warnings (e.g. "Could get FontBBox") for many PDFs
logging.getLogger("pdfminer").setLevel(logging.ERROR)


# Glyphs the font gives no Unicode for come out as "(cid:123)" (e.g. ligatures, decorative headers).
_UNMAPPED_GLYPH = re.compile(r"\(cid:\d+\)")

# pdfplumber merges characters closer than x_tolerance (default 3) into one word. Justified text
# has tight word gaps, so the default glues whole lines together ("thistruthissowell").
X_TOLERANCE = 1.5


class NoTextInPDFError(ValueError):
    """PDF has no extractable text (likely scanned images)."""


def extract_pages(file) -> list[dict]:
    pages = []
    with pdfplumber.open(file) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text(x_tolerance=X_TOLERANCE) or ""
            text = re.sub(r"[ \t]{2,}", " ", _UNMAPPED_GLYPH.sub("", raw)).strip()
            if text:
                pages.append({"page": i, "text": text})
    if not pages:
        raise NoTextInPDFError(
            "No text found in this PDF. It may be a scanned document; "
            "try a PDF with selectable text."
        )
    return pages
