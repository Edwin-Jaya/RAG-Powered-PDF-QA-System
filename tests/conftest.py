import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import services.llm_client as llm_client

SAMPLE_PDF = Path(__file__).parent.parent / "samples" / "aetheris_spec.pdf"


def _make_pdf(page_texts: list[str]) -> io.BytesIO:
    """Build a tiny text PDF in memory. An empty string makes a blank page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in page_texts:
        lines = [text[i:i + 90] for i in range(0, len(text), 90)]
        body = "BT /F1 10 Tf 40 800 Td 12 TL " + " ".join(f"({line}) Tj T*" for line in lines) + " ET"
        objs.append(f"<< /Length {len(body)} >>\nstream\n{body}\nendstream")
        objs.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>"
        )
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return io.BytesIO(out)


@pytest.fixture(scope="session")
def sample_pdf() -> str:
    return str(SAMPLE_PDF)


@pytest.fixture
def make_pdf():
    return _make_pdf


def _stream(parts):
    return iter(SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))]) for p in parts)


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the Groq client. Set `fake_llm.parts` to choose what it streams."""
    fake = MagicMock()
    fake.parts = ["Guido ", None, "van Rossum ", "(p. 3)"]
    fake.chat.completions.create.side_effect = lambda **kwargs: _stream(fake.parts)
    monkeypatch.setattr(llm_client, "_client", fake)
    return fake
