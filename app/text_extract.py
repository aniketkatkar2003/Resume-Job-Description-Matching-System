from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfReader


def _is_pdf(filename: str) -> bool:
    return Path(filename).suffix.lower() == ".pdf"


def extract_text(filename: str, content: bytes) -> str:
    """Extract text from a TXT or PDF upload."""
    if _is_pdf(filename):
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    # Treat everything else as text.
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1", errors="ignore")
