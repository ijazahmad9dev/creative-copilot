from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


class ExtractionError(Exception):
    """User-facing reason a file could not be processed."""


def extract_pdf(path: Path) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ExtractionError("PDF is password-protected.")
        pages = [(i, (p.extract_text() or "")) for i, p in enumerate(reader.pages, start=1)]
    except ExtractionError:
        raise
    except Exception as e:  # pypdf raises many different types for corrupt files
        raise ExtractionError(f"Could not read PDF: {e}") from e
    if sum(len(t.strip()) for _, t in pages) < 20:
        raise ExtractionError("PDF has no extractable text (scanned image?). OCR is not supported yet.")
    return pages


def extract_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    else:  # pragma: no cover - latin-1 never fails
        raise ExtractionError("Unsupported text encoding.")
    if not text.strip():
        raise ExtractionError("File is empty.")
    return text
