"""Resume parsing: PDF (text), DOCX, and scanned/image PDFs via OCR.

A PDF with almost no extractable text is treated as scanned: each page is
rasterized with PyMuPDF and run through Tesseract. If Tesseract is missing the
document still parses (whatever text exists) but is flagged, so the pipeline
degrades gracefully instead of crashing.
"""

from __future__ import annotations

import re
from pathlib import Path

import fitz  # PyMuPDF
from pydantic import BaseModel

SCANNED_CHARS_PER_PAGE = 100  # below this avg -> assume the PDF is scanned/image-only
OCR_DPI = 220


class ParsedDocument(BaseModel):
    source_file: str
    text: str
    guessed_name: str
    flags: list[str] = []


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _guess_name(text: str, path: Path) -> str:
    """Best-effort: first plausible line, else the filename stem."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        words = line.split()
        # A name line: a few capitalized words, no digits, no '@'.
        if 1 < len(words) <= 4 and "@" not in line and not any(c.isdigit() for c in line):
            if all(w[:1].isupper() for w in words if w):
                return line
        break
    return path.stem.replace("_", " ").replace("-", " ").title()


def _ocr_pdf(doc: "fitz.Document") -> tuple[str, list[str]]:
    """Rasterize each page and OCR it. Returns (text, flags)."""
    flags = ["scanned-ocr"]
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", ["ocr-unavailable"]

    chunks: list[str] = []
    for page in doc:
        pix = page.get_pixmap(dpi=OCR_DPI)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        try:
            chunks.append(pytesseract.image_to_string(img))
        except pytesseract.TesseractNotFoundError:
            return "", ["ocr-unavailable"]
    return "\n".join(chunks), flags


def parse_pdf(path: Path) -> tuple[str, list[str]]:
    flags: list[str] = []
    with fitz.open(path) as doc:
        pages = [page.get_text() for page in doc]
        text = "\n".join(pages)
        page_count = max(len(doc), 1)
        if len(text.strip()) / page_count < SCANNED_CHARS_PER_PAGE:
            with fitz.open(path) as doc2:  # reopen: iterator was consumed
                ocr_text, ocr_flags = _ocr_pdf(doc2)
            if ocr_text.strip():
                return ocr_text, ocr_flags
            flags = ocr_flags or ["empty-pdf"]
    return text, flags


def parse_docx(path: Path) -> tuple[str, list[str]]:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts), []


def parse_document(path: str | Path) -> ParsedDocument:
    """Parse any supported resume/JD file into normalized text + flags."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        raw, flags = parse_pdf(path)
    elif suffix in {".docx"}:
        raw, flags = parse_docx(path)
    elif suffix in {".txt", ".md"}:
        raw, flags = path.read_text(encoding="utf-8", errors="ignore"), []
    else:
        raise ValueError(f"Unsupported file type: {suffix} ({path.name})")

    text = _normalize(raw)
    if not text:
        flags = list({*flags, "empty-document"})
    return ParsedDocument(
        source_file=path.name,
        text=text,
        guessed_name=_guess_name(text, path),
        flags=flags,
    )


def safe_parse_document(path: str | Path) -> ParsedDocument:
    """Parse a file, never raising: a corrupt/unsupported file becomes a flagged
    empty document so one bad resume can't abort an entire batch.

    `parse_document` stays strict (raises) for callers that want hard failures —
    this wrapper is for batch ingestion (the CLI and Streamlit resume uploads).
    """
    path = Path(path)
    try:
        return parse_document(path)
    except Exception as e:  # noqa: BLE001 — any parse failure degrades to a flag
        return ParsedDocument(
            source_file=path.name,
            text="",
            guessed_name=path.stem.replace("_", " ").replace("-", " ").title(),
            flags=[f"unparseable: {type(e).__name__}"],
        )
