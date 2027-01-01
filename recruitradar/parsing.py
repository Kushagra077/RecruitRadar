"""Resume parsing: PDF (text), DOCX, and scanned/image PDFs via OCR.

A PDF with almost no extractable text is treated as scanned: each page is
rasterized with PyMuPDF and run through the OCR engine set in config: Tesseract, or
PP-OCRv6 through RapidOCR. If the engine is missing the document still parses (whatever
text exists) but is flagged, so the pipeline degrades gracefully instead of crashing.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image
from pydantic import BaseModel

from .config import OCR_ENGINE, OCR_SIZE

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
        if (1 < len(words) <= 4 and "@" not in line and not any(c.isdigit() for c in line)
                and all(w[:1].isupper() for w in words if w)):
            return line
        break
    return path.stem.replace("_", " ").replace("-", " ").title()


@lru_cache(maxsize=1)
def _ocr_reader(engine: str, size: str) -> Callable[[Image.Image], str]:
    """A function from page image to text. Raises ImportError if the engine isn't installed."""
    if engine == "tesseract":
        import pytesseract

        return pytesseract.image_to_string

    import importlib

    import numpy as np
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

    importlib.import_module(engine)  # RapidOCR would only notice on the first page
    params = {"Global.use_cls": False, "Global.log_level": "error"}
    for part in ("Det", "Rec"):
        params[f"{part}.engine_type"] = EngineType(engine)
        params[f"{part}.model_type"] = ModelType(size)
        params[f"{part}.ocr_version"] = OCRVersion.PPOCRV6
    ocr = RapidOCR(params=params)

    def read(image: Image.Image) -> str:
        bgr = np.asarray(image)[:, :, ::-1]
        return "\n".join(ocr(bgr).txts or ())

    return read


def _ocr_pdf(doc: fitz.Document) -> tuple[str, list[str]]:
    """Rasterize each page and OCR it. Returns (text, flags)."""
    from pytesseract import TesseractNotFoundError

    chunks: list[str] = []
    try:
        read = _ocr_reader(OCR_ENGINE, OCR_SIZE)
        for page in doc:
            pix = page.get_pixmap(dpi=OCR_DPI)
            chunks.append(read(Image.frombytes("RGB", (pix.width, pix.height), pix.samples)))
    except (ImportError, TesseractNotFoundError):
        return "", ["ocr-unavailable"]
    return "\n".join(chunks), ["scanned-ocr"]


def _hidden_text(page: fitz.Page) -> str:
    """Text in the file that a person looking at the page can't see: tiny, or the same color
    as what is behind it. Compares the rendered pixels, so white text on a dark bar is fine."""
    spans = [
        s for block in page.get_text("dict")["blocks"] for line in block.get("lines", []) for s in line["spans"]
        if len(s["text"].strip()) > 2
    ]
    if not spans:
        return ""
    pix = page.get_pixmap(dpi=100, colorspace=fitz.csGRAY)
    image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    zoom, hidden = 100 / 72, []
    for span in spans:
        # Rotating a page moves the picture but not the text positions.
        x0, y0, x1, y1 = (fitz.Rect(span["bbox"]) * page.rotation_matrix).normalize()
        box = (int(x0 * zoom), int(y0 * zoom), int(x1 * zoom) + 1, int(y1 * zoom) + 1)
        box = (max(0, box[0]), max(0, box[1]), min(pix.width, box[2]), min(pix.height, box[3]))
        if box[0] >= box[2] or box[1] >= box[3]:
            hidden.append(span["text"])  # outside the page
            continue
        darkest, lightest = image.crop(box).getextrema()
        if span["size"] < 3 or lightest - darkest < 12:
            hidden.append(span["text"])
    return " ".join(" ".join(hidden).split())


def parse_pdf(path: Path) -> tuple[str, list[str]]:
    flags: list[str] = []
    with fitz.open(path) as doc:
        pages = [page.get_text() for page in doc]
        hidden = " ".join(filter(None, map(_hidden_text, doc)))
        if len(hidden) >= 15:
            flags.append(f'hidden-text: "{hidden[:90]}"')
        text = "\n".join(pages)
        page_count = max(len(doc), 1)
        if len(text.strip()) / page_count < SCANNED_CHARS_PER_PAGE:
            with fitz.open(path) as doc2:  # reopen: iterator was consumed
                ocr_text, ocr_flags = _ocr_pdf(doc2)
            if ocr_text.strip():
                return ocr_text, [*ocr_flags, *flags]
            flags += ocr_flags or ["empty-pdf"]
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
