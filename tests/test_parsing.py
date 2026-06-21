"""Parsing tests: PDF, DOCX, and the scanned/OCR fallback path."""

from __future__ import annotations

import shutil

import pytest

from recruitradar.parsing import parse_document, safe_parse_document

HAS_TESSERACT = shutil.which("tesseract") is not None


def test_pdf_text_extraction(resumes_dir):
    doc = parse_document(resumes_dir / "priya_nair.pdf")
    assert len(doc.text) > 200
    assert "PyTorch" in doc.text
    assert doc.guessed_name == "Priya Nair"
    assert doc.flags == []


def test_docx_extraction(resumes_dir):
    doc = parse_document(resumes_dir / "marcus_bell.docx")
    assert len(doc.text) > 200
    assert "TensorFlow" in doc.text
    assert doc.guessed_name == "Marcus Bell"


@pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract binary not installed")
def test_scanned_pdf_uses_ocr(resumes_dir):
    doc = parse_document(resumes_dir / "tom_becker_scan.pdf")
    assert "scanned-ocr" in doc.flags
    assert len(doc.text) > 100
    # OCR is imperfect; check a couple of distinctive tokens survived.
    assert "Becker" in doc.text
    assert "Python" in doc.text


def test_unsupported_extension_raises(tmp_path):
    bad = tmp_path / "resume.rtf"
    bad.write_text("nope")
    with pytest.raises(ValueError):
        parse_document(bad)


def test_safe_parse_corrupt_pdf_is_flagged_not_fatal(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.4 this is not a real pdf \x00\x01\x02")
    doc = safe_parse_document(bad)  # must not raise
    assert doc.text == ""
    assert doc.source_file == "broken.pdf"
    assert any(f.startswith("unparseable:") for f in doc.flags)


def test_safe_parse_unsupported_is_flagged_not_fatal(tmp_path):
    bad = tmp_path / "resume.rtf"
    bad.write_text("nope")
    doc = safe_parse_document(bad)  # parse_document would raise; safe wrapper flags instead
    assert any(f.startswith("unparseable:") for f in doc.flags)
