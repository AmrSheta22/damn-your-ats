"""Document parsers for PDF, DOCX, TXT, and Markdown resumes and job descriptions."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pdfplumber
from docx import Document
from pypdf import PdfReader


def normalize_extracted_text(text: str) -> str:
    """Clean extracted text while preserving headings, bullets, and line structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    # Remove trailing spaces on lines and collapse excessive blank lines
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    cleaned: list[str] = []
    blank_count = 0
    for ln in lines:
        if not ln:
            blank_count += 1
            if blank_count <= 1:
                cleaned.append("")
        else:
            blank_count = 0
            cleaned.append(ln)
    return "\n".join(cleaned).strip()


def _extract_pdf_bytes(data: bytes) -> str:
    chunks: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                if page_text.strip():
                    chunks.append(page_text)
    except Exception:
        chunks = []

    if not chunks:
        reader = PdfReader(io.BytesIO(data))
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                chunks.append(page_text)

    return normalize_extracted_text("\n\n".join(chunks))


def _extract_docx_bytes(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    lines: list[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            lines.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    return normalize_extracted_text("\n".join(lines))


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract readable plain text from uploaded resume or JD bytes."""
    ext = Path(filename or "input.txt").suffix.lower()
    if ext == ".pdf":
        return _extract_pdf_bytes(data)
    if ext == ".docx":
        return _extract_docx_bytes(data)
    if ext in {".txt", ".md", ".markdown", ".rst", ""}:
        return normalize_extracted_text(data.decode("utf-8", errors="replace"))
    raise ValueError(f"Unsupported file format '{ext}'. Supported: .pdf, .docx, .txt, .md")


def extract_text_from_file(path: Path | str) -> str:
    """Extract readable plain text from a file on disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return extract_text_from_bytes(p.name, p.read_bytes())
