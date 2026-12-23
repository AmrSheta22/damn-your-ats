"""Document parsers for PDF, DOCX, TXT, and Markdown resumes and job descriptions."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pdfplumber
from docx import Document
from pypdf import PdfReader


_URL_SCHEME_RE = re.compile(r"https?://(?:www\.)?", re.I)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9._%-]+", re.I)
_GITHUB_PROFILE_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9-]+)(?![/\w-])", re.I)
_PHONE_RE = re.compile(r"(?<![\w/])(?:\+?\d[\d\s().-]{7,20}\d)(?![\w/])")
_YEAR_RANGE_RE = re.compile(r"^\s*(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}\s*$")
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_RELS_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _clean_contact_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip(".,;)|]")
    cleaned = re.sub(r"[?#].*$", "", cleaned)
    cleaned = _URL_SCHEME_RE.sub("", cleaned).rstrip("/")
    return cleaned


def _normalize_phone_digits(phone: str) -> str:
    return re.sub(r"\D+", "", phone or "")


def _is_useful_link_target(target: str) -> bool:
    low = (target or "").strip().lower()
    if low.startswith(("mailto:", "tel:")):
        return True
    if any(dom in low for dom in ("linkedin.com/in/", "github.com/")):
        return True
    return False


def _append_missing_links(text: str, links: list[str]) -> str:
    """Append contact/profile links extracted from hyperlinks when missing from visible text."""
    if not links:
        return text
    hay = text.lower()
    extra: list[str] = []
    seen: set[str] = set()
    for raw in links:
        t = (raw or "").strip()
        if not t:
            continue
        if t.lower().startswith("mailto:"):
            val = t[7:].split("?", 1)[0].strip()
        elif t.lower().startswith("tel:"):
            val = t[4:].strip()
        else:
            val = _clean_contact_url(t)
        if not val:
            continue
        norm = val.lower()
        if norm in seen or norm in hay:
            continue
        if t.lower().startswith("tel:") and _normalize_phone_digits(val) in _normalize_phone_digits(text):
            continue
        seen.add(norm)
        extra.append(val)
    if not extra:
        return text
    prefix = " | ".join(extra)
    return f"{text}\n{prefix}" if text.strip() else prefix


def extract_contact_details(text: str) -> dict[str, list[str]]:
    """Deterministically extract real emails, phones, LinkedIn, and GitHub profile URLs."""
    src = (text or "").replace("\xa0", " ")
    emails: list[str] = []
    seen_emails: set[str] = set()
    for m in _EMAIL_RE.findall(src):
        low = m.lower()
        if low not in seen_emails:
            seen_emails.add(low)
            emails.append(m)

    linkedin: list[str] = []
    seen_li: set[str] = set()
    for m in _LINKEDIN_RE.findall(src):
        val = _clean_contact_url(m)
        low = val.lower()
        if low not in seen_li:
            seen_li.add(low)
            linkedin.append(val)

    github: list[str] = []
    seen_gh: set[str] = set()
    skip_gh = {"features", "topics", "explore", "pricing", "login", "signup", "orgs", "settings", "about"}
    for m in _GITHUB_PROFILE_RE.finditer(src):
        user = m.group(1)
        if user.lower() in skip_gh:
            continue
        val = f"github.com/{user}"
        low = val.lower()
        if low not in seen_gh:
            seen_gh.add(low)
            github.append(val)

    # Strip emails and URLs before phone detection so URL slugs (e.g. LinkedIn numeric IDs) never match as phones
    scrubbed = _EMAIL_RE.sub(" ", src)
    scrubbed = re.sub(r"(?:https?://)?(?:www\.)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s|,;)]*)?", " ", scrubbed, flags=re.I)
    phones: list[str] = []
    seen_phones: set[str] = set()
    for raw in _PHONE_RE.findall(scrubbed):
        cand = raw.strip(" -().")
        if _YEAR_RANGE_RE.match(cand):
            continue
        digits = _normalize_phone_digits(cand)
        if not (9 <= len(digits) <= 15):
            continue
        # Reject plain dotted/dashed dates or versions like 2022-01-2024
        if re.match(r"^(?:19|20)\d{2}[-/.]\d{1,2}[-/.](?:19|20)\d{2}$", cand):
            continue
        if digits not in seen_phones:
            seen_phones.add(digits)
            phones.append(re.sub(r"\s+", " ", cand))

    return {
        "emails": emails,
        "phones": phones,
        "linkedin": linkedin,
        "github": github,
    }


def _extract_docx_header_footer_lines(parts) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for hf in parts:
        if hf is None:
            continue
        try:
            for para in hf.paragraphs:
                txt = para.text.strip()
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    lines.append(txt)
            for table in hf.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    row_txt = " | ".join(dict.fromkeys(cells))
                    if row_txt and row_txt.lower() not in seen:
                        seen.add(row_txt.lower())
                        lines.append(row_txt)
        except Exception:
            continue
    return lines


def _extract_docx_xml_extras(data: bytes) -> tuple[list[str], list[str]]:
    """Extract text boxes (w:txbxContent) and contact hyperlinks from DOCX XML/rels."""
    txbx_lines: list[str] = []
    links: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in zf.namelist():
                low = name.lower()
                if low.startswith("word/_rels/") and low.endswith(".rels"):
                    try:
                        root = ET.fromstring(zf.read(name))
                        for rel in root.iter(f"{_RELS_NS}Relationship"):
                            if rel.attrib.get("TargetMode", "").lower() == "external" or rel.attrib.get("Target", "").lower().startswith(("mailto:", "tel:")):
                                tgt = rel.attrib.get("Target", "").strip()
                                if _is_useful_link_target(tgt):
                                    links.append(tgt)
                    except Exception:
                        continue
                elif low.startswith("word/") and low.endswith(".xml") and (
                    low == "word/document.xml" or "header" in low or "footer" in low
                ):
                    try:
                        root = ET.fromstring(zf.read(name))
                        for box in root.iter(f"{_W_NS}txbxContent"):
                            for para in box.iter(f"{_W_NS}p"):
                                txt = "".join((t.text or "") for t in para.iter(f"{_W_NS}t")).strip()
                                if txt:
                                    txbx_lines.append(txt)
                    except Exception:
                        continue
    except Exception:
        return ([], [])
    return (txbx_lines, links)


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
    links: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                if page_text.strip():
                    chunks.append(page_text)
                for hl in getattr(page, "hyperlinks", None) or []:
                    uri = (hl.get("uri") or "").strip() if isinstance(hl, dict) else ""
                    if _is_useful_link_target(uri):
                        links.append(uri)
    except Exception:
        chunks = []

    if not chunks or not links:
        try:
            reader = PdfReader(io.BytesIO(data))
            for page in reader.pages:
                if not chunks:
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        chunks.append(page_text)
                annots = page.get("/Annots") or []
                for annot_ref in annots:
                    try:
                        annot = annot_ref.get_object()
                        action = annot.get("/A") or {}
                        uri = str(action.get("/URI") or "").strip()
                        if _is_useful_link_target(uri):
                            links.append(uri)
                    except Exception:
                        continue
        except Exception:
            pass

    combined = normalize_extracted_text("\n\n".join(chunks))
    return normalize_extracted_text(_append_missing_links(combined, links))


def _extract_docx_bytes(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    header_parts = []
    footer_parts = []
    for sec in doc.sections:
        header_parts.extend([sec.first_page_header, sec.header, sec.even_page_header])
        footer_parts.extend([sec.first_page_footer, sec.footer, sec.even_page_footer])

    lines: list[str] = []
    lines.extend(_extract_docx_header_footer_lines(header_parts))
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            lines.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(dict.fromkeys(cells)))

    txbx_lines, links = _extract_docx_xml_extras(data)
    existing = "\n".join(lines).lower()
    for tline in txbx_lines:
        if tline.lower() not in existing:
            lines.append(tline)
            existing += "\n" + tline.lower()

    lines.extend(_extract_docx_header_footer_lines(footer_parts))
    combined = normalize_extracted_text("\n".join(lines))
    return normalize_extracted_text(_append_missing_links(combined, links))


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
