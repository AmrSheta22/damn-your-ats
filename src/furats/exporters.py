"""ATS-safe single-column exporters (Markdown, Plain Text, DOCX, PDF) and round-trip check."""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from furats.models import StructuredResume
from furats.parsers import extract_text_from_file


def _clean_bullet(text: str) -> str:
    return re.sub(r"^\s*[-*•●▪◦]\s*", "", text or "").strip()


def _safe_ascii_punctuation(text: str) -> str:
    """Sanitize Unicode hyphens, narrow spaces, and symbols so Helvetica PDFs never garble text."""
    if not text:
        return ""
    replacements = {
        # All Unicode hyphens/dashes/minus signs -> ASCII hyphen
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": " - ",
        "\u2015": " - ",
        "\u2212": "-",
        "\u00ad": "",
        # Quotes & ellipsis
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2026": "...",
        # Math & arrows
        "\u00d7": "x",
        "\u00f7": "/",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2248": "~",
        "\u2260": "!=",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2022": "-",
        "\u25cf": "-",
        "\u25aa": "-",
        "\u25e6": "-",
        # Spaces & zero-width chars
        "\u00a0": " ",
        "\u2000": " ",
        "\u2001": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u205f": " ",
        "\u3000": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\u200e": "",
        "\u200f": "",
        "\u2060": "",
        "\ufeff": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Strip any remaining character outside WinAnsi/Latin-1 (0x00..0xFF) so Helvetica never emits bogus glyphs
    text = unicodedata.normalize("NFKC", text)
    cleaned_chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if code in (9, 10, 13) or (32 <= code <= 126) or (160 <= code <= 255):
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append(" ")
    return re.sub(r"[ \t]{2,}", " ", "".join(cleaned_chars))


def render_markdown(resume: StructuredResume) -> str:
    """Render clean, single-column ATS-friendly Markdown."""
    parts: list[str] = [f"# {resume.name.strip()}"]
    if resume.headline.strip():
        parts.append(f"**{resume.headline.strip()}**")
    if resume.contact_line.strip():
        parts.append(f"**Contact:** {resume.contact_line.strip()}")

    parts.append("\n## Summary")
    parts.append(resume.summary.strip())

    if resume.skills_groups:
        parts.append("\n## Skills")
        for group, items in resume.skills_groups.items():
            clean_items = [str(i).strip() for i in items if str(i).strip()]
            if clean_items:
                parts.append(f"- **{group.strip()}:** {', '.join(clean_items)}")

    if resume.experience:
        parts.append("\n## Work Experience")
        for exp in resume.experience:
            header = f"### {exp.role.strip()} - {exp.company.strip()}"
            meta_bits = [x.strip() for x in (exp.location, exp.dates) if x.strip()]
            parts.append(header)
            if meta_bits:
                parts.append(f"*{' | '.join(meta_bits)}*")
            for b in exp.bullets:
                cb = _clean_bullet(b)
                if cb:
                    parts.append(f"- {cb}")

    if resume.projects:
        parts.append("\n## Projects")
        for proj in resume.projects:
            stack = ", ".join(s.strip() for s in proj.tech_stack if s.strip())
            title = f"### {proj.name.strip()}"
            if stack:
                title += f" ({stack})"
            parts.append(title)
            meta_bits = [x.strip() for x in (proj.dates, proj.link) if x.strip()]
            if meta_bits:
                parts.append(f"*{' | '.join(meta_bits)}*")
            for b in proj.bullets:
                cb = _clean_bullet(b)
                if cb:
                    parts.append(f"- {cb}")

    if resume.education:
        parts.append("\n## Education")
        for edu in resume.education:
            line = f"- **{edu.degree.strip()}**, {edu.institution.strip()}"
            meta = [x.strip() for x in (edu.location, edu.dates) if x.strip()]
            if meta:
                line += f" ({' | '.join(meta)})"
            parts.append(line)
            if edu.details.strip():
                parts.append(f"  {edu.details.strip()}")

    if resume.certifications:
        parts.append("\n## Certifications")
        for cert in resume.certifications:
            if cert.strip():
                parts.append(f"- {cert.strip()}")

    return "\n\n".join(p for p in parts if p.strip()).replace("\n\n\n", "\n\n").strip() + "\n"


def render_plain_text(resume: StructuredResume) -> str:
    """Render clean plain text ideal for ATS engines and keyword scorers."""
    lines: list[str] = [resume.name.strip()]
    if resume.headline.strip():
        lines.append(resume.headline.strip())
    if resume.contact_line.strip():
        lines.append(f"Contact: {resume.contact_line.strip()}")

    lines.extend(["", "SUMMARY", resume.summary.strip()])

    if resume.skills_groups:
        lines.extend(["", "SKILLS"])
        for group, items in resume.skills_groups.items():
            clean_items = [str(i).strip() for i in items if str(i).strip()]
            if clean_items:
                lines.append(f"{group.strip()}: {', '.join(clean_items)}")

    if resume.experience:
        lines.extend(["", "WORK EXPERIENCE"])
        for exp in resume.experience:
            meta = " | ".join(x.strip() for x in (exp.location, exp.dates) if x.strip())
            lines.append(f"{exp.role.strip()} - {exp.company.strip()}" + (f" | {meta}" if meta else ""))
            for b in exp.bullets:
                cb = _clean_bullet(b)
                if cb:
                    lines.append(f"- {cb}")

    if resume.projects:
        lines.extend(["", "PROJECTS"])
        for proj in resume.projects:
            stack = ", ".join(s.strip() for s in proj.tech_stack if s.strip())
            head = proj.name.strip() + (f" | {stack}" if stack else "")
            if proj.dates.strip():
                head += f" | {proj.dates.strip()}"
            lines.append(head)
            for b in proj.bullets:
                cb = _clean_bullet(b)
                if cb:
                    lines.append(f"- {cb}")

    if resume.education:
        lines.extend(["", "EDUCATION"])
        for edu in resume.education:
            meta = " | ".join(x.strip() for x in (edu.location, edu.dates) if x.strip())
            lines.append(f"{edu.degree.strip()}, {edu.institution.strip()}" + (f" | {meta}" if meta else ""))
            if edu.details.strip():
                lines.append(f"  {edu.details.strip()}")

    if resume.certifications:
        lines.extend(["", "CERTIFICATIONS"])
        for cert in resume.certifications:
            if cert.strip():
                lines.append(f"- {cert.strip()}")

    return "\n".join(lines).strip() + "\n"


def _add_bottom_border(paragraph, color_hex: str = "1F2937") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), color_hex)
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def _add_docx_heading(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(title.upper())
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    _add_bottom_border(p, "334155")


def export_docx(resume: StructuredResume, out_path: Path | str) -> Path:
    """Export a clean, single-column ATS-safe DOCX (no layout tables, no hidden text)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.6)
        section.right_margin = Inches(0.6)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    name_p = doc.add_paragraph()
    name_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    name_p.paragraph_format.space_after = Pt(1)
    nr = name_p.add_run(resume.name.strip())
    nr.bold = True
    nr.font.name = "Calibri"
    nr.font.size = Pt(17)
    nr.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    if resume.headline.strip():
        hp = doc.add_paragraph()
        hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        hp.paragraph_format.space_after = Pt(1)
        hr = hp.add_run(resume.headline.strip())
        hr.bold = True
        hr.font.size = Pt(10.5)
        hr.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)

    if resume.contact_line.strip():
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(6)
        cr = cp.add_run(resume.contact_line.strip())
        cr.font.size = Pt(9.2)
        cr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    _add_docx_heading(doc, "Summary")
    sp = doc.add_paragraph(resume.summary.strip())
    sp.paragraph_format.space_after = Pt(3)

    if resume.skills_groups:
        _add_docx_heading(doc, "Skills")
        for group, items in resume.skills_groups.items():
            clean_items = [str(i).strip() for i in items if str(i).strip()]
            if clean_items:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(2)
                r_lbl = p.add_run(f"{group.strip()}: ")
                r_lbl.bold = True
                r_lbl.font.size = Pt(9.5)
                r_val = p.add_run(", ".join(clean_items))
                r_val.font.size = Pt(9.5)

    if resume.experience:
        _add_docx_heading(doc, "Work Experience")
        for exp in resume.experience:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(1)
            r_title = p.add_run(f"{exp.role.strip()} - {exp.company.strip()}")
            r_title.bold = True
            r_title.font.size = Pt(10)
            meta = " | ".join(x.strip() for x in (exp.location, exp.dates) if x.strip())
            if meta:
                r_meta = p.add_run(f"   ({meta})")
                r_meta.italic = True
                r_meta.font.size = Pt(9.2)
                r_meta.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
            for b in exp.bullets:
                cb = _clean_bullet(b)
                if cb:
                    bp = doc.add_paragraph(style="List Bullet")
                    bp.paragraph_format.space_before = Pt(0)
                    bp.paragraph_format.space_after = Pt(1.5)
                    br = bp.add_run(cb)
                    br.font.size = Pt(9.5)

    if resume.projects:
        _add_docx_heading(doc, "Projects")
        for proj in resume.projects:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(1)
            r_name = p.add_run(proj.name.strip())
            r_name.bold = True
            r_name.font.size = Pt(10)
            stack = ", ".join(s.strip() for s in proj.tech_stack if s.strip())
            extra = [x for x in (stack, proj.dates.strip(), proj.link.strip()) if x]
            if extra:
                r_extra = p.add_run(f"  |  {' | '.join(extra)}")
                r_extra.italic = True
                r_extra.font.size = Pt(9)
                r_extra.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
            for b in proj.bullets:
                cb = _clean_bullet(b)
                if cb:
                    bp = doc.add_paragraph(style="List Bullet")
                    bp.paragraph_format.space_before = Pt(0)
                    bp.paragraph_format.space_after = Pt(1.5)
                    br = bp.add_run(cb)
                    br.font.size = Pt(9.5)

    if resume.education:
        _add_docx_heading(doc, "Education")
        for edu in resume.education:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1.5)
            rd = p.add_run(f"{edu.degree.strip()}, {edu.institution.strip()}")
            rd.bold = True
            rd.font.size = Pt(9.5)
            meta = " | ".join(x.strip() for x in (edu.location, edu.dates) if x.strip())
            if meta:
                rm = p.add_run(f" ({meta})")
                rm.font.size = Pt(9.2)
            if edu.details.strip():
                p2 = doc.add_paragraph(edu.details.strip())
                p2.paragraph_format.space_after = Pt(1.5)

    if resume.certifications:
        _add_docx_heading(doc, "Certifications")
        for cert in resume.certifications:
            if cert.strip():
                bp = doc.add_paragraph(style="List Bullet")
                bp.paragraph_format.space_before = Pt(0)
                bp.paragraph_format.space_after = Pt(1)
                br = bp.add_run(cert.strip())
                br.font.size = Pt(9.5)

    doc.save(str(path))
    return path


def _build_pdf_bytes(resume: StructuredResume, cfg: dict[str, float]) -> bytes:
    """Render resume PDF into memory using a specific spacing/font preset."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=LETTER,
        topMargin=cfg["margin_v"] * inch,
        bottomMargin=cfg["margin_v"] * inch,
        leftMargin=cfg["margin_h"] * inch,
        rightMargin=cfg["margin_h"] * inch,
        title=_safe_ascii_punctuation(f"{resume.name} - Resume"),
    )

    base = getSampleStyleSheet()
    st_name = ParagraphStyle(
        "Name", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=cfg["name_fs"],
        leading=cfg["name_fs"] * 1.18, alignment=1, textColor=HexColor("#111111"), spaceAfter=1.2,
    )
    st_headline = ParagraphStyle(
        "Headline", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=cfg["head_fs"],
        leading=cfg["head_fs"] * 1.24, alignment=1, textColor=HexColor("#333333"), spaceAfter=1.2,
    )
    st_contact = ParagraphStyle(
        "Contact", parent=base["Normal"], fontName="Helvetica", fontSize=cfg["meta_fs"],
        leading=cfg["meta_fs"] * 1.22, alignment=1, textColor=HexColor("#555555"), spaceAfter=cfg["sec_before"] * 0.65,
    )
    st_sec = ParagraphStyle(
        "Section", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=cfg["sec_fs"],
        leading=cfg["sec_fs"] * 1.2, textColor=HexColor("#111111"),
        spaceBefore=cfg["sec_before"], spaceAfter=1.5, keepWithNext=1,
    )
    st_body = ParagraphStyle(
        "Body", parent=base["Normal"], fontName="Helvetica", fontSize=cfg["body_fs"],
        leading=cfg["leading"], textColor=HexColor("#1A1A1A"), spaceAfter=cfg["body_after"],
    )
    st_sub = ParagraphStyle(
        "Subhead", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=cfg["sub_fs"],
        leading=cfg["sub_fs"] * 1.22, textColor=HexColor("#111111"),
        spaceBefore=cfg["sub_before"], spaceAfter=cfg["sub_after"], keepWithNext=1,
    )
    st_bullet = ParagraphStyle(
        "Bullet", parent=base["Normal"], fontName="Helvetica", fontSize=cfg["body_fs"],
        leading=cfg["leading"], textColor=HexColor("#1A1A1A"),
        leftIndent=10, firstLineIndent=-6.5, spaceAfter=cfg["bullet_after"],
    )

    def _p(txt: str) -> str:
        return escape(_safe_ascii_punctuation(txt))

    story: list[Any] = [Paragraph(_p(resume.name.strip()), st_name)]
    if resume.headline.strip():
        story.append(Paragraph(_p(resume.headline.strip()), st_headline))
    if resume.contact_line.strip():
        story.append(Paragraph(_p(resume.contact_line.strip()), st_contact))

    def add_section(label: str) -> None:
        story.append(Paragraph(_p(label.upper()), st_sec))
        story.append(HRFlowable(width="100%", thickness=0.6, color=HexColor("#222222"), spaceAfter=cfg["hr_after"]))

    add_section("Summary")
    story.append(Paragraph(_p(resume.summary.strip()), st_body))

    if resume.skills_groups:
        add_section("Skills")
        for group, items in resume.skills_groups.items():
            clean_items = [str(i).strip() for i in items if str(i).strip()]
            if clean_items:
                html = f"<b>{_p(group.strip())}:</b> {_p(', '.join(clean_items))}"
                story.append(Paragraph(html, st_body))

    if resume.experience:
        add_section("Work Experience")
        for exp in resume.experience:
            meta = " | ".join(x.strip() for x in (exp.location, exp.dates) if x.strip())
            hdr = f"<b>{_p(exp.role.strip())} - {_p(exp.company.strip())}</b>"
            if meta:
                hdr += f"  <font color='#555555' size='{cfg['meta_fs']:.1f}'><i>({_p(meta)})</i></font>"
            story.append(Paragraph(hdr, st_sub))
            for b in exp.bullets:
                cb = _clean_bullet(b)
                if cb:
                    story.append(Paragraph(f"- {_p(cb)}", st_bullet))

    if resume.projects:
        add_section("Projects")
        for proj in resume.projects:
            stack = ", ".join(s.strip() for s in proj.tech_stack if s.strip())
            extra = " | ".join(x for x in (stack, proj.dates.strip(), proj.link.strip()) if x)
            hdr = f"<b>{_p(proj.name.strip())}</b>"
            if extra:
                hdr += f"  <font color='#555555' size='{cfg['meta_fs']:.1f}'><i>| {_p(extra)}</i></font>"
            story.append(Paragraph(hdr, st_sub))
            for b in proj.bullets:
                cb = _clean_bullet(b)
                if cb:
                    story.append(Paragraph(f"- {_p(cb)}", st_bullet))

    if resume.education:
        add_section("Education")
        for edu in resume.education:
            meta = " | ".join(x.strip() for x in (edu.location, edu.dates) if x.strip())
            hdr = f"<b>{_p(edu.degree.strip())}, {_p(edu.institution.strip())}</b>"
            if meta:
                hdr += f" ({_p(meta)})"
            story.append(Paragraph(hdr, st_body))
            if edu.details.strip():
                story.append(Paragraph(_p(edu.details.strip()), st_body))

    if resume.certifications:
        add_section("Certifications")
        for cert in resume.certifications:
            if cert.strip():
                story.append(Paragraph(f"- {_p(cert.strip())}", st_bullet))

    story.append(Spacer(1, 1))
    doc.build(story)
    return buf.getvalue()


# Progressively tighter presets so every generated CV lands cleanly on ONE page
_ONE_PAGE_PRESETS: tuple[dict[str, float], ...] = (
    {"margin_v": 0.42, "margin_h": 0.50, "name_fs": 16.0, "head_fs": 9.5, "meta_fs": 8.2, "sec_fs": 9.6, "sub_fs": 9.0, "body_fs": 8.7, "leading": 11.2, "sec_before": 6.5, "sub_before": 3.5, "sub_after": 1.0, "body_after": 2.0, "bullet_after": 1.4, "hr_after": 2.5},
    {"margin_v": 0.36, "margin_h": 0.45, "name_fs": 15.0, "head_fs": 9.1, "meta_fs": 7.9, "sec_fs": 9.2, "sub_fs": 8.6, "body_fs": 8.3, "leading": 10.4, "sec_before": 5.2, "sub_before": 2.8, "sub_after": 0.8, "body_after": 1.5, "bullet_after": 1.0, "hr_after": 2.0},
    {"margin_v": 0.32, "margin_h": 0.42, "name_fs": 14.2, "head_fs": 8.8, "meta_fs": 7.6, "sec_fs": 8.8, "sub_fs": 8.3, "body_fs": 7.9, "leading": 9.8, "sec_before": 4.4, "sub_before": 2.2, "sub_after": 0.6, "body_after": 1.2, "bullet_after": 0.8, "hr_after": 1.6},
    {"margin_v": 0.28, "margin_h": 0.38, "name_fs": 13.6, "head_fs": 8.4, "meta_fs": 7.3, "sec_fs": 8.4, "sub_fs": 7.9, "body_fs": 7.5, "leading": 9.2, "sec_before": 3.8, "sub_before": 1.8, "sub_after": 0.5, "body_after": 1.0, "bullet_after": 0.6, "hr_after": 1.4},
    {"margin_v": 0.25, "margin_h": 0.35, "name_fs": 13.0, "head_fs": 8.0, "meta_fs": 7.0, "sec_fs": 8.1, "sub_fs": 7.6, "body_fs": 7.1, "leading": 8.7, "sec_before": 3.2, "sub_before": 1.4, "sub_after": 0.4, "body_after": 0.8, "bullet_after": 0.5, "hr_after": 1.2},
    {"margin_v": 0.22, "margin_h": 0.32, "name_fs": 12.4, "head_fs": 7.7, "meta_fs": 6.8, "sec_fs": 7.8, "sub_fs": 7.2, "body_fs": 6.7, "leading": 8.2, "sec_before": 2.6, "sub_before": 1.2, "sub_after": 0.3, "body_after": 0.6, "bullet_after": 0.4, "hr_after": 1.0},
)


def export_pdf(resume: StructuredResume, out_path: Path | str) -> Path:
    """Export a clean, single-column, single-page ATS-parseable PDF using standard Helvetica fonts."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pdf_bytes = b""
    for preset in _ONE_PAGE_PRESETS:
        pdf_bytes = _build_pdf_bytes(resume, preset)
        page_count = len(PdfReader(io.BytesIO(pdf_bytes)).pages)
        if page_count <= 1:
            break

    path.write_bytes(pdf_bytes)
    return path


def _check_extraction_roundtrip(
    file_path: Path | str,
    target_terms: list[str],
    source_text: str | None = None,
) -> dict[str, Any]:
    """Re-parse an exported PDF/DOCX and measure export fidelity vs target term coverage."""
    extracted = extract_text_from_file(file_path)
    hay_compact = re.sub(r"\s+", " ", extracted.lower())
    dehyph = re.sub(r"-\s+", "", hay_compact)

    def _present(term: str, text_compact: str, text_dehyph: str) -> bool:
        low = term.lower()
        return low in text_compact or low in text_dehyph

    unique_terms: list[str] = []
    seen: set[str] = set()
    for t in target_terms:
        norm = t.strip()
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            unique_terms.append(norm)

    src_compact = re.sub(r"\s+", " ", (source_text or "").lower()) if source_text else None
    src_dehyph = re.sub(r"-\s+", "", src_compact) if src_compact is not None else None

    target_preserved: list[str] = []
    target_missing: list[str] = []
    source_present_terms: list[str] = []
    lost_in_export: list[str] = []

    for term in unique_terms:
        in_out = _present(term, hay_compact, dehyph)
        if in_out:
            target_preserved.append(term)
        else:
            target_missing.append(term)
        if src_compact is not None and src_dehyph is not None:
            if _present(term, src_compact, src_dehyph):
                source_present_terms.append(term)
                if not in_out:
                    lost_in_export.append(term)

    target_pct = (len(target_preserved) / len(unique_terms) * 100.0) if unique_terms else 100.0
    if src_compact is not None:
        fidelity_denom = len(source_present_terms)
        fidelity_pct = ((fidelity_denom - len(lost_in_export)) / fidelity_denom * 100.0) if fidelity_denom else 100.0
        ok = len(lost_in_export) == 0 and len(extracted) > 100
        lost_report = lost_in_export
    else:
        fidelity_pct = target_pct
        ok = len(target_missing) == 0 and len(extracted) > 100
        lost_report = target_missing

    return {
        "ok": ok,
        "extracted_chars": len(extracted),
        "expected_count": len(unique_terms),
        "preserved_count": len(target_preserved),
        "preservation_pct": round(fidelity_pct, 2),
        "export_fidelity_pct": round(fidelity_pct, 2),
        "target_terms_in_pdf_pct": round(target_pct, 2),
        "lost_terms": lost_report,
        "missing_from_source": [t for t in target_missing if t not in lost_in_export] if src_compact is not None else [],
    }


def verify_pdf_roundtrip(
    pdf_path: Path | str,
    expected_terms: list[str],
    source_text: str | None = None,
) -> dict[str, Any]:
    """Re-parse generated PDF via pdfplumber and confirm exported text fidelity."""
    return _check_extraction_roundtrip(pdf_path, expected_terms, source_text=source_text)


def verify_docx_roundtrip(
    docx_path: Path | str,
    expected_terms: list[str],
    source_text: str | None = None,
) -> dict[str, Any]:
    """Re-parse generated DOCX via python-docx and confirm exported text fidelity."""
    res = _check_extraction_roundtrip(docx_path, expected_terms, source_text=source_text)
    res["target_terms_in_docx_pct"] = res.pop("target_terms_in_pdf_pct", res["preservation_pct"])
    return res


def create_run_zip(run_dir: Path | str, zip_name: str = "resume_bundle.zip") -> Path:
    """Bundle generated resume exports (.pdf, .docx, .md, .txt, ats_report.json) into a zip archive."""
    d = Path(run_dir)
    zip_path = d / zip_name
    members = (
        "optimized_resume.pdf",
        "optimized_resume.docx",
        "optimized_resume.md",
        "optimized_resume.txt",
        "ats_report.json",
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in members:
            fp = d / fname
            if fp.exists():
                zf.write(fp, arcname=fname)
    return zip_path
