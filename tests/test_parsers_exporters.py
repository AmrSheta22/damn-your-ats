import zipfile
from pathlib import Path

from furats.exporters import (
    create_run_zip,
    export_docx,
    export_pdf,
    render_markdown,
    render_plain_text,
    verify_docx_roundtrip,
    verify_pdf_roundtrip,
)
from furats.models import EducationEntry, ExperienceEntry, ProjectEntry, StructuredResume
from furats.parsers import extract_contact_details, extract_text_from_file


def _sample_struct() -> StructuredResume:
    return StructuredResume(
        name="Tariq Hassan",
        contact_line="Dubai, UAE | tariq@example.com | +971 50 555 0199 | github.com/tariqhassan",
        headline="Senior Backend Engineer | Python, FastAPI, AWS",
        summary="Backend engineer building high-availability payment APIs and microservices on AWS.",
        skills_groups={
            "Languages & Backend": ["Python", "FastAPI", "SQL", "Asyncio"],
            "Cloud & Data": ["AWS", "Docker", "Kubernetes", "PostgreSQL", "Redis"],
        },
        experience=[
            ExperienceEntry(
                role="Backend Engineer",
                company="GulfPay",
                location="Dubai, UAE",
                dates="2022 - Present",
                bullets=[
                    "Architected FastAPI microservices handling 1,200 req/s with 99.95% uptime.",
                    "Optimized PostgreSQL indexing to reduce settlement query latency by 48%.",
                ],
            )
        ],
        projects=[
            ProjectEntry(
                name="Merchant Payout Engine",
                tech_stack=["FastAPI", "PostgreSQL", "Docker", "Kafka"],
                dates="2024",
                bullets=[
                    "Engineered idempotent payment APIs with webhook signatures and Pytest coverage of 91%.",
                ],
            )
        ],
        education=[
            EducationEntry(
                degree="B.Sc. Computer Science",
                institution="Cairo University",
                dates="2016 - 2020",
            )
        ],
        certifications=["AWS Certified Solutions Architect - Associate"],
    )


def test_docx_pdf_roundtrip_and_zip_bundle(tmp_path: Path):
    sr = _sample_struct()
    md = render_markdown(sr)
    txt = render_plain_text(sr)
    assert "## Summary" in md
    assert "FastAPI" in md

    (tmp_path / "optimized_resume.md").write_text(md, encoding="utf-8")
    (tmp_path / "optimized_resume.txt").write_text(txt, encoding="utf-8")
    docx_path = export_docx(sr, tmp_path / "optimized_resume.docx")
    pdf_path = export_pdf(sr, tmp_path / "optimized_resume.pdf")
    (tmp_path / "ats_report.json").write_text('{"run_id": "t"}', encoding="utf-8")

    docx_txt = extract_text_from_file(docx_path)
    assert "Tariq Hassan" in docx_txt
    assert "Merchant Payout Engine" in docx_txt

    terms = ["Tariq Hassan", "FastAPI", "PostgreSQL", "Kubernetes", "Pytest", "idempotent", "Terraform"]
    pdf_rt = verify_pdf_roundtrip(pdf_path, terms, source_text=txt)
    assert pdf_rt["ok"] is True
    assert pdf_rt["export_fidelity_pct"] == 100.0
    assert "Terraform" in pdf_rt["missing_from_source"]

    docx_rt = verify_docx_roundtrip(docx_path, terms, source_text=txt)
    assert docx_rt["ok"] is True
    assert docx_rt["export_fidelity_pct"] == 100.0

    zp = create_run_zip(tmp_path)
    assert zp.exists()
    with zipfile.ZipFile(zp) as zf:
        assert set(zf.namelist()) >= {
            "optimized_resume.pdf",
            "optimized_resume.docx",
            "optimized_resume.md",
            "optimized_resume.txt",
            "ats_report.json",
        }


def test_long_resume_with_unicode_hyphens_fits_one_page_cleanly(tmp_path: Path):
    from pypdf import PdfReader

    bullets = [
        f"Architected high\u2011availability, role\u2011based microservices #{i} handling 2\u202f500\u00a0req/s with 99.95% uptime and 3\u00d7 throughput scaling."
        for i in range(1, 16)
    ]
    sr = _sample_struct().model_copy(
        update={
            "headline": "Senior Full\u2011Stack Engineer",
            "experience": [
                ExperienceEntry(role="Senior Engineer", company="FinTech Corp", dates="2021 - Present", bullets=bullets[:9]),
                ExperienceEntry(role="Software Engineer", company="Cloud Co", dates="2018 - 2021", bullets=bullets[9:]),
            ],
        }
    )
    pdf_path = export_pdf(sr, tmp_path / "one_page.pdf")
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 1
    extracted = extract_text_from_file(pdf_path)
    assert "Full-Stack" in extracted
    assert "role-based" in extracted
    assert "high-availability" in extracted
    assert "FullnStack" not in extracted
    assert "rolenbased" not in extracted
    assert "3x" in extracted


def test_docx_header_hyperlinks_textbox_and_contact_restoration(tmp_path: Path):
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    from furats.pipeline.optimizer import _restore_missing_contact_details

    doc = Document()
    hdr_p = doc.sections[0].header.paragraphs[0]
    hdr_p.text = "Amr Sheta | +20 155 581 6832 | amr.real@gmail.com"
    p = doc.add_paragraph()

    def _add_hyperlink(paragraph, text: str, url: str) -> None:
        part = paragraph.part
        r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
        hl = OxmlElement("w:hyperlink")
        hl.set(qn("r:id"), r_id)
        r = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.text = text
        r.append(t)
        hl.append(r)
        paragraph._p.append(hl)

    _add_hyperlink(p, "LinkedIn", "https://www.linkedin.com/in/amr-sheta-536709187")
    p.add_run(" | ")
    _add_hyperlink(p, "GitHub", "https://github.com/AmrSheta22")
    doc.add_paragraph("Experience\nEngineer (2022 - 2024)")
    docx_path = tmp_path / "with_header_links.docx"
    doc.save(str(docx_path))

    extracted = extract_text_from_file(docx_path)
    assert "amr.real@gmail.com" in extracted
    assert "+20 155 581 6832" in extracted
    assert "linkedin.com/in/amr-sheta-536709187" in extracted
    assert "github.com/AmrSheta22" in extracted

    contacts = extract_contact_details(extracted)
    assert contacts["emails"] == ["amr.real@gmail.com"]
    assert contacts["linkedin"] == ["linkedin.com/in/amr-sheta-536709187"]
    assert contacts["github"] == ["github.com/AmrSheta22"]
    assert len(contacts["phones"]) == 1  # Must NOT capture LinkedIn numeric ID or 2022-2024

    # Simulate an LLM stripping all contact details / putting placeholders
    stripped = _sample_struct().model_copy(update={"contact_line": "Alexandria, Egypt | [Email] | LinkedIn | GitHub"})
    restored = _restore_missing_contact_details(extracted, stripped)
    assert "amr.real@gmail.com" in restored.contact_line
    assert "+20 155 581 6832" in restored.contact_line
    assert "linkedin.com/in/amr-sheta-536709187" in restored.contact_line
    assert "github.com/AmrSheta22" in restored.contact_line
    assert "[Email]" not in restored.contact_line


def test_pdf_hyperlink_annotations_extract_contact_urls(tmp_path: Path):
    from reportlab.lib.pagesizes import LETTER
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "links.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=LETTER)
    c.drawString(72, 720, "Alex Candidate | +20 100 555 0123")
    c.drawString(72, 700, "Email")
    c.linkURL("mailto:alex.real@gmail.com", (70, 696, 120, 712), relative=0)
    c.drawString(140, 700, "LinkedIn")
    c.linkURL("https://www.linkedin.com/in/alex-candidate-987654321/", (138, 696, 200, 712), relative=0)
    c.drawString(220, 700, "GitHub")
    c.linkURL("https://github.com/alexcandidate", (218, 696, 270, 712), relative=0)
    c.save()

    extracted = extract_text_from_file(pdf_path)
    assert "alex.real@gmail.com" in extracted
    assert "linkedin.com/in/alex-candidate-987654321" in extracted
    assert "github.com/alexcandidate" in extracted
    contacts = extract_contact_details(extracted)
    assert contacts["emails"] == ["alex.real@gmail.com"]
    assert contacts["linkedin"] == ["linkedin.com/in/alex-candidate-987654321"]
    assert contacts["github"] == ["github.com/alexcandidate"]
    assert len(contacts["phones"]) == 1
