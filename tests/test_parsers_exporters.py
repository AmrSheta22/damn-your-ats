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
from furats.parsers import extract_text_from_file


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
