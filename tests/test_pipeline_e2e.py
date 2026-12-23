from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from furats.api import app as app_module
from furats.models import (
    EducationEntry,
    ExperienceEntry,
    KeywordIntelligence,
    KeywordItem,
    ProjectAdaptation,
    ProjectEntry,
    StructuredResume,
)
from furats.pipeline.optimizer import _LLMOptimizationOutput


def test_api_endpoints_and_mocked_optimize(tmp_path: Path):
    client = TestClient(app_module.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Optimize Resume" in r_home.text
    assert "Job URL (LinkedIn, Indeed, Wuzzuf)" in r_home.text

    from furats.intelligence.company_search import CompanySearchResult
    fake_cs = CompanySearchResult(
        company="Careem",
        target_title="Senior Backend Engineer",
        search_tier_used="title_and_skill_fallback",
        providers_used=["mock"],
        skill_fallback_triggered=True,
        total_profiles_found=1,
        title_matches_count=1,
        skill_matches_count=0,
        llm_tokens_used=0,
    )
    with patch("furats.api.app.analyze_company_employees_and_hidden_jobs", return_value=fake_cs):
        r_cs = client.post(
            "/api/company-search",
            data={"company_name": "Careem", "jd_text": "Senior Backend Engineer Python AWS"},
        )
    assert r_cs.status_code == 200
    assert r_cs.json()["llm_tokens_used"] == 0

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples = r_samples.json()["samples"]
    assert len(samples) == 4

    r_s1 = client.get("/api/samples/02_fullstack_saas")
    assert r_s1.status_code == 200
    assert "Sara Al-Mansoori" in r_s1.json()["resume_text"]

    r_demo = client.get("/api/demo-sample")
    assert r_demo.status_code == 200
    demo_data = r_demo.json()
    assert len(demo_data["resume_text"]) > 100

    r_eval = client.post(
        "/api/evaluate",
        data={"resume_text": demo_data["resume_text"], "jd_text": demo_data["jd_text"]},
    )
    assert r_eval.status_code == 200
    assert len(r_eval.json()["evaluation"]["engines"]) == 6

    r_hp = client.get("/api/health/providers")
    assert r_hp.status_code == 200
    assert "schedule" in r_hp.json()

    r_sch = client.post("/api/health/schedule", json={"interval_minutes": 45})
    assert r_sch.status_code == 200
    assert r_sch.json()["schedule"]["interval_minutes"] == 45

    fake_kw = KeywordIntelligence(
        role_title="Senior Backend Engineer",
        explicit_keywords=[
            KeywordItem(term="Python", category="explicit_must_have"),
            KeywordItem(term="FastAPI", category="explicit_must_have"),
            KeywordItem(term="PostgreSQL", category="explicit_must_have"),
            KeywordItem(term="AWS", category="explicit_must_have"),
            KeywordItem(term="Docker", category="explicit_must_have"),
        ],
        hidden_keywords=[
            KeywordItem(term="Pytest", category="hidden_implicit"),
            KeywordItem(term="Redis", category="hidden_implicit"),
            KeywordItem(term="CI/CD", category="hidden_implicit"),
        ],
        provider_used="mock",
        model_used="mock-1",
    )
    fake_opt = _LLMOptimizationOutput(
        structured_resume=StructuredResume(
            name="Omar El-Masry",
            contact_line="Cairo, Egypt | omar@example.com | +20 100 555 0142 | github.com/omar",
            headline="Senior Backend Engineer | Python, FastAPI, AWS",
            summary="Senior Backend Engineer building FinTech microservices with Python, FastAPI, PostgreSQL, Docker, and AWS.",
            skills_groups={
                "Backend": ["Python", "FastAPI", "RESTful APIs", "Pytest"],
                "Cloud & Data": ["AWS", "Docker", "PostgreSQL", "Redis", "CI/CD"],
            },
            experience=[
                ExperienceEntry(
                    role="Backend Developer",
                    company="NilePay Solutions",
                    dates="2022 - Present",
                    bullets=[
                        "Architected Python FastAPI microservices on AWS Docker ECS handling 900 req/s with 99.95% uptime.",
                        "Optimized PostgreSQL queries and Redis caching to cut latency by 46%.",
                    ],
                )
            ],
            projects=[
                ProjectEntry(
                    name="Merchant Settlement API",
                    tech_stack=["FastAPI", "PostgreSQL", "Docker", "Pytest"],
                    bullets=[
                        "Automated CI/CD testing with Pytest achieving 90% coverage across payment endpoints.",
                    ],
                )
            ],
            education=[EducationEntry(degree="B.Sc. Computer Engineering", institution="Cairo University", dates="2016 - 2020")],
        ),
        project_adaptations=[
            ProjectAdaptation(
                project_name="Merchant Settlement API",
                before_bullets=["Used Postman manually."],
                after_bullets=["Automated CI/CD testing with Pytest achieving 90% coverage across payment endpoints."],
                integrated_keywords=["CI/CD", "Pytest"],
                rationale="Reflects automated testing implied by production FinTech backend roles.",
            )
        ],
    )

    with (
        patch("furats.pipeline.optimizer.OUTPUTS_DIR", tmp_path),
        patch.object(app_module, "OUTPUTS_DIR", tmp_path),
        patch("furats.pipeline.optimizer.extract_keyword_intelligence", return_value=(fake_kw, [])),
        patch.object(app_module.router, "generate_json", return_value=(fake_opt, "mock", "mock-1", [])),
    ):
        r_opt = client.post(
            "/api/optimize",
            data={
                "resume_text": demo_data["resume_text"],
                "jd_text": demo_data["jd_text"],
                "max_rounds": "1",
            },
        )
        assert r_opt.status_code == 200
        payload = r_opt.json()
        assert payload["after_eval"]["overall_ats_score"] > payload["before_eval"]["overall_ats_score"]
        assert payload["pdf_roundtrip_verified"]["ok"] is True
        assert payload["pdf_roundtrip_verified"]["docx_roundtrip"]["ok"] is True
        assert set(payload["embedded_downloads"].keys()) >= {"pdf", "docx", "md", "txt", "zip"}
        import base64
        pdf_bytes = base64.b64decode(payload["embedded_downloads"]["pdf"]["b64"])
        assert pdf_bytes.startswith(b"%PDF")
        docx_bytes = base64.b64decode(payload["embedded_downloads"]["docx"]["b64"])
        assert docx_bytes.startswith(b"PK")

        r_runs = client.get("/api/runs")
        assert r_runs.status_code == 200
        assert any(r["run_id"] == payload["run_id"] for r in r_runs.json()["runs"])

        for fmt in ("pdf", "docx", "md", "txt", "json", "zip"):
            dl = client.get(payload["download_urls"][fmt])
            assert dl.status_code == 200
            assert len(dl.content) > 50

        # Streaming progress endpoint emits real NDJSON events ending in result (100%)
        import json
        r_stream = client.post(
            "/api/optimize-stream",
            data={
                "resume_text": demo_data["resume_text"],
                "jd_text": demo_data["jd_text"],
                "max_rounds": "1",
            },
        )
        assert r_stream.status_code == 200
        assert "application/x-ndjson" in r_stream.headers.get("content-type", "")
        events = [json.loads(ln) for ln in r_stream.text.splitlines() if ln.strip()]
        prog = [e for e in events if e.get("type") == "progress"]
        assert len(prog) >= 5
        percents = [e["percent"] for e in prog]
        assert percents == sorted(percents)
        res_events = [e for e in events if e.get("type") == "result"]
        assert len(res_events) == 1
        assert res_events[0]["percent"] == 100
        assert "pdf" in res_events[0]["data"]["embedded_downloads"]
