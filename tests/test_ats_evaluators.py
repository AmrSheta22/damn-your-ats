from furats.ats.evaluators import evaluate_all
from furats.models import KeywordIntelligence, KeywordItem
from furats.pipeline.keyword_intel import _dedupe_items


def test_canonical_keyword_deduplication():
    items = [
        KeywordItem(term="Amazon Web Services (AWS)", category="explicit_must_have"),
        KeywordItem(term="aws", category="explicit_must_have"),
        KeywordItem(term="amazon web services", category="explicit_must_have"),
        KeywordItem(term="AWS ECS", category="explicit_must_have"),
        KeywordItem(term="ecs", category="explicit_must_have"),
        KeywordItem(term="PostgreSQL", category="explicit_must_have"),
        KeywordItem(term="Postgres", category="explicit_must_have"),
    ]
    deduped = _dedupe_items(items, max_items=10)
    terms = [d.term for d in deduped]
    assert terms == ["Amazon Web Services (AWS)", "AWS ECS", "PostgreSQL"]
    assert "aws" in [a.lower() for a in deduped[0].aliases]


def test_all_six_ats_engines_separate_unrelated_weak_strong():
    jd = """
    Senior Backend Engineer - Dubai FinTech SaaS
    We require Python, FastAPI, PostgreSQL, Docker, AWS, Microservices, RESTful APIs, and High Availability.
    Strong understanding of API Security, Payment APIs, and CI/CD.
    """
    intel = KeywordIntelligence(
        role_title="Senior Backend Engineer",
        explicit_keywords=[
            KeywordItem(term="Python", category="explicit_must_have"),
            KeywordItem(term="FastAPI", category="explicit_must_have"),
            KeywordItem(term="PostgreSQL", category="explicit_must_have"),
            KeywordItem(term="Docker", category="explicit_must_have"),
            KeywordItem(term="AWS", category="explicit_must_have"),
            KeywordItem(term="Microservices", category="explicit_must_have"),
            KeywordItem(term="RESTful APIs", category="explicit_must_have"),
            KeywordItem(term="High Availability", category="explicit_must_have"),
            KeywordItem(term="Payment APIs", category="explicit_must_have"),
            KeywordItem(term="CI/CD", category="explicit_must_have"),
        ],
        hidden_keywords=[
            KeywordItem(term="Kubernetes", category="hidden_implicit"),
            KeywordItem(term="Pytest", category="hidden_implicit"),
            KeywordItem(term="Redis", category="hidden_implicit"),
            KeywordItem(term="Prometheus", category="hidden_implicit"),
            KeywordItem(term="OAuth2", category="hidden_implicit"),
        ],
    )

    unrelated = "Graphic Designer skilled in Photoshop, Illustrator, branding, typography, wedding photography, print layout."
    weak_resume = """# Omar Ali
Contact: Cairo, Egypt | omar@example.com
## Work Experience
- Built simple desktop forms and Excel spreadsheets for office billing.
## Education
- B.Sc. Information Systems
"""
    strong_resume = """# Omar Ali
Senior Backend Engineer | Contact: Dubai, UAE | omar@example.com | +971 50 111 2222 | github.com/omarali

## Summary
Senior Backend Engineer specializing in Python, FastAPI microservices, AWS cloud infrastructure, and high availability payment APIs for FinTech SaaS platforms.

## Skills
- **Backend:** Python, FastAPI, RESTful APIs, Microservices, OAuth2, Pytest
- **Cloud & Data:** AWS, Docker, Kubernetes, PostgreSQL, Redis, CI/CD, Prometheus

## Work Experience
- Architected FastAPI microservices and Payment APIs on AWS ECS/Kubernetes serving 2,000 req/s with 99.98% high availability.
- Optimized PostgreSQL indexing and Redis caching layers, cutting p95 latency by 47%.
- Secured endpoints with OAuth2, API security hardening, and automated CI/CD pipelines with Pytest (92% coverage).

## Projects
- Engineered a multi-tenant FinTech settlement engine in Python, FastAPI, Docker, and PostgreSQL with Prometheus monitoring.

## Education
- B.Sc. Computer Engineering, Cairo University (2016 - 2020)
"""

    unrel_eval = evaluate_all(unrelated, jd, intel)
    weak_eval = evaluate_all(weak_resume, jd, intel)
    strong_eval = evaluate_all(strong_resume, jd, intel)

    assert len(strong_eval.engines) == 6
    assert unrel_eval.overall_ats_score < weak_eval.overall_ats_score < strong_eval.overall_ats_score
    assert strong_eval.overall_ats_score > weak_eval.overall_ats_score + 40
    assert strong_eval.explicit_keyword_coverage == 100.0
    assert strong_eval.hidden_keyword_coverage == 100.0
    assert strong_eval.readability.human_readable_pass is True
