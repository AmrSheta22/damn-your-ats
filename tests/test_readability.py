from furats.ats.readability import check_readability


def test_clean_resume_passes_readability():
    text = """# Omar El-Masry
Senior Backend Engineer | Cairo, Egypt | omar@example.com

## Summary
Backend engineer with 5 years of experience architecting Python APIs and cloud payment platforms on AWS.

## Skills
- **Backend:** Python, FastAPI, RESTful APIs, Microservices, Asyncio
- **Cloud & Data:** AWS, Docker, Kubernetes, PostgreSQL, Redis, Terraform

## Experience
- Architected FastAPI microservices handling 1,500 req/s with 99.95% availability across GCC merchants.
- Optimized PostgreSQL indexing and connection pooling, cutting p95 checkout latency by 44%.
- Instrumented Prometheus metrics and OpenTelemetry distributed tracing to halve incident triage time.

## Projects
- Engineered idempotent settlement pipelines with Kafka dead-letter queues and OAuth2/JWT authorization.
- Automated CI/CD builds with GitHub Actions, Pytest, and Docker multi-stage images reaching 92% coverage.
"""
    rep = check_readability(text, target_keywords=["Python", "FastAPI", "AWS", "PostgreSQL", "Kubernetes"])
    assert rep.invisible_chars_found == 0
    assert rep.human_readable_pass is True
    assert rep.coherence_score_100 >= 85.0


def test_invisible_chars_and_stuffing_fail_readability():
    stuffed = (
        "Python " * 18
        + "Docker " * 14
        + "\u200b\u200c"
        + "FastAPI, " * 30
        + "\n- Built the exact same backend service for testing.\n- Built the exact same backend service for testing.\n"
    )
    rep = check_readability(stuffed, target_keywords=["Python", "Docker", "FastAPI"])
    assert rep.invisible_chars_found >= 2
    assert rep.long_comma_runs >= 1
    assert len(rep.duplicate_sentences) >= 1
    assert rep.human_readable_pass is False
