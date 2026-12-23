from unittest.mock import MagicMock, patch

from furats.intelligence.company_search import (
    BaseSearchProvider,
    RawSearchHit,
    TavilySearchProvider,
    analyze_company_employees_and_hidden_jobs,
    extract_canonical_linkedin_slug,
    extract_job_title_from_jd,
)


class _MockSearchProvider(BaseSearchProvider):
    name = "mock_ddg"

    def __init__(self, responses: dict[str, list[RawSearchHit]]):
        self.responses = responses
        self.queries: list[str] = []

    def is_available(self) -> bool:
        return True

    def search(self, query: str, max_results: int = 8) -> list[RawSearchHit]:
        self.queries.append(query)
        for key, hits in self.responses.items():
            if key.lower() in query.lower():
                return hits
        return []


def test_extract_title_and_slug():
    jd = "Senior Backend Engineer — Dubai, UAE\nPython, FastAPI, AWS, Docker, Kubernetes."
    assert "Senior Backend Engineer" in extract_job_title_from_jd(jd)
    assert extract_canonical_linkedin_slug("https://ae.linkedin.com/in/Jane-Doe-123/") == "jane-doe-123"
    assert extract_canonical_linkedin_slug("https://example.com/about") is None


def test_skill_fallback_discovers_hidden_jobs_and_skills():
    jd = """
    Senior Backend Engineer — Tabby (FinTech)
    Requirements: Python, FastAPI, PostgreSQL, Docker, AWS, Microservices.
    """
    resume = "Backend developer with Python, Flask, SQL, and Docker experience."

    # Tier 1 exact title returns 0 results -> forces Tier 2 skill-matching fallback
    mock = _MockSearchProvider(
        {
            '"Senior Backend Engineer"': [],
            "microservices": [
                RawSearchHit(
                    title="Ali Hassan - Site Reliability Engineer at Tabby | LinkedIn",
                    url="https://ae.linkedin.com/in/ali-hassan-sre",
                    snippet="SRE at Tabby building Python, AWS, Docker, Kubernetes, Terraform, and Prometheus platforms.",
                    provider="mock_ddg",
                ),
                RawSearchHit(
                    title="Mona Adel - Platform Engineer at Tabby | LinkedIn",
                    url="https://eg.linkedin.com/in/mona-adel-plat",
                    snippet="Platform Engineer at Tabby scaling microservices with FastAPI, PostgreSQL, Terraform, Kafka, and ArgoCD.",
                    provider="mock_ddg",
                ),
                # Duplicate canonical slug from another country subdomain must be deduped
                RawSearchHit(
                    title="Mona Adel - Platform Engineer at Tabby | LinkedIn",
                    url="https://www.linkedin.com/in/mona-adel-plat/",
                    snippet="Duplicate entry for Mona Adel at Tabby.",
                    provider="mock_ddg",
                ),
                # Unrelated company hit must be filtered out
                RawSearchHit(
                    title="Someone Else - Engineer at OtherCorp | LinkedIn",
                    url="https://www.linkedin.com/in/someone-othercorp",
                    snippet="Python and AWS at OtherCorp.",
                    provider="mock_ddg",
                ),
            ],
        }
    )

    res = analyze_company_employees_and_hidden_jobs(
        company_name="Tabby",
        jd_text=jd,
        resume_text=resume,
        search_providers=[mock],
    )
    assert res.llm_tokens_used == 0
    assert res.skill_fallback_triggered is True
    assert res.search_tier_used == "skill_fallback_only"
    assert res.total_profiles_found == 2
    assert len(mock.queries) >= 2

    hidden_skill_names = {s.skill for s in res.hidden_skills}
    assert "Terraform" in hidden_skill_names
    assert "Kubernetes" in hidden_skill_names or "Kafka" in hidden_skill_names

    hidden_titles = {h.title for h in res.hidden_jobs}
    assert "Site Reliability Engineer" in hidden_titles
    assert "Platform Engineer" in hidden_titles


def test_tavily_provider_searches_linkedin_and_tech_stack():
    prov = TavilySearchProvider(api_key="tvly-test-key")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "answer": "Acme uses Python, FastAPI, Kubernetes, Terraform, and PostgreSQL on AWS.",
        "results": [
            {
                "title": "Acme Engineering Tech Stack",
                "url": "https://engineering.acme.example/stack",
                "content": "We run FastAPI microservices on Kubernetes with Terraform and Prometheus.",
            }
        ],
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value.post.return_value = mock_resp
    with patch("furats.intelligence.company_search.httpx.Client", return_value=mock_client):
        hits, answer = prov.search_with_answer('"Acme" engineering tech stack', max_results=3)

    assert len(hits) == 1
    assert hits[0].provider == "tavily"
    assert "Kubernetes" in answer

    class _MockTavily(BaseSearchProvider):
        name = "tavily"

        def is_available(self) -> bool:
            return True

        def search(self, query: str, max_results: int = 8) -> list[RawSearchHit]:
            if "site:linkedin.com/in/" in query:
                return [
                    RawSearchHit(
                        title="Sara Ali - Backend Engineer at Acme | LinkedIn",
                        url="https://www.linkedin.com/in/sara-ali-acme",
                        snippet="Backend Engineer at Acme using Python and PostgreSQL.",
                        provider="tavily",
                    )
                ]
            return []

        def search_with_answer(self, query: str, max_results: int = 5):
            return (
                [
                    RawSearchHit(
                        title="Acme Tech Stack",
                        url="https://acme.example/tech",
                        snippet="Acme deploys Python services on Kubernetes with Terraform and Prometheus.",
                        provider="tavily",
                    )
                ],
                "Acme runs Python, Kubernetes, Terraform, and Prometheus on AWS.",
            )

    res = analyze_company_employees_and_hidden_jobs(
        company_name="Acme",
        jd_text="Backend Engineer\nPython, PostgreSQL.",
        resume_text="Python developer.",
        search_providers=[_MockTavily()],
        investigate_tech_stack=True,
    )
    assert "tavily" in res.providers_used
    assert "Kubernetes" in res.tech_stack_skills
    assert "Terraform" in res.tech_stack_skills
    assert "Prometheus" in res.tech_stack_skills
    assert "Kubernetes" in {s.skill for s in res.hidden_skills}
    assert "Kubernetes" in res.tech_stack_summary
