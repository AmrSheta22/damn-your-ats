"""Zero-token public LinkedIn employee search, skill matching, and hidden-job discovery.

Search backends:
1. Tavily Search API — primary when TAVILY_API_KEY is configured (LinkedIn profile search + tech-stack investigation).
2. LinkedIn API hook — optional placeholder for approved official/partner LinkedIn API tokens.
3. Google Custom Search JSON API — optional when GOOGLE_CSE_CX + GOOGLE_CSE_API_KEY are configured.
4. DuckDuckGo (ddgs) — zero-cost fallback public web search (no API key required).
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Any

import httpx
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from furats.ats.tech_taxonomy import find_catalog_skills, get_aliases_for_term

# Common tech role title patterns for auto-extraction from JD and profile headlines
_ROLE_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b((?:senior|staff|principal|lead|junior|mid[- ]level|associate|founding)?\s*"
        r"(?:backend|back[- ]end|frontend|front[- ]end|full[- ]?stack|software|cloud|devops|"
        r"site reliability|platform|data|machine learning|ml|applied ai|ai|security|qa|mobile|"
        r"systems|infrastructure|solutions|product)\s*"
        r"(?:engineer|developer|architect|scientist|analyst|specialist|lead|sre)"
        r"(?:\s*(?:i|ii|iii|iv))?)\b",
        re.I,
    ),
    re.compile(r"\b(sre|devops engineer|mlops engineer|ai engineer|data scientist|data engineer)\b", re.I),
)

_GENERIC_TITLE_STOP = frozenset({
    "engineer", "developer", "lead", "senior", "junior", "staff", "principal",
    "linkedin", "profile", "view", "connections", "experience",
})


class RawSearchHit(BaseModel):
    title: str
    url: str
    snippet: str
    provider: str


class LinkedInProfileHit(BaseModel):
    name: str
    headline: str
    url: str
    canonical_slug: str
    snippet: str
    query_tier: str  # "title_match" | "skill_fallback"
    source_provider: str
    title_match: bool
    title_similarity: float
    extracted_skills: list[str] = Field(default_factory=list)
    matched_jd_skills: list[str] = Field(default_factory=list)
    extra_company_skills: list[str] = Field(default_factory=list)
    skill_overlap_pct: float = 0.0
    inferred_role_title: str = ""


class HiddenJobInsight(BaseModel):
    title: str
    evidence_count: int
    avg_skill_overlap_pct: float
    matching_skills: list[str] = Field(default_factory=list)
    additional_skills: list[str] = Field(default_factory=list)
    sample_profiles: list[dict[str, str]] = Field(default_factory=list)
    rationale: str = ""


class HiddenSkillItem(BaseModel):
    skill: str
    frequency: int
    in_resume: bool
    in_jd: bool
    source_titles: list[str] = Field(default_factory=list)


class CompanySearchResult(BaseModel):
    company: str
    target_title: str
    search_tier_used: str  # "title_only" | "title_and_skill_fallback" | "skill_fallback_only" | "no_results"
    providers_used: list[str] = Field(default_factory=list)
    skill_fallback_triggered: bool
    total_profiles_found: int
    title_matches_count: int
    skill_matches_count: int
    jd_skills: list[str] = Field(default_factory=list)
    resume_skills: list[str] = Field(default_factory=list)
    missing_resume_jd_skills: list[str] = Field(default_factory=list)
    profiles: list[LinkedInProfileHit] = Field(default_factory=list)
    hidden_skills: list[HiddenSkillItem] = Field(default_factory=list)
    hidden_jobs: list[HiddenJobInsight] = Field(default_factory=list)
    tech_stack_summary: str = ""
    tech_stack_skills: list[str] = Field(default_factory=list)
    tech_stack_sources: list[dict[str, str]] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    llm_tokens_used: int = 0


# ---------------------------------------------------------------------------
# Search Providers (DuckDuckGo primary, Google CSE optional, LinkedIn API hook)
# ---------------------------------------------------------------------------


class BaseSearchProvider(ABC):
    name: str

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def search(self, query: str, max_results: int = 8) -> list[RawSearchHit]:
        ...


class TavilySearchProvider(BaseSearchProvider):
    """Primary web search & tech-stack research backend via Tavily REST API."""

    name = "tavily"

    def __init__(self, api_key: str = "") -> None:
        self.api_key = (api_key or os.getenv("TAVILY_API_KEY") or "").strip()

    def is_available(self) -> bool:
        return bool(self.api_key)

    def _call_api(self, query: str, max_results: int = 8, include_answer: bool = False) -> tuple[list[RawSearchHit], str]:
        if not self.is_available():
            return ([], "")
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "basic",
            "include_answer": include_answer,
            "max_results": max(1, min(10, int(max_results))),
        }
        with httpx.Client(timeout=12.0) as client:
            r = client.post("https://api.tavily.com/search", json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"Tavily HTTP {r.status_code}: {r.text[:160]}")
        data = r.json()
        hits: list[RawSearchHit] = []
        for item in data.get("results", []):
            url = (item.get("url") or "").strip()
            if url:
                hits.append(
                    RawSearchHit(
                        title=(item.get("title") or "").strip(),
                        url=url,
                        snippet=(item.get("content") or item.get("snippet") or "").strip(),
                        provider=self.name,
                    )
                )
        answer = (data.get("answer") or "").strip() if include_answer else ""
        return (hits, answer)

    def search(self, query: str, max_results: int = 8) -> list[RawSearchHit]:
        hits, _ = self._call_api(query, max_results=max_results, include_answer=False)
        return hits

    def search_with_answer(self, query: str, max_results: int = 5) -> tuple[list[RawSearchHit], str]:
        return self._call_api(query, max_results=max_results, include_answer=True)


class DuckDuckGoSearchProvider(BaseSearchProvider):
    """Primary zero-cost, zero-token public web search via ddgs."""

    name = "duckduckgo"

    def is_available(self) -> bool:
        try:
            import ddgs  # noqa: F401
            return True
        except Exception:
            return False

    def search(self, query: str, max_results: int = 8) -> list[RawSearchHit]:
        from ddgs import DDGS

        hits: list[RawSearchHit] = []
        with DDGS(timeout=8) as client:
            for row in client.text(query, max_results=max_results):
                url = (row.get("href") or row.get("url") or "").strip()
                title = (row.get("title") or "").strip()
                snippet = (row.get("body") or row.get("snippet") or "").strip()
                if url:
                    hits.append(
                        RawSearchHit(
                            title=title,
                            url=url,
                            snippet=snippet,
                            provider=self.name,
                        )
                    )
        return hits


class GoogleCSESearchProvider(BaseSearchProvider):
    """Optional Google Custom Search JSON API backend (uses GOOGLE_CSE_API_KEY + GOOGLE_CSE_CX)."""

    name = "google_cse"

    def __init__(self, api_key: str = "", cx: str = "") -> None:
        self.api_key = (api_key or os.getenv("GOOGLE_CSE_API_KEY") or "").strip()
        self.cx = (cx or os.getenv("GOOGLE_CSE_CX") or "").strip()

    def is_available(self) -> bool:
        return bool(self.api_key and self.cx)

    def search(self, query: str, max_results: int = 8) -> list[RawSearchHit]:
        if not self.is_available():
            return []
        num = max(1, min(10, int(max_results)))
        with httpx.Client(timeout=12.0) as client:
            r = client.get(
                "https://www.googleapis.com/customsearch/v1",
                params={"key": self.api_key, "cx": self.cx, "q": query, "num": num},
            )
        if r.status_code != 200:
            raise RuntimeError(f"Google CSE HTTP {r.status_code}: {r.text[:160]}")
        data = r.json()
        hits: list[RawSearchHit] = []
        for item in data.get("items", []):
            url = (item.get("link") or "").strip()
            if url:
                hits.append(
                    RawSearchHit(
                        title=(item.get("title") or "").strip(),
                        url=url,
                        snippet=(item.get("snippet") or "").strip(),
                        provider=self.name,
                    )
                )
        return hits


class LinkedInAPIProvider(BaseSearchProvider):
    """Hook for an approved official/partner LinkedIn API token (LINKEDIN_ACCESS_TOKEN)."""

    name = "linkedin_api"

    def __init__(self, access_token: str = "", endpoint: str = "") -> None:
        self.access_token = (access_token or os.getenv("LINKEDIN_ACCESS_TOKEN") or "").strip()
        self.endpoint = (endpoint or os.getenv("LINKEDIN_SEARCH_ENDPOINT") or "").strip()

    def is_available(self) -> bool:
        return bool(self.access_token and self.endpoint)

    def search(self, query: str, max_results: int = 8) -> list[RawSearchHit]:
        if not self.is_available():
            return []
        headers = {"Authorization": f"Bearer {self.access_token}"}
        with httpx.Client(timeout=15.0) as client:
            r = client.get(self.endpoint, headers=headers, params={"q": query, "count": max_results})
        if r.status_code != 200:
            raise RuntimeError(f"LinkedIn API HTTP {r.status_code}: {r.text[:160]}")
        payload = r.json()
        items = payload.get("elements") or payload.get("items") or payload.get("profiles") or []
        hits: list[RawSearchHit] = []
        for item in items:
            url = (item.get("url") or item.get("publicProfileUrl") or "").strip()
            name = (item.get("name") or f"{item.get('firstName', '')} {item.get('lastName', '')}").strip()
            headline = (item.get("headline") or item.get("title") or "").strip()
            snippet = (item.get("summary") or item.get("snippet") or headline).strip()
            if url:
                hits.append(
                    RawSearchHit(
                        title=f"{name} - {headline}".strip(" -"),
                        url=url,
                        snippet=snippet,
                        provider=self.name,
                    )
                )
        return hits


# ---------------------------------------------------------------------------
# Parsing, Title Extraction & Skill Matching Helpers
# ---------------------------------------------------------------------------


def extract_canonical_linkedin_slug(url: str) -> str | None:
    """Return canonical lowercase LinkedIn '/in/<slug>' if URL is a public profile."""
    m = re.search(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/([A-Za-z0-9\-_%]+)", url or "", re.I)
    if not m:
        return None
    return m.group(1).strip("/").lower()


def extract_job_title_from_jd(jd_text: str) -> str:
    """Extract the target job title deterministically from the top lines of a JD."""
    lines = [ln.strip() for ln in (jd_text or "").splitlines() if ln.strip()][:8]
    for ln in lines:
        cleaned = re.split(r"\s+[—–|]\s+|\s+at\s+", ln, maxsplit=1)[0].strip()
        cleaned = re.sub(r"^(?:job title|position|role|title)\s*:\s*", "", cleaned, flags=re.I).strip()
        if 3 <= len(cleaned) <= 75:
            # Normalize slashes like "Backend / Cloud Software Engineer" for cleaner matching
            norm_cleaned = re.sub(r"\s*/\s*", " ", cleaned)
            best_match = ""
            for pat in _ROLE_TITLE_PATTERNS:
                m = pat.search(cleaned) or pat.search(norm_cleaned)
                if m:
                    cand = re.sub(r"\s+", " ", m.group(1)).strip()
                    if len(cand) > len(best_match):
                        best_match = cand
            if best_match:
                return best_match
            if len(cleaned.split()) <= 7 and not cleaned.lower().startswith(("about ", "overview", "we are")):
                return cleaned
    for pat in _ROLE_TITLE_PATTERNS:
        m = pat.search(jd_text or "")
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()
    return "Software Engineer"


def _parse_profile_title_and_name(raw_title: str, canonical_slug: str) -> tuple[str, str]:
    """Extract a clean (name, headline) pair from messy search result titles."""
    t = (raw_title or "").strip()
    t = re.sub(r"\s*\|\s*LinkedIn.*$", "", t, flags=re.I).strip()

    # Aggregators occasionally concatenate two titles; keep the first profile segment
    t = re.split(r"\.{3}(?=[A-Z])", t, maxsplit=1)[0].strip()
    t = re.split(r"LinkedIn(?=[A-Z])", t, maxsplit=1)[0].strip()

    # Split "Name - Headline"
    parts = re.split(r"\s+[-–—]\s+", t, maxsplit=1)
    name = parts[0].strip() if parts else ""
    headline = parts[1].strip() if len(parts) > 1 else ""

    # Fallback name from LinkedIn slug
    if not name or len(name) > 55:
        slug_clean = re.sub(r"-[0-9a-f]{5,}$", "", canonical_slug)
        name = " ".join(w.capitalize() for w in re.split(r"[-_]+", slug_clean) if w and not w.isdigit())

    headline = re.sub(r"\s+", " ", headline).strip(" ·|-")
    return (name or "LinkedIn Member", headline)


def _extract_role_from_profile(headline: str, snippet: str) -> str:
    for text in (headline, snippet[:180]):
        for pat in _ROLE_TITLE_PATTERNS:
            m = pat.search(text or "")
            if m:
                role = re.sub(r"\s+", " ", m.group(1)).strip()
                if role.lower() not in _GENERIC_TITLE_STOP:
                    # Preserve standard casing for acronyms like AI, ML, QA, SRE
                    words = []
                    for w in role.split():
                        if w.lower() in {"ai", "ml", "qa", "sre", "i", "ii", "iii", "iv"}:
                            words.append(w.upper())
                        else:
                            words.append(w.capitalize())
                    return " ".join(words)
    return ""


def _compute_title_similarity(target_title: str, profile_headline: str, inferred_role: str) -> tuple[bool, float]:
    t = (target_title or "").lower().strip()
    h = (profile_headline or "").lower().strip()
    ir = (inferred_role or "").lower().strip()
    if not t:
        return (False, 0.0)

    sim_h = fuzz.partial_ratio(t, h) if h else 0.0
    sim_ir = fuzz.token_set_ratio(t, ir) if ir else 0.0
    best = max(sim_h, sim_ir)

    # Check meaningful core role tokens (e.g., "backend" + "engineer")
    t_core = {w for w in re.findall(r"[a-z]+", t) if w not in {"senior", "junior", "mid", "level", "lead", "staff", "principal", "the", "and"}}
    h_tokens = set(re.findall(r"[a-z]+", h + " " + ir))
    core_overlap = (len(t_core & h_tokens) / len(t_core)) if t_core else 0.0

    is_match = best >= 80.0 or core_overlap >= 0.99 or (len(t_core) >= 2 and core_overlap >= 0.65 and "engineer" in h_tokens)
    return (is_match, round(float(best), 1))


def _skill_present_with_aliases(skill: str, hay_low: str) -> bool:
    candidates = [skill, *get_aliases_for_term(skill)]
    for cand in candidates:
        c = cand.strip().lower()
        if not c:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])", hay_low):
            return True
    return False


def _company_mentioned(company: str, title: str, snippet: str) -> bool:
    comp = (company or "").strip().lower()
    if not comp:
        return True
    hay = f"{title} {snippet}".lower()
    if comp in hay:
        return True
    tokens = [w for w in re.findall(r"[a-z0-9]+", comp) if len(w) >= 3]
    if tokens and all(tok in hay for tok in tokens):
        return True
    return fuzz.partial_ratio(comp, hay) >= 85


def _select_providers(
    provider_mode: str = "auto",
    custom_providers: list[BaseSearchProvider] | None = None,
) -> list[BaseSearchProvider]:
    if custom_providers is not None:
        return custom_providers
    all_providers: dict[str, BaseSearchProvider] = {
        "tavily": TavilySearchProvider(),
        "linkedin_api": LinkedInAPIProvider(),
        "google_cse": GoogleCSESearchProvider(),
        "duckduckgo": DuckDuckGoSearchProvider(),
    }
    mode = (provider_mode or "auto").strip().lower()
    if mode in all_providers:
        p = all_providers[mode]
        return [p] if p.is_available() else []
    order = ("tavily", "linkedin_api", "google_cse", "duckduckgo")
    return [all_providers[name] for name in order if all_providers[name].is_available()]


def _run_providers(
    providers: list[BaseSearchProvider],
    query: str,
    max_results: int,
    warnings: list[str],
    timeout_seconds: float = 10.0,
) -> tuple[list[RawSearchHit], list[str]]:
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

    collected: list[RawSearchHit] = []
    used: list[str] = []
    for prov in providers:
        pool = ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(prov.search, query, max_results)
        try:
            hits = fut.result(timeout=timeout_seconds)
            if hits:
                collected.extend(hits)
                used.append(prov.name)
                break  # Stop once a provider returns results to minimize calls
        except FuturesTimeoutError:
            warnings.append(f"Search provider '{prov.name}' timed out after {int(timeout_seconds)}s.")
        except Exception as exc:
            warnings.append(f"Search provider '{prov.name}' failed for query: {str(exc)[:140]}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    return (collected, used)


def _normalize_skill_label(skill: str) -> str:
    special = {
        "aws": "AWS", "gcp": "GCP", "sql": "SQL", "ci/cd": "CI/CD", "api gateway": "API Gateway",
        "rest": "REST", "restful apis": "RESTful APIs", "grpc": "gRPC", "graphql": "GraphQL",
        "sre": "SRE", "iam": "IAM", "vpc": "VPC", "ecs": "ECS", "eks": "EKS", "rds": "RDS",
        "s3": "S3", "jwt": "JWT", "oauth2": "OAuth2", "rbac": "RBAC", "llm": "LLM", "rag": "RAG",
        "mlops": "MLOps", "nlp": "NLP", "onnx": "ONNX", "vllm": "vLLM", "lora": "LoRA",
        "cuda": "CUDA", "fastapi": "FastAPI", "postgresql": "PostgreSQL", "mysql": "MySQL",
        "mongodb": "MongoDB", "redis": "Redis", "kafka": "Kafka", "docker": "Docker",
        "kubernetes": "Kubernetes", "terraform": "Terraform", "argocd": "ArgoCD", "helm": "Helm",
        "prometheus": "Prometheus", "grafana": "Grafana", "opentelemetry": "OpenTelemetry",
        "github actions": "GitHub Actions", "gitlab ci": "GitLab CI", "node.js": "Node.js",
        "next.js": "Next.js", "vue.js": "Vue.js", "typescript": "TypeScript", "javascript": "JavaScript",
        "pytorch": "PyTorch", "tensorflow": "TensorFlow", "pydantic": "Pydantic", "pytest": "Pytest",
        "asyncio": "Asyncio", "openapi": "OpenAPI", "wcag": "WCAG", "ssr": "SSR", "iac": "IaC",
        "k8s": "K8s", "slo": "SLO", "sli": "SLI", "sla": "SLA", "saas": "SaaS", "fintech": "FinTech",
    }
    low = skill.strip().lower()
    return special.get(low, skill.strip().title())


def _investigate_company_tech_stack(
    providers: list[BaseSearchProvider],
    company: str,
    warnings: list[str],
    timeout_seconds: float = 12.0,
) -> tuple[str, list[RawSearchHit], str, list[str]]:
    """Query Tavily (or fallback search provider) to investigate the company's public tech stack."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

    query = f'"{company}" engineering tech stack backend infrastructure architecture'
    used: list[str] = []
    for prov in providers:
        if prov.name == "linkedin_api":
            continue
        pool = ThreadPoolExecutor(max_workers=1)
        if hasattr(prov, "search_with_answer"):
            fut = pool.submit(prov.search_with_answer, query, 5)
        else:
            fut = pool.submit(lambda q=query: (prov.search(q, 5), ""))
        try:
            hits, answer = fut.result(timeout=timeout_seconds)
            if hits or answer:
                used.append(prov.name)
                return (query, hits, answer, used)
        except FuturesTimeoutError:
            warnings.append(f"Tech-stack search via '{prov.name}' timed out after {int(timeout_seconds)}s.")
        except Exception as exc:
            warnings.append(f"Tech-stack search via '{prov.name}' failed: {str(exc)[:140]}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    return (query, [], "", used)


def analyze_company_employees_and_hidden_jobs(
    company_name: str,
    jd_text: str,
    resume_text: str = "",
    job_title_override: str = "",
    max_profiles: int = 10,
    min_title_matches: int = 3,
    always_expand_skills: bool = True,
    provider_mode: str = "auto",
    search_providers: list[BaseSearchProvider] | None = None,
    investigate_tech_stack: bool = True,
) -> CompanySearchResult:
    """Search public LinkedIn profiles for a company, match skills to the JD, and surface hidden jobs."""
    company = (company_name or "").strip()
    if not company:
        raise ValueError("company_name is required.")
    if not (jd_text or "").strip():
        raise ValueError("jd_text is required.")

    target_title = (job_title_override or "").strip() or extract_job_title_from_jd(jd_text)
    jd_skills_raw = find_catalog_skills(jd_text)
    jd_skills = [_normalize_skill_label(s) for s in jd_skills_raw]
    jd_skills_low = {s.lower() for s in jd_skills_raw}

    resume_skills_raw = find_catalog_skills(resume_text) if resume_text else []
    resume_skills = [_normalize_skill_label(s) for s in resume_skills_raw]
    resume_skills_low = {s.lower() for s in resume_skills_raw}
    missing_resume_jd_skills = [
        _normalize_skill_label(s)
        for s in jd_skills_raw
        if s.lower() not in resume_skills_low and not any(a.lower() in resume_skills_low for a in get_aliases_for_term(s))
    ]

    providers = _select_providers(provider_mode=provider_mode, custom_providers=search_providers)
    warnings: list[str] = []
    if not providers:
        warnings.append("No search provider available (install 'ddgs' or configure GOOGLE_CSE_API_KEY/GOOGLE_CSE_CX).")
        return CompanySearchResult(
            company=company,
            target_title=target_title,
            search_tier_used="no_results",
            skill_fallback_triggered=False,
            total_profiles_found=0,
            title_matches_count=0,
            skill_matches_count=0,
            jd_skills=jd_skills,
            resume_skills=resume_skills,
            missing_resume_jd_skills=missing_resume_jd_skills,
            warnings=warnings,
        )

    queries_run: list[str] = []
    providers_used: set[str] = set()
    seen_slugs: set[str] = set()
    profiles: list[LinkedInProfileHit] = []

    def _ingest_hits(raw_hits: list[RawSearchHit], tier: str) -> None:
        for hit in raw_hits:
            slug = extract_canonical_linkedin_slug(hit.url)
            if not slug or slug in seen_slugs:
                continue
            if not _company_mentioned(company, hit.title, hit.snippet):
                continue
            seen_slugs.add(slug)

            name, headline = _parse_profile_title_and_name(hit.title, slug)
            combined_text = f"{headline} {hit.snippet}"
            inferred_role = _extract_role_from_profile(headline, hit.snippet)
            is_title_match, title_sim = _compute_title_similarity(target_title, headline, inferred_role)

            found_skills_raw = find_catalog_skills(combined_text)
            hay_low = combined_text.lower()
            matched_jd_raw = [
                js for js in jd_skills_raw if _skill_present_with_aliases(js, hay_low)
            ]
            overlap_pct = (len(matched_jd_raw) / len(jd_skills_raw) * 100.0) if jd_skills_raw else 0.0
            extra_raw = [
                s for s in found_skills_raw
                if s.lower() not in jd_skills_low and not any(a.lower() in jd_skills_low for a in get_aliases_for_term(s))
            ]

            profiles.append(
                LinkedInProfileHit(
                    name=name,
                    headline=headline or inferred_role or f"Employee at {company}",
                    url=hit.url,
                    canonical_slug=slug,
                    snippet=hit.snippet[:320],
                    query_tier=tier,
                    source_provider=hit.provider,
                    title_match=is_title_match,
                    title_similarity=title_sim,
                    extracted_skills=[_normalize_skill_label(s) for s in found_skills_raw],
                    matched_jd_skills=[_normalize_skill_label(s) for s in matched_jd_raw],
                    extra_company_skills=[_normalize_skill_label(s) for s in extra_raw],
                    skill_overlap_pct=round(overlap_pct, 1),
                    inferred_role_title=inferred_role,
                )
            )

    # --- Tier 1: exact company + job title ---
    q1 = f'site:linkedin.com/in/ "{company}" "{target_title}"'
    queries_run.append(q1)
    hits1, used1 = _run_providers(providers, q1, max_results=max_profiles, warnings=warnings)
    providers_used.update(used1)
    _ingest_hits(hits1, tier="title_match")

    title_matches_count = sum(1 for p in profiles if p.title_match)
    need_fallback = title_matches_count < min_title_matches or (always_expand_skills and len(profiles) < max_profiles)
    skill_fallback_triggered = False

    # --- Tier 2: skill-based fallback / hidden-job discovery ---
    if need_fallback and jd_skills_raw:
        skill_fallback_triggered = True
        # Prefer concise 1-word core technical terms for sharper search recall
        concise_skills = [s for s in jd_skills_raw if " " not in s and len(s) >= 2]
        query_skills = (concise_skills[:4] if len(concise_skills) >= 2 else jd_skills_raw[:4])
        q2 = f'site:linkedin.com/in/ "{company}" ' + " ".join(query_skills)
        queries_run.append(q2)
        hits2, used2 = _run_providers(providers, q2, max_results=max_profiles, warnings=warnings)
        providers_used.update(used2)
        _ingest_hits(hits2, tier="skill_fallback")

        # Secondary narrower skill query if still few results
        if len(profiles) < 4 and len(query_skills) >= 2:
            q3 = f'site:linkedin.com/in/ "{company}" "{query_skills[0]}" "{query_skills[1]}"'
            queries_run.append(q3)
            hits3, used3 = _run_providers(providers, q3, max_results=max_profiles, warnings=warnings)
            providers_used.update(used3)
            _ingest_hits(hits3, tier="skill_fallback")

    # Sort profiles: title matches first, then highest JD skill overlap
    profiles.sort(key=lambda p: (p.title_match, p.skill_overlap_pct, len(p.extracted_skills)), reverse=True)
    profiles = profiles[:max_profiles]

    title_matches_count = sum(1 for p in profiles if p.title_match)
    skill_matches_count = sum(1 for p in profiles if not p.title_match)

    # --- Tier 3: Company tech-stack investigation (Tavily answer + engineering blogs/stack docs) ---
    tech_stack_summary = ""
    tech_stack_sources: list[dict[str, str]] = []
    tech_stack_skills_raw: list[str] = []
    if investigate_tech_stack:
        ts_query, ts_hits, ts_answer, ts_used = _investigate_company_tech_stack(providers, company, warnings)
        queries_run.append(ts_query)
        providers_used.update(ts_used)
        ts_blob_parts = [ts_answer] if ts_answer else []
        for hit in ts_hits[:4]:
            tech_stack_sources.append({
                "title": hit.title[:120],
                "url": hit.url,
                "snippet": hit.snippet[:260],
            })
            ts_blob_parts.append(f"{hit.title} {hit.snippet}")
        tech_stack_summary = ts_answer.strip() or (
            ts_hits[0].snippet[:320].strip() if ts_hits else ""
        )
        if ts_blob_parts:
            tech_stack_skills_raw = find_catalog_skills(" ".join(ts_blob_parts))

    tech_stack_skills = [_normalize_skill_label(s) for s in tech_stack_skills_raw]

    # --- Hidden Company Skills (present on company employees or public tech stack, missing from JD) ---
    hidden_skill_counter: Counter[str] = Counter()
    hidden_skill_titles: dict[str, set[str]] = defaultdict(set)
    for prof in profiles:
        role_lbl = prof.inferred_role_title or prof.headline[:40]
        for sk in prof.extra_company_skills:
            hidden_skill_counter[sk] += 1
            if role_lbl:
                hidden_skill_titles[sk].add(role_lbl)

    for raw_sk in tech_stack_skills_raw:
        if raw_sk.lower() in jd_skills_low or any(a.lower() in jd_skills_low for a in get_aliases_for_term(raw_sk)):
            continue
        sk_lbl = _normalize_skill_label(raw_sk)
        hidden_skill_counter[sk_lbl] += 1
        hidden_skill_titles[sk_lbl].add("Company Tech Stack")

    hidden_skills: list[HiddenSkillItem] = []
    for sk, freq in hidden_skill_counter.most_common(18):
        hidden_skills.append(
            HiddenSkillItem(
                skill=sk,
                frequency=freq,
                in_resume=sk.lower() in resume_skills_low,
                in_jd=False,
                source_titles=sorted(hidden_skill_titles[sk])[:3],
            )
        )

    # --- Hidden Jobs / Adjacent Titles (profiles with different title sharing JD skills) ---
    role_groups: dict[str, list[LinkedInProfileHit]] = defaultdict(list)
    for prof in profiles:
        if prof.title_match:
            continue
        role_key = prof.inferred_role_title.strip()
        if not role_key or role_key.lower() == target_title.lower():
            continue
        if prof.matched_jd_skills or prof.extracted_skills:
            role_groups[role_key].append(prof)

    hidden_jobs: list[HiddenJobInsight] = []
    for role_title, group in role_groups.items():
        avg_ov = sum(p.skill_overlap_pct for p in group) / len(group)
        shared_jd = list(dict.fromkeys(s for p in group for s in p.matched_jd_skills))
        extra_sk = list(dict.fromkeys(s for p in group for s in p.extra_company_skills))
        sample_profs = [{"name": p.name, "url": p.url, "headline": p.headline[:90]} for p in group[:3]]
        hidden_jobs.append(
            HiddenJobInsight(
                title=role_title,
                evidence_count=len(group),
                avg_skill_overlap_pct=round(avg_ov, 1),
                matching_skills=shared_jd[:8],
                additional_skills=extra_sk[:8],
                sample_profiles=sample_profs,
                rationale=(
                    f"{len(group)} employee(s) at {company} hold '{role_title}' with "
                    f"{len(shared_jd)} matching JD skill(s)"
                    + (f" plus {', '.join(extra_sk[:3])}." if extra_sk else ".")
                ),
            )
        )
    hidden_jobs.sort(key=lambda h: (h.evidence_count, h.avg_skill_overlap_pct, len(h.matching_skills)), reverse=True)

    if not profiles:
        tier_used = "no_results"
    elif title_matches_count > 0 and skill_fallback_triggered:
        tier_used = "title_and_skill_fallback"
    elif title_matches_count > 0:
        tier_used = "title_only"
    else:
        tier_used = "skill_fallback_only"

    return CompanySearchResult(
        company=company,
        target_title=target_title,
        search_tier_used=tier_used,
        providers_used=sorted(providers_used),
        skill_fallback_triggered=skill_fallback_triggered,
        total_profiles_found=len(profiles),
        title_matches_count=title_matches_count,
        skill_matches_count=skill_matches_count,
        jd_skills=jd_skills,
        resume_skills=resume_skills,
        missing_resume_jd_skills=missing_resume_jd_skills,
        profiles=profiles,
        hidden_skills=hidden_skills,
        hidden_jobs=hidden_jobs,
        tech_stack_summary=tech_stack_summary,
        tech_stack_skills=tech_stack_skills,
        tech_stack_sources=tech_stack_sources,
        search_queries=queries_run,
        warnings=warnings,
        llm_tokens_used=0,
    )
