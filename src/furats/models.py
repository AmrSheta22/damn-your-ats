"""Pydantic v2 data models for f_ur_ats."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


KeywordCategory = Literal[
    "explicit_must_have",
    "explicit_nice_to_have",
    "hidden_implicit",
    "ats_synonym",
]

ProviderStatus = Literal[
    "healthy",
    "auth_error",
    "quota_limited",
    "balance_error",
    "error",
    "unconfigured",
]


class KeywordItem(BaseModel):
    term: str
    category: KeywordCategory
    aliases: list[str] = Field(default_factory=list)
    rationale: str = ""
    target_section: str = "Skills"
    target_project: str = ""


class KeywordIntelligence(BaseModel):
    role_title: str = "Software Engineer"
    seniority: str = "Mid-Senior"
    domain: str = "Technology"
    explicit_keywords: list[KeywordItem] = Field(default_factory=list)
    hidden_keywords: list[KeywordItem] = Field(default_factory=list)
    acronym_pairs: list[str] = Field(default_factory=list)
    gap_analysis: str = ""
    provider_used: str = "deterministic"
    model_used: str = "local-taxonomy"


class EngineScore(BaseModel):
    engine_id: str
    library: str
    category: str
    raw_score: float
    ats_score_100: float
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    matched_terms: list[str] = Field(default_factory=list)
    missing_terms: list[str] = Field(default_factory=list)


class ReadabilityReport(BaseModel):
    flesch_reading_ease: float
    fk_grade_level: float
    word_count: int
    avg_bullet_words: float
    max_keyword_density_pct: float
    max_term_repeats: int
    max_repeated_term: str = ""
    duplicate_sentences: list[str] = Field(default_factory=list)
    invisible_chars_found: int = 0
    long_comma_runs: int = 0
    coherence_score_100: float
    human_readable_pass: bool
    warnings: list[str] = Field(default_factory=list)


class ATSEvaluationBundle(BaseModel):
    overall_ats_score: float
    explicit_keyword_coverage: float
    hidden_keyword_coverage: float
    engines: list[EngineScore] = Field(default_factory=list)
    structural_rubric: dict[str, Any] = Field(default_factory=dict)
    readability: ReadabilityReport


class ExperienceEntry(BaseModel):
    role: str
    company: str
    location: str = ""
    dates: str = ""
    bullets: list[str] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    name: str
    tech_stack: list[str] = Field(default_factory=list)
    link: str = ""
    dates: str = ""
    bullets: list[str] = Field(default_factory=list)


class EducationEntry(BaseModel):
    degree: str
    institution: str
    location: str = ""
    dates: str = ""
    details: str = ""


class StructuredResume(BaseModel):
    name: str
    contact_line: str
    headline: str
    summary: str
    skills_groups: dict[str, list[str]] = Field(default_factory=dict)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


class ProjectAdaptation(BaseModel):
    project_name: str
    before_bullets: list[str] = Field(default_factory=list)
    after_bullets: list[str] = Field(default_factory=list)
    integrated_keywords: list[str] = Field(default_factory=list)
    rationale: str = ""


class ProviderAttempt(BaseModel):
    provider: str
    model: str
    stage: str
    success: bool
    latency_ms: int
    error: str = ""


class OptimizationResult(BaseModel):
    run_id: str
    before_eval: ATSEvaluationBundle
    after_eval: ATSEvaluationBundle
    keyword_intel: KeywordIntelligence
    structured_resume: StructuredResume
    optimized_markdown: str
    optimized_plain_text: str
    project_adaptations: list[ProjectAdaptation] = Field(default_factory=list)
    rounds_executed: int
    provider_trace: list[ProviderAttempt] = Field(default_factory=list)
    exported_files: dict[str, str] = Field(default_factory=dict)
    pdf_roundtrip_verified: dict[str, Any] = Field(default_factory=dict)


class ProviderHealthEntry(BaseModel):
    provider: str
    configured: bool
    status: ProviderStatus
    catalog_ok: bool = False
    inference_ok: bool | None = None
    active_model: str = ""
    available_models_count: int = 0
    newest_models: list[str] = Field(default_factory=list)
    latency_ms: int = 0
    http_status: int | None = None
    error_message: str = ""
    masked_key: str = ""
    checked_at: str = ""
