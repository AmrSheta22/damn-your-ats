"""Explicit + hidden (implicit) tech keyword intelligence extraction with canonical deduplication."""

from __future__ import annotations

import re

import yake
from pydantic import BaseModel, Field

from furats.ats.tech_taxonomy import (
    SYNONYM_GROUPS,
    find_catalog_skills,
    get_aliases_for_term,
    infer_implied_skills,
)
from furats.llm.router import LLMRouter
from furats.models import KeywordIntelligence, KeywordItem, ProviderAttempt


class _LLMKeywordOutput(BaseModel):
    role_title: str = "Software Engineer"
    seniority: str = "Mid-Senior"
    domain: str = "Technology"
    explicit_keywords: list[KeywordItem] = Field(default_factory=list)
    hidden_keywords: list[KeywordItem] = Field(default_factory=list)
    acronym_pairs: list[str] = Field(default_factory=list)
    gap_analysis: str = ""


def _yake_keyphrases(text: str, max_terms: int = 20) -> list[str]:
    extractor = yake.KeywordExtractor(lan="en", n=2, dedupLim=0.85, top=max_terms)
    pairs = extractor.extract_keywords(text)
    out: list[str] = []
    for phrase, _score in pairs:
        p = phrase.strip()
        if 2 <= len(p) <= 40 and not p.isdigit():
            out.append(p)
    return out


def _term_variants(term: str) -> set[str]:
    """Expand parenthetical & canonical forms so 'Amazon Web Services (AWS)' matches 'aws'."""
    low = re.sub(r"\s+", " ", (term or "").strip().lower())
    if not low:
        return set()
    variants = {low}
    # Parenthetical extraction: "Amazon Web Services (AWS)" -> "amazon web services", "aws"
    m = re.match(r"^(.+?)\s*\(([^)]+)\)\s*$", low)
    if m:
        outer = m.group(1).strip()
        inner = m.group(2).strip()
        if outer:
            variants.add(outer)
        if inner:
            variants.add(inner)
    # Strip leading "aws " prefix equivalence: "aws ecs" <-> "ecs"
    if low.startswith("aws ") and len(low) > 5:
        variants.add(low[4:].strip())
    return variants


def _canonical_keys(term: str, aliases: list[str] | None = None) -> set[str]:
    """Return all canonical equivalence keys covering term, parenthetical forms, and synonym groups."""
    keys: set[str] = set()
    seed = _term_variants(term)
    for a in aliases or []:
        seed |= _term_variants(a)
    keys |= seed
    for group in SYNONYM_GROUPS:
        gset = set(group)
        if seed & gset:
            keys |= gset
            keys.add(f"__group__:{group[0]}")
    return keys


def _dedupe_items(
    items: list[KeywordItem],
    max_items: int = 24,
    exclude_keys: set[str] | None = None,
) -> list[KeywordItem]:
    seen_keys: set[str] = set(exclude_keys or set())
    out: list[KeywordItem] = []
    for item in items:
        clean_term = item.term.strip()
        if not clean_term:
            continue
        extra_aliases = list(item.aliases or [])
        for v in _term_variants(clean_term):
            if v != clean_term.lower() and v not in {a.lower() for a in extra_aliases}:
                extra_aliases.append(v)
        for a in get_aliases_for_term(clean_term):
            if a.lower() not in {x.lower() for x in extra_aliases}:
                extra_aliases.append(a)
        ckeys = _canonical_keys(clean_term, extra_aliases)
        if ckeys & seen_keys:
            continue
        seen_keys |= ckeys
        item.aliases = sorted(set(extra_aliases))
        out.append(item)
        if len(out) >= max_items:
            break
    return out


def extract_keyword_intelligence(
    resume_text: str,
    jd_text: str,
    router: LLMRouter | None = None,
    market: str = "MENA Tech",
    preferred_provider: str | None = None,
    company_hidden_skills: list[str] | None = None,
    company_headlines: list[str] | None = None,
) -> tuple[KeywordIntelligence, list[ProviderAttempt]]:
    """Extract explicit JD keywords AND hidden/implicit ATS keywords using deterministic + company + LLM analysis."""
    det_explicit_terms = find_catalog_skills(jd_text)
    det_hidden_pairs = infer_implied_skills(jd_text, det_explicit_terms)
    yake_terms = _yake_keyphrases(jd_text, max_terms=15)

    det_explicit_items = [
        KeywordItem(
            term=t,
            category="explicit_must_have",
            aliases=get_aliases_for_term(t),
            rationale="Explicitly found in job description tech lexicon",
            target_section="Skills",
        )
        for t in det_explicit_terms[:22]
    ]
    det_hidden_items = [
        KeywordItem(
            term=term,
            category="hidden_implicit",
            aliases=get_aliases_for_term(term),
            rationale=why,
            target_section="Projects",
        )
        for term, why in det_hidden_pairs[:14]
    ]
    # Include hidden skills actually discovered on matching LinkedIn employee profiles at the target company
    if company_hidden_skills:
        for sk in company_hidden_skills[:10]:
            s = sk.strip()
            if s:
                det_hidden_items.insert(
                    0,
                    KeywordItem(
                        term=s,
                        category="hidden_implicit",
                        aliases=get_aliases_for_term(s),
                        rationale="Observed on matching LinkedIn employee profiles at the target company",
                        target_section="Projects",
                    ),
                )

    trace: list[ProviderAttempt] = []
    if router is None:
        merged_exp = _dedupe_items(det_explicit_items, 22)
        exp_keys: set[str] = set()
        for k in merged_exp:
            exp_keys |= _canonical_keys(k.term, k.aliases)
        merged_hid = _dedupe_items(det_hidden_items, 16, exclude_keys=exp_keys)
        return (
            KeywordIntelligence(
                explicit_keywords=merged_exp,
                hidden_keywords=merged_hid,
                acronym_pairs=[],
                gap_analysis=f"Deterministic extraction found {len(merged_exp)} explicit and {len(merged_hid)} implied tech keywords.",
                provider_used="deterministic",
                model_used="local-taxonomy+yake",
            ),
            trace,
        )

    system_prompt = (
        f"You are a senior technical recruiter and classic (non-agentic) ATS optimization specialist "
        f"for the {market} software engineering job market (Workday, Taleo, Greenhouse, Lever, SmartRecruiters, "
        f"BM25/TF-IDF keyword parsers). Analyze the candidate resume and target job description to uncover:\n"
        f"1. explicit_keywords: exact technical tools, languages, frameworks, cloud services, and role terms present in the JD. "
        f"Avoid duplicate variants (do NOT list both 'AWS' and 'Amazon Web Services (AWS)').\n"
        f"2. hidden_keywords: 10-16 high-value IMPLICIT / UNSTATED tech ATS keywords that recruiters and enterprise ATS "
        f"filters expect for this exact role even though the JD omitted or only implied them.\n"
        f"3. acronym_pairs: pairs like 'Amazon Web Services (AWS)', 'Continuous Integration / Continuous Deployment (CI/CD)'.\n"
        f"4. Assign each keyword a realistic target_section ('Skills', 'Work Experience', or 'Projects') and a target_project name "
        f"matching one of the candidate's EXISTING projects so adaptations remain credible and grounded.\n"
        f"Keep keywords concise (1-4 words each). Do NOT include generic filler like 'team player' or 'hard working'."
    )

    company_ctx = ""
    if company_hidden_skills or company_headlines:
        company_ctx = (
            f"\nCOMPANY EMPLOYEE LINKEDIN SIGNALS (USE THESE FOR REAL HEADLINES & HIDDEN SKILLS):\n"
            f"- Employee headlines: {'; '.join((company_headlines or [])[:6]) or 'None'}\n"
            f"- Skills seen on employees (not in JD): {', '.join((company_hidden_skills or [])[:12]) or 'None'}\n"
        )

    user_prompt = (
        f"TARGET JOB DESCRIPTION:\n{jd_text[:6500]}\n\n"
        f"CANDIDATE RESUME:\n{resume_text[:6500]}\n\n"
        f"DETERMINISTIC SEED EXPLICIT TERMS: {', '.join(det_explicit_terms[:20])}\n"
        f"DETERMINISTIC SEED IMPLIED TERMS: {', '.join(t for t, _ in det_hidden_pairs[:12])}\n"
        f"YAKE KEYPHRASES: {', '.join(yake_terms[:12])}\n"
        f"{company_ctx}"
    )

    try:
        llm_out, used_provider, used_model, stage_trace = router.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=_LLMKeywordOutput,
            stage="keyword_intelligence",
            preferred_provider=preferred_provider,
            max_tokens=2400,
        )
        trace.extend(stage_trace)

        merged_explicit = _dedupe_items(list(llm_out.explicit_keywords) + det_explicit_items, max_items=22)
        exp_keys: set[str] = set()
        for k in merged_explicit:
            exp_keys |= _canonical_keys(k.term, k.aliases)
        merged_hidden = _dedupe_items(list(llm_out.hidden_keywords) + det_hidden_items, max_items=16, exclude_keys=exp_keys)

        return (
            KeywordIntelligence(
                role_title=llm_out.role_title or "Software Engineer",
                seniority=llm_out.seniority or "Mid-Senior",
                domain=llm_out.domain or "Technology",
                explicit_keywords=merged_explicit,
                hidden_keywords=merged_hidden,
                acronym_pairs=list(dict.fromkeys(llm_out.acronym_pairs))[:12],
                gap_analysis=llm_out.gap_analysis,
                provider_used=used_provider,
                model_used=used_model,
            ),
            trace,
        )
    except Exception as exc:
        trace.append(
            ProviderAttempt(
                provider="fallback",
                model="local-taxonomy+yake",
                stage="keyword_intelligence",
                success=True,
                latency_ms=0,
                error=f"LLM unavailable, used deterministic seed: {str(exc)[:140]}",
            )
        )
        merged_exp = _dedupe_items(det_explicit_items, 22)
        exp_keys = set()
        for k in merged_exp:
            exp_keys |= _canonical_keys(k.term, k.aliases)
        merged_hid = _dedupe_items(det_hidden_items, 16, exclude_keys=exp_keys)
        return (
            KeywordIntelligence(
                explicit_keywords=merged_exp,
                hidden_keywords=merged_hid,
                acronym_pairs=[],
                gap_analysis=f"Fallback deterministic extraction ({len(merged_exp)} explicit, {len(merged_hid)} implied).",
                provider_used="deterministic",
                model_used="local-taxonomy+yake",
            ),
            trace,
        )
