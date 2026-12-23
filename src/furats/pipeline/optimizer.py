"""End-to-end coherent resume transformation and multi-round ATS gap closure."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from furats.ats.evaluators import evaluate_all
from furats.ats.tech_taxonomy import detect_sections
from furats.config import OUTPUTS_DIR
from furats.exporters import (
    create_run_zip,
    export_docx,
    export_pdf,
    render_markdown,
    render_plain_text,
    verify_docx_roundtrip,
    verify_pdf_roundtrip,
)
from furats.llm.router import LLMRouter
from furats.models import (
    OptimizationResult,
    ProjectAdaptation,
    ProviderAttempt,
    StructuredResume,
)
from furats.parsers import extract_contact_details
from furats.pipeline.keyword_intel import extract_keyword_intelligence


class _LLMOptimizationOutput(BaseModel):
    structured_resume: StructuredResume
    project_adaptations: list[ProjectAdaptation] = Field(default_factory=list)


def _estimate_section_entries(resume_text: str) -> dict[str, int]:
    """Heuristically count Experience, Projects, and Education entries using date ranges."""
    date_pat = re.compile(r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:(?:19|20)\d{2}|present|current)\b", re.I)
    counts = {"experience": 0, "projects": 0, "education": 0}
    cur: str | None = None
    for raw_ln in (resume_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        norm = ln.lower().strip("#*:- ")
        if len(norm) <= 36:
            if norm in {"experience", "work experience", "employment", "professional experience"}:
                cur = "experience"
                continue
            if norm in {"projects", "selected projects", "key projects", "personal projects"}:
                cur = "projects"
                continue
            if norm in {"education", "academic background", "academics"}:
                cur = "education"
                continue
            if norm in {"skills", "technical skills", "summary", "profile", "extracurricular activities", "certifications", "activities"}:
                cur = None
                continue
        if cur and date_pat.search(ln):
            counts[cur] += 1
    return counts


def _restore_missing_contact_details(original_text: str, candidate: StructuredResume) -> StructuredResume:
    """Guarantee real email, phone, LinkedIn, and GitHub from the original resume stay verbatim."""
    found = extract_contact_details(original_text)
    originals = found["phones"] + found["emails"] + found["linkedin"] + found["github"]
    if not originals:
        return candidate

    raw_line = (candidate.contact_line or "").strip()
    parts = [p.strip() for p in re.split(r"\s*[|•·;]\s*", raw_line) if p.strip()]
    placeholder_pat = re.compile(
        r"^(?:\[[^\]]*(?:email|phone|linkedin|github|contact|url|number)[^\]]*\]|(?:your[._-]?email|name)@example\.com|redacted|omitted|n/a)$",
        re.I,
    )
    cleaned_parts: list[str] = [p for p in parts if not placeholder_pat.match(p)]

    # Also drop placeholder example.com emails if the original has a real non-example email
    orig_real_emails = [e for e in found["emails"] if not e.lower().endswith("@example.com")]
    if orig_real_emails:
        cleaned_parts = [p for p in cleaned_parts if "example.com" not in p.lower()]

    cur_joined = " | ".join(cleaned_parts)
    cur_low = cur_joined.lower()
    cur_digits = re.sub(r"\D+", "", cur_joined)

    # Remove bare labels like "LinkedIn" or "GitHub" when we are going to insert the real URL
    def _drop_bare_label(label: str) -> None:
        nonlocal cleaned_parts
        cleaned_parts = [p for p in cleaned_parts if p.strip().rstrip(":").lower() != label]

    to_add: list[str] = []
    for phone in found["phones"]:
        pd = re.sub(r"\D+", "", phone)
        if pd and pd not in cur_digits:
            to_add.append(phone)
    for email in found["emails"]:
        if email.lower() not in cur_low:
            to_add.append(email)
    for li in found["linkedin"]:
        if li.lower() not in cur_low:
            _drop_bare_label("linkedin")
            to_add.append(li)
    for gh in found["github"]:
        if gh.lower() not in cur_low:
            _drop_bare_label("github")
            to_add.append(gh)

    if not to_add and len(cleaned_parts) == len(parts):
        return candidate

    final_parts = cleaned_parts + to_add
    return candidate.model_copy(update={"contact_line": " | ".join(final_parts)})


def _check_resume_completeness(
    original_text: str,
    candidate: StructuredResume,
) -> tuple[bool, str]:
    """Reject LLM outputs that silently drop jobs, projects, education, or large chunks of content."""
    orig_sections = detect_sections(original_text)
    orig_counts = _estimate_section_entries(original_text)
    reasons: list[str] = []

    if orig_sections.get("experience") and not candidate.experience:
        reasons.append("dropped entire Experience section")
    elif orig_counts["experience"] >= 2:
        min_exp = max(2, orig_counts["experience"] - 1)
        if len(candidate.experience) < min_exp:
            reasons.append(f"kept only {len(candidate.experience)}/{orig_counts['experience']} experience entries")

    if orig_sections.get("projects") and not candidate.projects:
        reasons.append("dropped entire Projects section")
    elif orig_counts["projects"] >= 2 and len(candidate.projects) < max(2, orig_counts["projects"] - 1):
        reasons.append(f"kept only {len(candidate.projects)}/{orig_counts['projects']} project entries")

    if orig_sections.get("education") and not candidate.education:
        reasons.append("dropped entire Education section")

    orig_words = len(re.findall(r"[A-Za-z0-9]+", original_text or ""))
    cand_md = render_markdown(candidate)
    cand_words = len(re.findall(r"[A-Za-z0-9]+", cand_md))
    if orig_words >= 180 and cand_words < int(orig_words * 0.65):
        reasons.append(f"content truncated ({cand_words} words vs {orig_words} original words)")

    if reasons:
        return (False, "; ".join(reasons))
    return (True, "ok")


def _format_keyword_brief(intel) -> str:
    explicit_lines = [
        f"- {k.term} (target: {k.target_section}" + (f" / {k.target_project}" if k.target_project else "") + ")"
        for k in intel.explicit_keywords
    ]
    hidden_lines = [
        f"- {k.term} (rationale: {k.rationale}; target: {k.target_section}"
        + (f" / {k.target_project}" if k.target_project else "")
        + ")"
        for k in intel.hidden_keywords
    ]
    acronyms = ", ".join(intel.acronym_pairs) if intel.acronym_pairs else "Use standard expansions where natural"
    return (
        f"ROLE: {intel.role_title} ({intel.seniority}, {intel.domain})\n\n"
        f"EXPLICIT JD KEYWORDS TO COVER:\n" + "\n".join(explicit_lines) + "\n\n"
        f"HIDDEN / IMPLICIT ATS KEYWORDS TO WEAVE NATURALLY:\n" + "\n".join(hidden_lines) + "\n\n"
        f"ACRONYM PAIRS TO INCLUDE ONCE:\n{acronyms}\n"
    )


def optimize_resume(
    resume_text: str,
    jd_text: str,
    router: LLMRouter,
    max_rounds: int = 2,
    target_score: float = 95.0,
    market: str = "MENA Tech",
    preferred_provider: str | None = None,
    output_dir: Path | str | None = None,
    run_id: str | None = None,
    company_hidden_skills: list[str] | None = None,
    company_headlines: list[str] | None = None,
    company_tech_stack_summary: str = "",
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> OptimizationResult:
    """Transform resume coherently for explicit, hidden, and company-profile keywords and verify across 6 ATS engines."""
    def _emit(pct: int, step: str, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(pct, step, msg)
            except Exception:
                pass

    rid = run_id or uuid.uuid4().hex[:10]
    out_dir = Path(output_dir) if output_dir else (OUTPUTS_DIR / rid)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Keyword intelligence (explicit + hidden + company employee LinkedIn signals)
    _emit(42, "keywords", "Extracting explicit and hidden ATS keywords...")
    intel, trace = extract_keyword_intelligence(
        resume_text=resume_text,
        jd_text=jd_text,
        router=router,
        market=market,
        preferred_provider=preferred_provider,
        company_hidden_skills=company_hidden_skills,
        company_headlines=company_headlines,
    )

    # 2. Baseline (Before) evaluation across all 6 open-source ATS libraries
    _emit(52, "baseline", f"Extracted {len(intel.explicit_keywords)} explicit & {len(intel.hidden_keywords)} hidden keywords — scoring baseline...")
    before_eval = evaluate_all(resume_text, jd_text, intel)

    # 3. Round 1: Coherent transformation with grounded project adaptations
    _emit(58, "round1", f"Baseline ATS {before_eval.overall_ats_score:.1f} · Rewriting resume & adapting projects...")
    system_prompt = (
        f"You are an expert technical resume writer optimizing a software engineer's resume for classic, "
        f"non-agentic ATS parsers in the {market} market (TF-IDF, BM25, keyword matchers, semantic embeddings). "
        f"STRICT RULES:\n"
        f"1. MANDATORY FULL PRESERVATION: Keep the candidate's real name, EXACT contact info (email address, real phone number, "
        f"LinkedIn URL, and GitHub URL verbatim in contact_line — NEVER omit, redact, or replace with placeholders), "
        f"AND EVERY SINGLE job/experience entry, "
        f"EVERY SINGLE project, EVERY SINGLE degree/education entry, and ALL certifications/specializations from the original resume. "
        f"NEVER delete, skip, truncate, or merge entries.\n"
        f"2. COHERENT HUMAN-READABLE PROSE ONLY: write natural, crisp, senior-level engineering bullets that a CTO would "
        f"love reading. NEVER insert invisible text, zero-width chars, spammy repetition, or raw comma-separated keyword walls inside prose. "
        f"Use standard ASCII hyphens (-) instead of non-breaking hyphens.\n"
        f"3. ADAPT PROJECTS THOUGHTFULLY: update the candidate's existing project descriptions and bullets so they realistically "
        f"showcase the newly matched explicit and hidden keywords as applied engineering choices, architecture decisions, testing, "
        f"security, observability, or deployment practices — with concrete metrics.\n"
        f"4. INCLUDE ALL 5 CORE ATS SECTIONS: Summary, Skills (grouped logically, max ~8-10 items per category line), Work Experience, Projects, Education.\n"
        f"5. START EVERY BULLET with a strong past-tense engineering action verb (Architected, Built, Engineered, Optimized, Deployed, Instrumented, Secured, Automated, Reduced, Scaled).\n"
        f"6. TRUTHFUL, DEFENSIBLE METRICS ONLY: Preserve ALL real numbers and metrics from the original resume "
        f"(e.g., latency, accuracy, error-rate reductions, team sizes, durations, cluster purity). "
        f"NEVER invent fake, arbitrary, or unverifiable percentages or dollar figures "
        f"(e.g., do NOT fabricate claims like 'boosting student projects by 20%', 'improving efficiency by 30%', "
        f"or 'reducing grading time by 40%' if those numbers were not in the original resume). "
        f"If an original bullet has no number, write a crisp, concrete engineering outcome without making up a percentage.\n"
        f"7. AVOID OVER-REPETITION: try not to repeat any single technical keyword more than 5 times total across the whole resume (anti-stuffing guard). "
        f"Write concisely so all entries fit comfortably on ONE single PDF page (typically 480-780 words).\n"
        f"8. Populate project_adaptations concisely (for each adapted project: up to 1-2 short before_bullets, 1-2 short after_bullets, integrated_keywords, and a 1-sentence rationale) to keep JSON compact and complete."
    )

    company_hint = ""
    if company_headlines:
        company_hint += (
            "\nTARGET COMPANY EMPLOYEE HEADLINES (align resume headline & positioning naturally):\n"
            + "\n".join(f"- {h}" for h in company_headlines[:6])
            + "\n"
        )
    if company_tech_stack_summary and company_tech_stack_summary.strip():
        company_hint += (
            "\nINVESTIGATED COMPANY TECH STACK (incorporate truthful overlap naturally where grounded in candidate experience):\n"
            + company_tech_stack_summary.strip()[:900]
            + "\n"
        )

    contact_found = extract_contact_details(resume_text)
    contact_flat = (
        contact_found["phones"]
        + contact_found["emails"]
        + contact_found["linkedin"]
        + contact_found["github"]
    )
    contact_hint = (
        f"CANDIDATE CONTACT DETAILS (COPY ALL VERBATIM INTO contact_line):\n{' | '.join(contact_flat)}\n\n"
        if contact_flat
        else ""
    )

    user_prompt = (
        f"{contact_hint}"
        f"ORIGINAL CANDIDATE RESUME:\n{resume_text[:7000]}\n\n"
        f"TARGET JOB DESCRIPTION:\n{jd_text[:6000]}\n\n"
        f"{_format_keyword_brief(intel)}"
        f"{company_hint}\n"
        f"Ensure the transformed resume naturally integrates EVERY explicit and hidden keyword listed above across Summary, grouped Skills, Experience, and adapted Projects."
    )

    def _validate_completeness(out_obj: _LLMOptimizationOutput) -> tuple[bool, str]:
        return _check_resume_completeness(resume_text, out_obj.structured_resume)

    r1_out, _p1, _m1, t1 = router.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_model=_LLMOptimizationOutput,
        stage="optimize_round_1",
        preferred_provider=preferred_provider,
        max_tokens=4500,
        validator=_validate_completeness,
    )
    trace.extend(t1)

    best_struct = _restore_missing_contact_details(resume_text, r1_out.structured_resume)
    best_adaptations = r1_out.project_adaptations
    best_md = render_markdown(best_struct)
    best_txt = render_plain_text(best_struct)
    best_eval = evaluate_all(best_md, jd_text, intel)
    rounds_executed = 1

    # 4. Round 2: Surgical ATS gap closure if any keywords or engines are below target
    if max_rounds >= 2:
        missing_terms: list[str] = []
        for eng in best_eval.engines:
            if eng.engine_id in {"rapidfuzz_yake", "dsresumatch"}:
                missing_terms.extend(eng.missing_terms)
        missing_terms = list(dict.fromkeys(m for m in missing_terms if m.strip()))
        low_engines = [
            f"{e.library} ({e.ats_score_100:.1f}/100)"
            for e in best_eval.engines
            if e.ats_score_100 < target_score
        ]

        needs_round2 = (
            bool(missing_terms)
            or best_eval.explicit_keyword_coverage < 99.0
            or best_eval.hidden_keyword_coverage < 95.0
            or best_eval.overall_ats_score < target_score
            or not best_eval.readability.human_readable_pass
        )

        if needs_round2:
            _emit(76, "round2", f"Round 1 ATS {best_eval.overall_ats_score:.1f} · Closing remaining keyword gaps...")
            r2_system = (
                "You are performing a single surgical ATS refinement pass on an already strong technical resume. "
                "Include the EXACT verbatim spelling of every missing term in natural prose "
                "(do not paraphrase, e.g., write 'asynchronous programming', not just 'asynchronous Python'). "
                "Integrate missing terms naturally inside existing bullets, project descriptions, or the appropriate grouped Skills line. "
                "Keep prose completely natural and human-readable, keep total length 450-820 words, start bullets with strong action verbs, "
                "avoid repeating any single keyword > 5 times, preserve ALL candidate identity/contact_line (exact email, real phone number, LinkedIn URL, GitHub URL)/dates/companies/projects/education, "
                "and NEVER invent fake or unverifiable percentages/numbers not grounded in the original resume."
            )
            r2_user = (
                f"CURRENT OPTIMIZED RESUME JSON:\n{json.dumps(best_struct.model_dump(), indent=2)}\n\n"
                f"CURRENT PROJECT ADAPTATIONS JSON:\n{json.dumps([a.model_dump() for a in best_adaptations], indent=2)}\n\n"
                f"MISSING TERMS TO INTEGRATE NATURALLY: {', '.join(missing_terms[:20]) if missing_terms else 'None'}\n"
                f"BELOW-TARGET ATS ENGINES: {', '.join(low_engines) if low_engines else 'None'}\n"
                f"READABILITY WARNINGS: {'; '.join(best_eval.readability.warnings) if best_eval.readability.warnings else 'None'}\n"
                f"TARGET JOB DESCRIPTION EXCERPT:\n{jd_text[:3500]}\n\n"
                f"Return the improved structured_resume and updated project_adaptations."
            )
            try:
                r2_out, _p2, _m2, t2 = router.generate_json(
                    system_prompt=r2_system,
                    user_prompt=r2_user,
                    schema_model=_LLMOptimizationOutput,
                    stage="optimize_round_2",
                    preferred_provider=preferred_provider,
                    max_tokens=4500,
                    validator=_validate_completeness,
                )
                trace.extend(t2)
                cand_struct = _restore_missing_contact_details(resume_text, r2_out.structured_resume)
                # Never let Round 2 drop any job/project/education entry that Round 1 kept
                lost_entries = (
                    len(cand_struct.experience) < len(best_struct.experience)
                    or len(cand_struct.projects) < len(best_struct.projects)
                    or len(cand_struct.education) < len(best_struct.education)
                )
                if lost_entries:
                    trace.append(
                        ProviderAttempt(
                            provider="guard",
                            model="completeness",
                            stage="optimize_round_2",
                            success=False,
                            latency_ms=0,
                            error="Rejected Round 2 because it dropped entries kept by Round 1",
                        )
                    )
                    cand_struct = best_struct
                cand_md = render_markdown(cand_struct)
                cand_txt = render_plain_text(cand_struct)
                cand_eval = evaluate_all(cand_md, jd_text, intel)
                rounds_executed = 2

                # Accept Round 2 if readability passes and score/coverage improves (or fixes prior readability failure)
                prev_pass = best_eval.readability.human_readable_pass
                cand_pass = cand_eval.readability.human_readable_pass
                prev_cov = (best_eval.explicit_keyword_coverage + best_eval.hidden_keyword_coverage) / 2.0
                cand_cov = (cand_eval.explicit_keyword_coverage + cand_eval.hidden_keyword_coverage) / 2.0

                should_accept = (
                    (not prev_pass and cand_pass)
                    or (
                        cand_pass
                        and (
                            cand_eval.overall_ats_score > best_eval.overall_ats_score
                            or (cand_cov > prev_cov and cand_eval.overall_ats_score >= best_eval.overall_ats_score - 1.0)
                        )
                    )
                    or (not prev_pass and not cand_pass and cand_eval.readability.coherence_score_100 > best_eval.readability.coherence_score_100)
                )
                if should_accept:
                    best_struct = cand_struct
                    best_adaptations = r2_out.project_adaptations or best_adaptations
                    best_md = cand_md
                    best_txt = cand_txt
                    best_eval = cand_eval
            except Exception as exc:
                trace.append(
                    ProviderAttempt(
                        provider="router",
                        model="-",
                        stage="optimize_round_2",
                        success=False,
                        latency_ms=0,
                        error=f"Kept round 1 result: {str(exc)[:180]}",
                    )
                )
        else:
            _emit(86, "round2", f"Round 1 hit {best_eval.overall_ats_score:.1f} — no refinement needed.")
    else:
        _emit(86, "round2", "Single-round mode complete.")

    best_struct = _restore_missing_contact_details(resume_text, best_struct)
    best_md = render_markdown(best_struct)
    best_txt = render_plain_text(best_struct)

    # 5. Export clean ATS-safe artifacts and verify PDF round-trip extraction
    _emit(90, "export", "Generating 1-page PDF, DOCX, Markdown & ZIP bundle...")
    md_path = out_dir / "optimized_resume.md"
    txt_path = out_dir / "optimized_resume.txt"
    docx_path = out_dir / "optimized_resume.docx"
    pdf_path = out_dir / "optimized_resume.pdf"
    report_path = out_dir / "ats_report.json"

    md_path.write_text(best_md, encoding="utf-8")
    txt_path.write_text(best_txt, encoding="utf-8")
    export_docx(best_struct, docx_path)
    export_pdf(best_struct, pdf_path)

    expected_terms = [k.term for k in intel.explicit_keywords[:22]] + [k.term for k in intel.hidden_keywords[:16]]
    pdf_check = verify_pdf_roundtrip(pdf_path, expected_terms, source_text=best_txt)
    docx_check = verify_docx_roundtrip(docx_path, expected_terms, source_text=best_txt)
    pdf_check["docx_roundtrip"] = docx_check

    exported_files = {
        "md": str(md_path),
        "txt": str(txt_path),
        "docx": str(docx_path),
        "pdf": str(pdf_path),
        "json": str(report_path),
    }

    result = OptimizationResult(
        run_id=rid,
        before_eval=before_eval,
        after_eval=best_eval,
        keyword_intel=intel,
        structured_resume=best_struct,
        optimized_markdown=best_md,
        optimized_plain_text=best_txt,
        project_adaptations=best_adaptations,
        rounds_executed=rounds_executed,
        provider_trace=trace,
        exported_files=exported_files,
        pdf_roundtrip_verified=pdf_check,
    )
    report_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    zip_path = create_run_zip(out_dir)
    result.exported_files["zip"] = str(zip_path)
    report_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
