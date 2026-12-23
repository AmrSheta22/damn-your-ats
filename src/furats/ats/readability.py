"""Human readability, anti-stuffing, and invisible-character coherence checks."""

from __future__ import annotations

import re
from collections import Counter

import textstat

from furats.models import ReadabilityReport

INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u2060\u00ad\x00-\x08\x0b\x0c\x0e-\x1f]")

STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "using", "into", "across",
    "have", "has", "was", "were", "are", "but", "not", "all", "can", "will", "via",
    "our", "your", "their", "its", "per", "over", "under", "more", "than", "when",
    "who", "where", "which", "while", "through", "within", "between", "such", "also",
    "both", "each", "end", "high", "low", "new", "built", "designed", "implemented",
    "developed", "managed", "led", "worked", "experience", "project", "projects",
    "skills", "summary", "education", "engineering", "engineer", "software", "team",
})


def _extract_prose_bullets(text: str) -> list[str]:
    bullets: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s*[-*•●]\s+(.+)$", line)
        if m:
            content = m.group(1).strip()
            # Skip markdown skill-category lines like "**Cloud:** AWS, Docker, ..."
            if re.match(r"^\*\*[^*]+:\*\*", content):
                continue
            bullets.append(content)
    return bullets


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def _fallback_readability_scores(text: str) -> tuple[float, float]:
    sentences = [s for s in re.split(r"[.!?\n]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return (60.0, 10.0)
    n_sent = max(1, len(sentences))
    n_words = len(words)
    n_syl = sum(_count_syllables(w) for w in words)
    fre = 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (n_syl / n_words)
    fk = 0.39 * (n_words / n_sent) + 11.8 * (n_syl / n_words) - 15.59
    return (float(fre), float(fk))


def _safe_textstat_scores(prose_text: str) -> tuple[float, float]:
    try:
        fre = float(textstat.flesch_reading_ease(prose_text))
        fk = float(textstat.flesch_kincaid_grade(prose_text))
        return (fre, fk)
    except Exception:
        return _fallback_readability_scores(prose_text)


def check_readability(
    resume_text: str,
    target_keywords: list[str] | None = None,
) -> ReadabilityReport:
    """Evaluate whether a resume remains clean, natural, and human-readable."""
    invisible_found = len(INVISIBLE_CHARS_RE.findall(resume_text))
    words = re.findall(r"[A-Za-z][A-Za-z0-9+#./-]*", resume_text)
    word_count = len(words)

    prose_text = "\n".join(
        ln for ln in resume_text.splitlines()
        if not ln.strip().startswith("#") and ln.strip()
    )
    if word_count >= 20:
        fre, fk = _safe_textstat_scores(prose_text)
    else:
        fre = 60.0
        fk = 10.0

    bullets = _extract_prose_bullets(resume_text)
    avg_bullet_words = (
        sum(len(b.split()) for b in bullets) / len(bullets)
        if bullets else 0.0
    )

    # Anti-stuffing checks across content tokens and explicit target keywords
    lower_tokens = [w.lower().strip(".,;:()[]") for w in words]
    filtered = [t for t in lower_tokens if len(t) >= 3 and t not in STOPWORDS and not t.isdigit()]
    token_counts = Counter(filtered)
    max_term, max_token_repeats = token_counts.most_common(1)[0] if token_counts else ("", 0)

    max_kw_repeats = 0
    max_kw_term = max_term
    max_density = (max_token_repeats / max(word_count, 1)) * 100.0
    low_text = resume_text.lower()

    if target_keywords:
        for kw in target_keywords:
            kw_clean = kw.strip().lower()
            if len(kw_clean) < 2:
                continue
            pattern = r"(?<![a-z0-9])" + re.escape(kw_clean) + r"(?![a-z0-9])"
            count = len(re.findall(pattern, low_text))
            kw_words = max(len(kw_clean.split()), 1)
            density = (count * kw_words / max(word_count, 1)) * 100.0
            if count > max_kw_repeats:
                max_kw_repeats = count
                max_kw_term = kw
            if density > max_density:
                max_density = density

    effective_max_repeats = max(max_token_repeats, max_kw_repeats)
    effective_term = max_kw_term if max_kw_repeats >= max_token_repeats else max_term

    # Detect ungrouped comma-stuffed walls (>25 comma-separated items in a single line)
    long_comma_runs = 0
    for ln in resume_text.splitlines():
        if ln.count(",") >= 25:
            long_comma_runs += 1

    # Detect duplicate sentences/bullets
    seen_bullets: set[str] = set()
    duplicates: list[str] = []
    for b in bullets:
        norm = re.sub(r"[^a-z0-9]+", " ", b.lower()).strip()
        if len(norm) >= 25:
            if norm in seen_bullets:
                duplicates.append(b[:80])
            seen_bullets.add(norm)

    warnings: list[str] = []
    penalties = 0.0

    if invisible_found > 0:
        warnings.append(f"Found {invisible_found} invisible/zero-width Unicode characters.")
        penalties += 45.0
    if long_comma_runs > 0:
        warnings.append(f"Found {long_comma_runs} ungrouped comma-stuffed line(s) (>25 items).")
        penalties += 25.0
    if max_density > 4.0:
        warnings.append(f"Keyword density too high ({max_density:.2f}% > 4.0%) for '{effective_term}'.")
        penalties += min(25.0, (max_density - 4.0) * 10.0)
    if effective_max_repeats > 8:
        warnings.append(f"Term '{effective_term}' repeated {effective_max_repeats} times (>8).")
        penalties += min(20.0, (effective_max_repeats - 8) * 4.0)
    if duplicates:
        warnings.append(f"Found {len(duplicates)} duplicate bullet sentence(s).")
        penalties += min(25.0, len(duplicates) * 10.0)
    if word_count > 1050:
        warnings.append(f"Resume is lengthy ({word_count} words); consider tightening under 950 words.")
        penalties += min(15.0, (word_count - 1050) / 50.0)
    if bullets and (avg_bullet_words < 6 or avg_bullet_words > 42):
        warnings.append(f"Average bullet length ({avg_bullet_words:.1f} words) is outside natural 6-42 range.")
        penalties += 10.0
    # Technical resumes naturally have lower Flesch scores due to multi-syllable jargon
    if fre < 5.0 and word_count >= 50:
        warnings.append(f"Flesch Reading Ease is very low ({fre:.1f}); prose may feel overly dense.")
        penalties += 12.0

    coherence = max(0.0, min(100.0, 100.0 - penalties))
    human_readable_pass = (
        invisible_found == 0
        and long_comma_runs == 0
        and len(duplicates) == 0
        and max_density <= 4.5
        and effective_max_repeats <= 9
        and coherence >= 75.0
    )

    return ReadabilityReport(
        flesch_reading_ease=round(fre, 2),
        fk_grade_level=round(fk, 2),
        word_count=word_count,
        avg_bullet_words=round(avg_bullet_words, 1),
        max_keyword_density_pct=round(max_density, 2),
        max_term_repeats=effective_max_repeats,
        max_repeated_term=effective_term,
        duplicate_sentences=duplicates,
        invisible_chars_found=invisible_found,
        long_comma_runs=long_comma_runs,
        coherence_score_100=round(coherence, 2),
        human_readable_pass=human_readable_pass,
        warnings=warnings,
    )
