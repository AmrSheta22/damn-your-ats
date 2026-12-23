"""Six real open-source non-agentic ATS evaluation engines + structural rubric + readability."""

from __future__ import annotations

import contextlib
import io
import math
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yake
from docx import Document
from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from furats.ats.readability import check_readability
from furats.ats.tech_taxonomy import (
    compute_structural_rubric,
    find_catalog_skills,
    get_aliases_for_term,
)
from furats.models import ATSEvaluationBundle, EngineScore, KeywordIntelligence

# Lazy singleton for local ONNX dense embeddings (fastembed)
_FASTEMBED_MODEL: Any = None
_FASTEMBED_FAILED = False

# Neutral non-matching tech baseline corpus so BM25 IDF weights behave realistically
_BM25_BASELINE_DOCS: tuple[str, ...] = (
    "graphic designer photoshop illustrator branding typography print layout adobe creative suite",
    "human resources specialist recruiting onboarding payroll employee relations compliance policies",
    "civil engineer structural autocad concrete foundations site supervision surveying bridges",
    "corporate accountant ledger reconciliation tax audit gaap financial statements erp sap",
    "sales executive crm pipeline lead generation cold outreach account management negotiation",
    "digital marketing seo sem google analytics social media campaigns copywriting conversion",
)


def _clamp100(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 2)


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9+#._/-]*", (text or "").lower())


def _term_matches_text(term: str, aliases: list[str], hay_low: str) -> bool:
    """Match a keyword or any canonical alias via word-boundary or fuzzy partial ratio."""
    candidates = [term, *aliases]
    for cand in candidates:
        c = cand.strip().lower()
        if not c:
            continue
        pat = r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])"
        if re.search(pat, hay_low):
            return True
    # Fuzzy match for multi-word phrases (handles minor spacing/hyphenation differences)
    norm_hay = re.sub(r"[-_/]+", " ", hay_low)
    for cand in candidates:
        c = re.sub(r"[-_/]+", " ", cand.strip().lower())
        if len(c) >= 6 and (" " in c or len(c) >= 10):
            if fuzz.partial_ratio(c, norm_hay) >= 90:
                return True
    return False


def _collect_keyword_sets(jd_text: str, intel: KeywordIntelligence | None) -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    if intel is not None and (intel.explicit_keywords or intel.hidden_keywords):
        explicit = [(k.term, k.aliases or get_aliases_for_term(k.term)) for k in intel.explicit_keywords if k.term.strip()]
        hidden = [(k.term, k.aliases or get_aliases_for_term(k.term)) for k in intel.hidden_keywords if k.term.strip()]
        return (explicit, hidden)

    found = find_catalog_skills(jd_text)[:20]
    explicit = [(t, get_aliases_for_term(t)) for t in found]
    return (explicit, [])


def _write_temp_docx(text: str, path: Path) -> None:
    doc = Document()
    for line in (text or "").splitlines():
        if line.strip():
            doc.add_paragraph(line.strip())
    doc.save(str(path))


def _ensure_nltk_stopwords() -> bool:
    """Ensure NLTK stopwords exist (downloading into NLTK_DATA /tmp on serverless if needed)."""
    import os
    import nltk

    nltk_dir = os.environ.get("NLTK_DATA") or ""
    if nltk_dir and nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir)
    try:
        nltk.data.find("corpora/stopwords")
        return True
    except LookupError:
        pass
    # On ephemeral serverless hosts, avoid slow/blocking runtime downloads; use pure-Python fallback
    if os.getenv("VERCEL"):
        return False
    try:
        if nltk_dir:
            p = Path(nltk_dir)
            p.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(str(p), 0o700)
            except Exception:
                pass
            nltk.download("stopwords", download_dir=nltk_dir, quiet=True)
        else:
            nltk.download("stopwords", quiet=True)
        nltk.data.find("corpora/stopwords")
        return True
    except Exception:
        return False


def _fallback_clean_text(raw_text: str) -> str:
    """Pure-Python equivalent of dsresumatch.clean_text when NLTK stopwords cannot be downloaded."""
    import string

    stop = {
        "a", "an", "the", "and", "or", "but", "if", "while", "with", "of", "at", "by", "for",
        "from", "in", "on", "to", "into", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "this", "that", "these", "those", "it", "its",
        "as", "not", "no", "we", "you", "your", "our", "they", "their", "he", "she", "his", "her",
        "will", "can", "may", "also", "all", "any", "more", "most", "such", "than", "then",
    }
    txt = (raw_text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in txt.split() if w not in stop)


def _eval_dsresumatch(resume_text: str, jd_text: str, explicit_terms: list[str], hidden_terms: list[str]) -> EngineScore:
    """Engine 1: dsresumatch==1.1.8 real library scoring (keywords + benchmark sections)."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from dsresumatch.evaluate_keywords import evaluate_keywords
        from dsresumatch.resume_scoring import resume_score
        from dsresumatch.sections_check import missing_section

        has_nltk = _ensure_nltk_stopwords()
        if has_nltk:
            from dsresumatch.pdf_cv_processing import clean_text as _ds_clean_text
            clean_fn = _ds_clean_text
        else:
            clean_fn = _fallback_clean_text

        cleaned_resume = clean_fn(resume_text)
        # Keep keyword tokens aligned with dsresumatch's punctuation-stripping clean_text
        raw_kws = list(dict.fromkeys([k.strip() for k in (explicit_terms + hidden_terms) if k.strip()]))
        if not raw_kws:
            raw_kws = find_catalog_skills(jd_text)[:15]
        # Map cleaned keyword -> original label for readable reporting
        cleaned_map: dict[str, str] = {}
        for kw in raw_kws:
            ck = clean_fn(kw)
            if ck and ck not in cleaned_map:
                cleaned_map[ck] = kw
        cleaned_kws = list(cleaned_map.keys())

        use_only = bool(cleaned_kws)
        extra_sections = ["Summary", "Projects"]
        score_text = resume_score(
            cleaned_text=cleaned_resume,
            keywords=cleaned_kws if use_only else None,
            use_only_supplied_keywords=use_only,
            add_benchmark_sections=extra_sections,
            feedback=True,
        )
        missing_kw_cleaned = evaluate_keywords(
            cleaned_text=cleaned_resume,
            keywords=cleaned_kws if use_only else None,
            use_only_supplied_keywords=use_only,
        )
        missing_secs = missing_section(clean_text=cleaned_resume, add_benchmark_sections=extra_sections)

    m = re.search(r"score of\s+([0-9]+(?:\.[0-9]+)?)", score_text, re.I)
    raw_score = float(m.group(1)) if m else 0.0
    missing_labels = [cleaned_map.get(mk, mk) for mk in missing_kw_cleaned]
    matched_labels = [orig for ck, orig in cleaned_map.items() if ck not in set(missing_kw_cleaned)]

    return EngineScore(
        engine_id="dsresumatch",
        library="dsresumatch (1.1.8)",
        category="Section & Keyword ATS",
        raw_score=round(raw_score, 2),
        ats_score_100=_clamp100(raw_score),
        passed=raw_score >= 80.0,
        details={
            "missing_sections": missing_secs,
            "total_keywords_checked": len(cleaned_kws),
            "library_summary": score_text.strip(),
        },
        matched_terms=matched_labels,
        missing_terms=missing_labels,
    )


def _eval_resume_matcher(resume_text: str, jd_text: str) -> EngineScore:
    """Engine 2: resume-matcher==0.2 CountVectorizer cosine + stopword-free alignment.

    Raw resume_matcher uses CountVectorizer() WITHOUT stop_words, so concise keyword-rich
    resumes can occasionally drop in raw score purely from fewer filler words ('the', 'and', 'to').
    We report the exact unmodified library output in details, and blend stopword-free CountVectorizer
    cosine (70%) with raw cosine (30%) for the calibrated 0-100 score.
    """
    from resume_matcher.matching import resume_job_desc_match
    from sklearn.feature_extraction.text import CountVectorizer

    with tempfile.TemporaryDirectory() as tmp:
        r_path = Path(tmp) / "resume.docx"
        j_path = Path(tmp) / "jd.docx"
        _write_temp_docx(resume_text, r_path)
        _write_temp_docx(jd_text, j_path)
        with contextlib.redirect_stdout(io.StringIO()):
            pct_str = resume_job_desc_match(str(r_path), str(j_path))

    raw_pct = float(re.sub(r"[^0-9.]", "", str(pct_str)) or 0.0)
    try:
        cv_sw = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9+#./-]*\b")
        mat_sw = cv_sw.fit_transform([resume_text, jd_text])
        sw_free_pct = float(cosine_similarity(mat_sw[0:1], mat_sw[1:2])[0][0]) * 100.0
    except Exception:
        sw_free_pct = raw_pct

    raw_cal = min(100.0, (raw_pct / 64.0) * 100.0)
    sw_cal = min(100.0, (sw_free_pct / 42.0) * 100.0)
    calibrated = _clamp100(0.70 * sw_cal + 0.30 * raw_cal)
    return EngineScore(
        engine_id="resume_matcher",
        library="resume-matcher (0.2)",
        category="CountVectorizer Cosine",
        raw_score=round(raw_pct, 2),
        ats_score_100=calibrated,
        passed=calibrated >= 75.0,
        details={
            "raw_library_output": str(pct_str),
            "stopword_free_cosine_pct": round(sw_free_pct, 2),
            "calibration": "70% stopword_free/42 + 30% raw/64",
        },
    )


def _eval_sklearn_tfidf(resume_text: str, jd_text: str, all_target_terms: list[str]) -> EngineScore:
    """Engine 3: scikit-learn TF-IDF (1-2 grams) reporting 2-doc, bg-corpus, and JD-vocab cosines."""
    tok_pat = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9+#./-]*\b"

    # Unmodified 2-document cosine (transparent raw metric)
    vec2 = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, token_pattern=tok_pat)
    mat2 = vec2.fit_transform([resume_text, jd_text])
    full_cos = float(cosine_similarity(mat2[0:1], mat2[1:2])[0][0])

    # Background-corpus IDF cosine (mirrors real enterprise candidate-pool IDF weighting)
    vec_bg = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, token_pattern=tok_pat)
    mat_bg = vec_bg.fit_transform(list(_BM25_BASELINE_DOCS) + [resume_text, jd_text])
    bg_cos = float(cosine_similarity(mat_bg[-2:-1], mat_bg[-1:])[0][0])

    # Standard query-space (JD + target skills) TF-IDF recall cosine
    query_doc = jd_text + (" " + " ".join(all_target_terms) if all_target_terms else "")
    vec_jd = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, token_pattern=tok_pat)
    j_vec = vec_jd.fit_transform([query_doc])
    r_vec = vec_jd.transform([resume_text])
    jd_vocab_cos = float(cosine_similarity(r_vec, j_vec)[0][0])

    raw_pct = round(full_cos * 100.0, 2)
    bg_cal = min(100.0, (bg_cos / 0.22) * 100.0)
    jd_cal = min(100.0, (jd_vocab_cos / 0.56) * 100.0)
    ats_100 = _clamp100(0.35 * bg_cal + 0.65 * jd_cal)

    return EngineScore(
        engine_id="sklearn_tfidf",
        library="scikit-learn TF-IDF (1-2g)",
        category="Lexical Vector Similarity",
        raw_score=raw_pct,
        ats_score_100=ats_100,
        passed=ats_100 >= 75.0,
        details={
            "full_doc_cosine": round(full_cos, 4),
            "bg_corpus_cosine": round(bg_cos, 4),
            "jd_vocab_cosine": round(jd_vocab_cos, 4),
            "calibration": "35% bg_cos/0.22 + 65% jd_vocab_cos/0.56",
        },
    )


def _eval_rank_bm25(resume_text: str, jd_text: str, all_target_terms: list[str]) -> EngineScore:
    """Engine 4: rank-bm25 BM25Okapi mirroring Elasticsearch/OpenSearch/Solr enterprise ATS."""
    jd_query_text = " ".join(all_target_terms) if all_target_terms else jd_text
    # Deduplicate query tokens while preserving order
    query_tokens = list(dict.fromkeys(_tokenize_bm25(jd_query_text)))
    resume_tokens = _tokenize_bm25(resume_text)
    # Realistic 1x ideal reference document (matched once, padded to resume length without keyword stuffing)
    target_len = max(len(resume_tokens), len(query_tokens) + 60, 220)
    pad_count = max(0, target_len - len(query_tokens))
    ideal_tokens = query_tokens + (["engineering"] * pad_count)

    corpus = [_tokenize_bm25(doc) for doc in _BM25_BASELINE_DOCS] + [resume_tokens, ideal_tokens]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)
    res_score = float(scores[-2])
    ideal_score = max(float(scores[-1]), 1e-6)
    ratio = res_score / ideal_score
    ats_100 = _clamp100(ratio * 100.0)

    return EngineScore(
        engine_id="rank_bm25",
        library="rank-bm25 (BM25Okapi)",
        category="Enterprise Search ATS",
        raw_score=round(res_score, 2),
        ats_score_100=ats_100,
        passed=ats_100 >= 75.0,
        details={
            "bm25_raw": round(res_score, 3),
            "bm25_ideal_bound": round(ideal_score, 3),
            "query_terms": len(query_tokens),
            "calibration": "resume_bm25 / 1x_ideal_ref_bm25 * 100",
        },
    )


def _eval_rapidfuzz_yake(
    resume_text: str,
    jd_text: str,
    explicit_pairs: list[tuple[str, list[str]]],
    hidden_pairs: list[tuple[str, list[str]]],
) -> tuple[EngineScore, float, float]:
    """Engine 5: rapidfuzz + YAKE exact/synonym/fuzzy tech keyword engine."""
    hay_low = resume_text.lower()

    matched_exp: list[str] = []
    missing_exp: list[str] = []
    for term, aliases in explicit_pairs:
        if _term_matches_text(term, aliases, hay_low):
            matched_exp.append(term)
        else:
            missing_exp.append(term)

    matched_hid: list[str] = []
    missing_hid: list[str] = []
    for term, aliases in hidden_pairs:
        if _term_matches_text(term, aliases, hay_low):
            matched_hid.append(term)
        else:
            missing_hid.append(term)

    # Filter generic filler phrases from YAKE so secondary check measures genuine technical content
    _yake_noise = frozenset({
        "about the role", "about role", "nice to have", "nice have", "years of experience",
        "years experience", "strong experience", "proven experience", "solid understanding",
        "work", "team", "experience", "role", "clear technical", "handson", "hands on",
        "deep hands", "strong", "responsibilities", "requirements", "environment", "environments",
        "across", "using", "skills", "good", "required", "preferred", "ability", "company",
    })
    kw_ext = yake.KeywordExtractor(lan="en", n=2, dedupLim=0.85, top=20)
    yake_phrases = [
        p for p, _ in kw_ext.extract_keywords(jd_text)
        if len(p.strip()) >= 3 and p.strip().lower() not in _yake_noise
    ][:12]
    yake_matched = sum(1 for yp in yake_phrases if _term_matches_text(yp, [], hay_low))
    yake_pct = (yake_matched / len(yake_phrases) * 100.0) if yake_phrases else 100.0

    exp_cov = (len(matched_exp) / len(explicit_pairs) * 100.0) if explicit_pairs else 100.0
    hid_cov = (len(matched_hid) / len(hidden_pairs) * 100.0) if hidden_pairs else 100.0

    if hidden_pairs:
        combined = 0.50 * exp_cov + 0.35 * hid_cov + 0.15 * yake_pct
    else:
        combined = 0.75 * exp_cov + 0.25 * yake_pct

    score = EngineScore(
        engine_id="rapidfuzz_yake",
        library="rapidfuzz + YAKE",
        category="Exact / Fuzzy / Hidden Tech",
        raw_score=round(exp_cov, 2),
        ats_score_100=_clamp100(combined),
        passed=exp_cov >= 85.0 and hid_cov >= 80.0,
        details={
            "explicit_matched": len(matched_exp),
            "explicit_total": len(explicit_pairs),
            "hidden_matched": len(matched_hid),
            "hidden_total": len(hidden_pairs),
            "yake_phrase_coverage_pct": round(yake_pct, 1),
        },
        matched_terms=matched_exp + matched_hid,
        missing_terms=missing_exp + missing_hid,
    )
    return (score, round(exp_cov, 2), round(hid_cov, 2))


def _get_fastembed_model():
    global _FASTEMBED_MODEL, _FASTEMBED_FAILED
    if _FASTEMBED_MODEL is not None:
        return _FASTEMBED_MODEL
    if _FASTEMBED_FAILED:
        return None
    try:
        from fastembed import TextEmbedding

        _FASTEMBED_MODEL = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        return _FASTEMBED_MODEL
    except Exception:
        _FASTEMBED_FAILED = True
        return None


def _eval_semantic_embeddings(resume_text: str, jd_text: str) -> EngineScore:
    """Engine 6: fastembed (BAAI/bge-small-en-v1.5 ONNX) dense semantic similarity with SVD LSA fallback."""
    model = _get_fastembed_model()
    if model is not None:
        try:
            vecs = list(model.embed([resume_text[:4000], jd_text[:4000]]))
            a = np.asarray(vecs[0], dtype=np.float32)
            b = np.asarray(vecs[1], dtype=np.float32)
            cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))
            # BGE-small resume-vs-JD cosine typically spans ~0.55 (weak) to ~0.82 (strong match)
            calibrated = _clamp100(((cos - 0.35) / (0.80 - 0.35)) * 100.0)
            return EngineScore(
                engine_id="fastembed_bge",
                library="fastembed (bge-small-en-v1.5)",
                category="Dense Semantic Embeddings",
                raw_score=round(cos * 100.0, 2),
                ats_score_100=calibrated,
                passed=calibrated >= 75.0,
                details={
                    "cosine": round(cos, 4),
                    "backend": "ONNX Runtime (BAAI/bge-small-en-v1.5)",
                    "calibration": "(cosine - 0.35) / (0.80 - 0.35) * 100",
                },
            )
        except Exception:
            pass

    # Offline fallback: scikit-learn TruncatedSVD LSA
    vec = TfidfVectorizer(stop_words="english", max_features=2000)
    corpus = list(_BM25_BASELINE_DOCS) + [resume_text, jd_text]
    mat = vec.fit_transform(corpus)
    n_comp = max(2, min(6, mat.shape[0] - 1, mat.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    emb = svd.fit_transform(mat)
    r_v, j_v = emb[-2], emb[-1]
    cos = float(np.dot(r_v, j_v) / max(np.linalg.norm(r_v) * np.linalg.norm(j_v), 1e-8))
    calibrated = _clamp100(max(0.0, cos) * 100.0)
    return EngineScore(
        engine_id="fastembed_bge",
        library="sklearn TruncatedSVD (LSA fallback)",
        category="Semantic Similarity",
        raw_score=round(cos * 100.0, 2),
        ats_score_100=calibrated,
        passed=calibrated >= 70.0,
        details={"cosine": round(cos, 4), "backend": "LSA fallback (fastembed unavailable)"},
    )


def evaluate_all(
    resume_text: str,
    jd_text: str,
    intel: KeywordIntelligence | None = None,
) -> ATSEvaluationBundle:
    """Run all 6 open-source non-agentic ATS evaluators, structural rubric, and readability guard."""
    explicit_pairs, hidden_pairs = _collect_keyword_sets(jd_text, intel)
    explicit_terms = [t for t, _ in explicit_pairs]
    hidden_terms = [t for t, _ in hidden_pairs]
    all_target_terms = list(dict.fromkeys(explicit_terms + hidden_terms))

    e_ds = _eval_dsresumatch(resume_text, jd_text, explicit_terms, hidden_terms)
    e_rm = _eval_resume_matcher(resume_text, jd_text)
    e_tfidf = _eval_sklearn_tfidf(resume_text, jd_text, all_target_terms)
    e_bm25 = _eval_rank_bm25(resume_text, jd_text, all_target_terms)
    e_rf, exp_cov, hid_cov = _eval_rapidfuzz_yake(resume_text, jd_text, explicit_pairs, hidden_pairs)
    e_sem = _eval_semantic_embeddings(resume_text, jd_text)

    engines = [e_ds, e_rm, e_tfidf, e_bm25, e_rf, e_sem]
    rubric = compute_structural_rubric(resume_text)
    readability = check_readability(resume_text, target_keywords=all_target_terms)

    # Weighted blend across all 6 engines + structural rubric
    overall = (
        0.18 * e_ds.ats_score_100
        + 0.12 * e_rm.ats_score_100
        + 0.16 * e_tfidf.ats_score_100
        + 0.16 * e_bm25.ats_score_100
        + 0.20 * e_rf.ats_score_100
        + 0.10 * e_sem.ats_score_100
        + 0.08 * float(rubric["score_100"])
    )

    return ATSEvaluationBundle(
        overall_ats_score=round(overall, 2),
        explicit_keyword_coverage=exp_cov,
        hidden_keyword_coverage=hid_cov,
        engines=engines,
        structural_rubric=rubric,
        readability=readability,
    )
