# <img src="web/logo.svg" alt="Damn Your ATS" width="28" height="28" align="absmiddle" /> Damn Your ATS

A minimal, single-page tech resume optimizer and ATS benchmark suite built for **real engineering jobs**.

Upload your resume, paste a job link (**LinkedIn**, **Indeed**, or **Wuzzuf**) or job description, and click **Optimize Resume**. The app pulls the posting details, finds public LinkedIn profiles of matching employees at that company (using **zero LLM tokens** via DuckDuckGo), uncovers **hidden company skills and adjacent roles**, rewrites your resume coherently without fabricating numbers or hiding text, checks it against **6 open-source non-agentic ATS libraries**, and exports a **guaranteed 1-page ATS-safe PDF** (plus DOCX, Markdown, TXT, JSON, and ZIP).

![Damn Your ATS — Minimal Single-Page Interface](docs/screenshot-home.png)

---

## How It Works

```mermaid
flowchart LR
    U[Resume PDF/DOCX/MD/TXT\n+ Job URL or Description] --> S[job_scraper.py\nLinkedIn guest API / JSON-LD / DDG fallback]
    S --> C[company_search.py\n0-token DuckDuckGo LinkedIn lookup\nTitle Match -> Skill Fallback]
    C --> K[keyword_intel.py\nExplicit + Hidden + Employee Skills]
    K --> O[optimizer.py\nGrounded Metrics + Completeness Guard]
    O --> R[LLMRouter\nGemini -> Groq -> SiliconFlow -> Gonka\n-> OpenRouter -> Cohere -> DeepSeek -> Mistral]
    R --> O
    O --> E[6 Open-Source ATS Engines\n+ Readability Guard]
    E --> X[exporters.py\nAuto-fit 1-Page PDF / DOCX / MD / TXT / ZIP]
```

1. **Scrape & parse (no LLM tokens):** Fetches public job details from LinkedIn (`jobs-guest/jobs/api/jobPosting/<id>`), Indeed, Wuzzuf, Greenhouse, or Lever via JSON-LD `JobPosting` / HTML parsing, with DuckDuckGo snippet fallback when a site rate-limits (HTTP 429).
2. **Company LinkedIn lookup (no LLM tokens):** Searches `site:linkedin.com/in/ "<Company>" "<Job Title>"`. If exact title matches are sparse, falls back to core JD skills to uncover **hidden company skills** and **hidden adjacent job titles**.
3. **Coherent resume optimization:** Feeds explicit JD terms, implicit ATS keywords, **and** real employee headlines/skills from that company into the LLM router. Strict prompts preserve every job, project, degree, and real metric — **no fabricated percentages**, **no hidden white/zero-width text**, and a hard completeness validator rejects truncated model outputs and automatically fails over.
4. **Multi-engine ATS scoring & readability guard:** Evaluates Before → After across 6 open-source non-agentic engines and verifies human readability (`textstat`, keyword density, repetition, zero invisible chars).
5. **Single-page clean export:** `export_pdf()` sanitizes all Unicode dashes/spaces (`U+2011`, `U+202F`, etc.) to WinAnsi/ASCII so Helvetica never garbles characters, and auto-fits layout presets so every CV lands cleanly on **1 page**.

---

## Why It Works (Non-Agentic ATS Design)

Most enterprise hiring pipelines in MENA/GCC and globally still run **classic lexical + structural ATS parsers** (Workday, Taleo, Greenhouse, Lever, SmartRecruiters, Elasticsearch/BM25) rather than LLM agents. Resumes get filtered out when they miss:
- Exact role phrasing & acronym pairs (`Amazon Web Services (AWS)`, `CI/CD`, `Infrastructure as Code (IaC)`).
- Implied stack expectations (`FastAPI` → `Pydantic`, `OpenAPI`, `Pytest`, `Asyncio`).
- Company-specific internal terminology actually used by current engineers at that company.

By grounding the rewrite in **all three layers** while keeping prose human-readable, candidates pass automated screening *and* hold up under engineering-manager review.

---

## 6 Open-Source ATS Engines Benchmarked

| Engine | Library | What It Measures |
|---|---|---|
| **1. Section & Keyword ATS** | `dsresumatch==1.1.8` | Benchmark sections (`Summary`, `Skills`, `Work Experience`, `Projects`, `Education`, `Contact`) + keyword coverage |
| **2. CountVectorizer Cosine** | `resume-matcher==0.2` | Word-frequency cosine similarity on `.docx` inputs |
| **3. Lexical Vector Similarity** | `scikit-learn` TF-IDF (1–2g) | 2-document, background-corpus, and JD-vocabulary cosines |
| **4. Enterprise Search ATS** | `rank-bm25` (`BM25Okapi`) | Search-engine ranking against a neutral tech baseline corpus |
| **5. Exact / Fuzzy / Hidden Tech** | `rapidfuzz` + `yake` | Word-boundary, synonym/acronym, fuzzy phrase, and YAKE coverage |
| **6. Semantic Embeddings** | `fastembed` (`bge-small-en-v1.5`) | Dense ONNX semantic similarity (falls back to `TruncatedSVD` LSA in serverless/offline environments) |

---

## Live 4-Resume Benchmark Results

Executed via `python -m furats benchmark --rounds 2` across PDF, DOCX, and Markdown inputs:

| Sample | Input | Candidate | Before | After | Delta | Explicit % | Hidden % | Readability | PDF / DOCX Fidelity |
|---|:---:|---|---:|---:|---:|---:|---:|:---:|:---:|
| `01_backend_fintech` | PDF | Omar El-Masry | 38.7 | **98.2** | +59.4 | 100.0% | 100.0% | PASS | 100% / 100% |
| `02_fullstack_saas` | DOCX | Sara Al-Mansoori | 36.3 | **91.2** | +54.9 | 100.0% | 100.0% | PASS | 100% / 100% |
| `03_ml_ai_engineer` | PDF | Youssef Benali | 33.7 | **97.7** | +64.0 | 100.0% | 100.0% | PASS | 100% / 100% |
| `04_devops_sre` | MD | Nadia Khoury | 39.4 | **97.6** | +58.2 | 100.0% | 100.0% | PASS | 100% / 100% |
| **AVERAGE** | — | — | **37.0** | **96.2** | **+59.1** | **100.0%** | **100.0%** | **4/4 PASS** | **100% / 100%** |

---

## What's Tested (`pytest -v` — 18/18 Passing)

- `tests/test_ats_evaluators.py` — Canonical keyword deduplication and clean `unrelated < weak < strong` separation across all 6 ATS engines.
- `tests/test_company_search.py` — Job-title extraction, canonical LinkedIn URL slug dedupe, unrelated-company filtering, Tier 2 skill-fallback search, and hidden-job discovery.
- `tests/test_job_scraper.py` — JSON-LD `JobPosting` parsing (Wuzzuf/Indeed/LinkedIn), LinkedIn job-ID extraction, `jobs-guest` HTML fragment parsing, and honest CAPTCHA/login-wall errors.
- `tests/test_llm_router.py` — `<think>` & fenced JSON repair, circuit-breaker failover, per-model 429 cooldowns to sibling models, Cohere empty-JSON fallback, RPM/RPD budgets, and completeness validator failover.
- `tests/test_parsers_exporters.py` — DOCX/PDF round-trip fidelity, ZIP bundle creation, Unicode hyphen sanitization (`U+2011` / `U+202F` / `×`), and guaranteed **1-page** auto-fit rendering.
- `tests/test_readability.py` — Passes clean technical resumes; catches invisible Unicode characters, duplicate bullets, and comma-stuffed walls.
- `tests/test_pipeline_e2e.py` — FastAPI endpoint integration (`GET /`, `GET /api/samples`, `POST /api/company-search`, `POST /api/evaluate`, `POST /api/optimize`, `GET /api/runs`, and PDF/DOCX/MD/TXT/JSON/ZIP downloads).

---

## Local Quickstart

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
copy .env.example .env   # add your own API keys (never committed)
.venv\Scripts\python.exe -m furats serve --host 127.0.0.1 --port 8000
```

CLI commands:
```bash
furats check-apis --inference   # probe all 8 LLM providers
furats evaluate --resume r.pdf --jd j.txt
furats benchmark --rounds 2     # generate & compare all 4 tech sample resumes
pytest -v
```

---

## Deploying to Vercel

This repo includes `vercel.json`, `api/index.py`, and a serverless-friendly `requirements.txt` (using the built-in `TruncatedSVD` LSA semantic fallback so it stays lightweight on Vercel). Add your preferred LLM provider key(s) in Vercel **Settings → Environment Variables**:

- `GROQ_API_KEY` (fast, recommended primary)
- `COHERE_API_KEY` (strong long-resume fallback)
- `OPENROUTER_API_KEY` (supports `:free` models)
- Optional: `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `MISTRAL_API_KEY`, `SILICONFLOW_API_KEY`, `GONKA_API_KEY`, `GOOGLE_CSE_API_KEY`, `GOOGLE_CSE_CX`

> **Security:** `.env`, `.env.*`, `.vercel/`, `data/`, and `outputs/` are strictly gitignored. Zero API keys or personal tokens are stored in source control.

---

## License

MIT
