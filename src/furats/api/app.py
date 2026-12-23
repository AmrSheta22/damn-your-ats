"""FastAPI web server for f_ur_ats."""

from __future__ import annotations

import base64
import json
import os
import queue
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from furats.ats.evaluators import evaluate_all
from furats.benchmark import get_sample_case, list_sample_cases
from furats.config import EXAMPLES_DIR, OUTPUTS_DIR, WEB_DIR, get_settings
from furats.exporters import create_run_zip
from furats.intelligence.company_search import analyze_company_employees_and_hidden_jobs
from furats.intelligence.job_scraper import JobScrapeError, scrape_job_url
from furats.llm.router import LLMRouter
from furats.parsers import extract_text_from_bytes, extract_text_from_file
from furats.pipeline.keyword_intel import extract_keyword_intelligence
from furats.pipeline.optimizer import optimize_resume
from furats.scheduler.health_monitor import APIHealthMonitor

settings = get_settings()
if settings.tavily_api_key and not os.getenv("TAVILY_API_KEY"):
    os.environ["TAVILY_API_KEY"] = settings.tavily_api_key
router = LLMRouter(settings)
health_monitor = APIHealthMonitor(settings, router)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    # Skip in-process background scheduler inside ephemeral serverless functions (e.g. Vercel)
    if not os.getenv("VERCEL"):
        health_monitor.start(probe_inference=False)
    yield
    if not os.getenv("VERCEL"):
        health_monitor.stop()


app = FastAPI(
    title="f_ur_ats — Tech ATS Resume Optimizer",
    version="0.2.0",
    lifespan=lifespan,
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class ScheduleUpdateRequest(BaseModel):
    interval_minutes: int | None = None
    paused: bool | None = None


async def _read_input(file: UploadFile | None, text: str | None, label: str) -> str:
    if file is not None and file.filename:
        raw = await file.read()
        if raw:
            extracted = extract_text_from_bytes(file.filename, raw)
            if extracted.strip():
                return extracted
    if text and text.strip():
        return text.strip()
    raise HTTPException(status_code=400, detail=f"Please upload a {label} file or paste {label} text.")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse("<h1>f_ur_ats</h1><p>UI assets missing.</p>")
    return HTMLResponse(
        idx.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/demo-sample")
def demo_sample() -> dict[str, str]:
    resume_md = EXAMPLES_DIR / "sample_resume.md"
    jd_txt = EXAMPLES_DIR / "sample_jd.txt"
    return {
        "resume_text": resume_md.read_text(encoding="utf-8") if resume_md.exists() else "",
        "jd_text": jd_txt.read_text(encoding="utf-8") if jd_txt.exists() else "",
    }


@app.get("/api/samples")
def api_samples() -> dict[str, Any]:
    return {"samples": list_sample_cases()}


@app.get("/api/samples/{slug}")
def api_sample_detail(slug: str) -> dict[str, Any]:
    case = get_sample_case(slug)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Unknown sample slug '{slug}'")
    resume_path = Path(case["resume_path"])
    jd_path = Path(case["jd_path"])
    return {
        **case,
        "resume_text": extract_text_from_file(resume_path) if resume_path.exists() else "",
        "jd_text": jd_path.read_text(encoding="utf-8") if jd_path.exists() else "",
    }


@app.post("/api/company-search")
async def api_company_search(
    company_name: str = Form(...),
    jd_file: UploadFile | None = File(default=None),
    jd_text: str | None = Form(default=None),
    resume_file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    job_title: str = Form(default=""),
    max_profiles: int = Form(default=10),
    always_expand_skills: bool = Form(default=True),
    provider: str = Form(default="auto"),
) -> dict[str, Any]:
    """Search public LinkedIn profiles for a company, match JD skills, and surface hidden jobs (zero LLM tokens)."""
    comp = company_name.strip()
    if not comp:
        raise HTTPException(status_code=400, detail="company_name is required.")
    jd_txt = await _read_input(jd_file, jd_text, "job description")

    res_txt = ""
    if resume_file is not None and resume_file.filename:
        raw = await resume_file.read()
        if raw:
            res_txt = extract_text_from_bytes(resume_file.filename, raw)
    elif resume_text and resume_text.strip():
        res_txt = resume_text.strip()

    try:
        result = analyze_company_employees_and_hidden_jobs(
            company_name=comp,
            jd_text=jd_txt,
            resume_text=res_txt,
            job_title_override=job_title.strip(),
            max_profiles=max(1, min(20, int(max_profiles))),
            always_expand_skills=bool(always_expand_skills),
            provider_mode=provider.strip() or "auto",
        )
        return result.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Company search failed: {exc}") from exc


@app.post("/api/evaluate")
async def api_evaluate(
    resume_file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    jd_file: UploadFile | None = File(default=None),
    jd_text: str | None = Form(default=None),
) -> dict[str, Any]:
    """Run all 6 open-source non-agentic ATS evaluators locally (zero LLM tokens)."""
    res_txt = await _read_input(resume_file, resume_text, "resume")
    jd_txt = await _read_input(jd_file, jd_text, "job description")
    intel, _ = extract_keyword_intelligence(res_txt, jd_txt, router=None)
    bundle = evaluate_all(res_txt, jd_txt, intel)
    return {
        "keyword_intel": intel.model_dump(),
        "evaluation": bundle.model_dump(),
    }


@app.post("/api/scrape-job")
def api_scrape_job(job_url: str = Form(...)) -> dict[str, Any]:
    """Fetch public job details (title, company, description) from a LinkedIn, Indeed, or Wuzzuf URL."""
    try:
        scraped = scrape_job_url(job_url)
        return scraped.model_dump()
    except JobScrapeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _build_optimize_payload(
    result: Any,
    scraped_info: dict[str, Any] | None,
    company_intel: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = result.model_dump()
    payload["scraped_job"] = scraped_info
    payload["company_intel"] = company_intel
    payload["download_urls"] = {
        fmt: f"/api/runs/{result.run_id}/download/{fmt}"
        for fmt in ("pdf", "docx", "md", "txt", "json", "zip")
    }
    # Embed small generated artifacts inline so downloads work reliably on stateless serverless hosts (Vercel /tmp)
    mime_map = {
        "pdf": ("application/pdf", f"DamnYourATS_{result.run_id}.pdf"),
        "docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", f"DamnYourATS_{result.run_id}.docx"),
        "md": ("text/markdown; charset=utf-8", f"DamnYourATS_{result.run_id}.md"),
        "txt": ("text/plain; charset=utf-8", f"DamnYourATS_{result.run_id}.txt"),
        "zip": ("application/zip", f"DamnYourATS_{result.run_id}_bundle.zip"),
    }
    embedded: dict[str, dict[str, str]] = {}
    for fmt, (mime, fname) in mime_map.items():
        fp_str = result.exported_files.get(fmt)
        if fp_str:
            fp = Path(fp_str)
            if fp.exists():
                embedded[fmt] = {
                    "filename": fname,
                    "mime": mime,
                    "b64": base64.b64encode(fp.read_bytes()).decode("ascii"),
                }
    payload["embedded_downloads"] = embedded
    return payload


def _run_optimize_pipeline(
    res_txt: str,
    jd_txt: str,
    job_url: str,
    company_name: str,
    market: str,
    max_rounds: int,
    preferred_provider: str,
    emit=None,
    on_company_intel=None,
) -> dict[str, Any]:
    def _progress(pct: int, step: str, msg: str) -> None:
        if emit is not None:
            emit({"type": "progress", "percent": pct, "step": step, "message": msg})

    _progress(6, "parse", "Reading resume and job description...")
    scraped_info: dict[str, Any] | None = None
    comp = company_name.strip()
    if job_url and job_url.strip():
        _progress(14, "parse", "Fetching job details from URL...")
        try:
            scraped = scrape_job_url(job_url.strip())
            scraped_info = scraped.model_dump()
            if not jd_txt.strip():
                jd_txt = scraped.description
            if not comp and scraped.company:
                comp = scraped.company
        except JobScrapeError as exc:
            if not jd_txt.strip():
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            scraped_info = {"url": job_url.strip(), "error": str(exc)}

    if not jd_txt.strip():
        raise HTTPException(
            status_code=400,
            detail="Please paste a job description, upload a JD file, or provide a valid job URL.",
        )

    company_intel: dict[str, Any] | None = None
    company_hidden_skills: list[str] = []
    company_headlines: list[str] = []
    company_tech_stack_summary = ""
    if comp:
        _progress(24, "company", f"Searching LinkedIn profiles & tech stack for {comp}...")
        try:
            cs = analyze_company_employees_and_hidden_jobs(
                company_name=comp,
                jd_text=jd_txt,
                resume_text=res_txt,
                job_title_override=(scraped_info or {}).get("title", ""),
                max_profiles=8,
                always_expand_skills=True,
                investigate_tech_stack=True,
            )
            company_intel = cs.model_dump()
            company_hidden_skills = [s.skill for s in cs.hidden_skills]
            company_headlines = [p.headline for p in cs.profiles if p.headline]
            company_tech_stack_summary = cs.tech_stack_summary
            _progress(
                38,
                "company",
                f"Found {cs.total_profiles_found} LinkedIn profile(s) & {len(cs.tech_stack_sources)} tech-stack source(s).",
            )
        except Exception as exc:
            company_intel = {"company": comp, "warnings": [str(exc)], "profiles": [], "hidden_skills": [], "hidden_jobs": []}
            _progress(38, "company", f"Company search warning: {str(exc)[:100]}")
        if on_company_intel is not None and company_intel is not None:
            on_company_intel(company_intel)
    else:
        _progress(38, "company", "No company name provided — skipped LinkedIn & tech-stack search.")

    rounds = max(1, min(3, int(max_rounds)))
    result = optimize_resume(
        resume_text=res_txt,
        jd_text=jd_txt,
        router=router,
        max_rounds=rounds,
        target_score=settings.ats_target_score,
        market=market.strip() or "MENA Tech",
        preferred_provider=preferred_provider.strip() or "auto",
        output_dir=None,
        company_hidden_skills=company_hidden_skills or None,
        company_headlines=company_headlines or None,
        company_tech_stack_summary=company_tech_stack_summary,
        progress_cb=_progress,
    )
    return _build_optimize_payload(result, scraped_info, company_intel)


@app.post("/api/optimize")
async def api_optimize(
    resume_file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    jd_file: UploadFile | None = File(default=None),
    jd_text: str | None = Form(default=None),
    job_url: str = Form(default=""),
    company_name: str = Form(default=""),
    market: str = Form(default="MENA Tech"),
    max_rounds: int = Form(default=2),
    preferred_provider: str = Form(default="auto"),
) -> dict[str, Any]:
    """Single unified flow: optional URL scrape + company LinkedIn search + ATS optimization + exports."""
    res_txt = await _read_input(resume_file, resume_text, "resume")
    jd_txt = ""
    if jd_file is not None and jd_file.filename:
        raw = await jd_file.read()
        if raw:
            jd_txt = extract_text_from_bytes(jd_file.filename, raw)
    if not jd_txt.strip() and jd_text and jd_text.strip():
        jd_txt = jd_text.strip()

    try:
        return _run_optimize_pipeline(
            res_txt=res_txt,
            jd_txt=jd_txt,
            job_url=job_url,
            company_name=company_name,
            market=market,
            max_rounds=max_rounds,
            preferred_provider=preferred_provider,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Optimization failed: {exc}") from exc


@app.post("/api/optimize-stream")
async def api_optimize_stream(
    resume_file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    jd_file: UploadFile | None = File(default=None),
    jd_text: str | None = Form(default=None),
    job_url: str = Form(default=""),
    company_name: str = Form(default=""),
    market: str = Form(default="MENA Tech"),
    max_rounds: int = Form(default=2),
    preferred_provider: str = Form(default="auto"),
) -> StreamingResponse:
    """Streaming NDJSON variant of /api/optimize that emits real stage progress and early company intel."""
    res_txt = await _read_input(resume_file, resume_text, "resume")
    jd_txt = ""
    if jd_file is not None and jd_file.filename:
        raw = await jd_file.read()
        if raw:
            jd_txt = extract_text_from_bytes(jd_file.filename, raw)
    if not jd_txt.strip() and jd_text and jd_text.strip():
        jd_txt = jd_text.strip()

    ev_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _worker() -> None:
        try:
            payload = _run_optimize_pipeline(
                res_txt=res_txt,
                jd_txt=jd_txt,
                job_url=job_url,
                company_name=company_name,
                market=market,
                max_rounds=max_rounds,
                preferred_provider=preferred_provider,
                emit=ev_q.put,
                on_company_intel=lambda ci: ev_q.put({"type": "company_intel", "data": ci}),
            )
            ev_q.put({"type": "result", "percent": 100, "data": payload})
        except HTTPException as exc:
            ev_q.put({"type": "error", "status": exc.status_code, "message": str(exc.detail)})
        except Exception as exc:
            ev_q.put({"type": "error", "status": 502, "message": f"Optimization failed: {exc}"})
        finally:
            ev_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _stream():
        while True:
            try:
                event = ev_q.get(timeout=3.0)
            except queue.Empty:
                yield json.dumps({"type": "heartbeat"}) + "\n"
                continue
            if event is None:
                break
            yield json.dumps(event) + "\n"

    return StreamingResponse(
        _stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/runs")
def api_runs() -> dict[str, Any]:
    """List all generated resume runs with comparative ATS scores and download URLs."""
    rows: list[dict[str, Any]] = []
    if OUTPUTS_DIR.exists():
        reports = sorted(
            OUTPUTS_DIR.glob("*/ats_report.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for rep_path in reports:
            try:
                data = json.loads(rep_path.read_text(encoding="utf-8"))
                run_id = data.get("run_id") or rep_path.parent.name
                before = data.get("before_eval", {})
                after = data.get("after_eval", {})
                intel = data.get("keyword_intel", {})
                struct = data.get("structured_resume", {})
                pdf_rt = data.get("pdf_roundtrip_verified", {})
                rows.append(
                    {
                        "run_id": run_id,
                        "candidate_name": struct.get("name", "Unknown"),
                        "role_title": intel.get("role_title", "Software Engineer"),
                        "domain": intel.get("domain", "Tech"),
                        "before_overall": before.get("overall_ats_score", 0.0),
                        "after_overall": after.get("overall_ats_score", 0.0),
                        "explicit_cov": after.get("explicit_keyword_coverage", 0.0),
                        "hidden_cov": after.get("hidden_keyword_coverage", 0.0),
                        "readability_pass": bool(after.get("readability", {}).get("human_readable_pass", False)),
                        "coherence_score": after.get("readability", {}).get("coherence_score_100", 0.0),
                        "pdf_ok": bool(pdf_rt.get("ok", False)),
                        "export_fidelity_pct": pdf_rt.get("export_fidelity_pct", pdf_rt.get("preservation_pct", 0.0)),
                        "updated_at": rep_path.stat().st_mtime,
                        "download_urls": {
                            fmt: f"/api/runs/{run_id}/download/{fmt}"
                            for fmt in ("pdf", "docx", "md", "txt", "json", "zip")
                        },
                    }
                )
            except Exception:
                continue

    bench_path = OUTPUTS_DIR / "benchmark_summary.json"
    bench_summary = None
    if bench_path.exists():
        try:
            bench_summary = json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception:
            bench_summary = None

    return {"runs": rows, "benchmark_summary": bench_summary}


@app.get("/api/runs/{run_id}/download/{fmt}")
def download_run_artifact(run_id: str, fmt: str) -> FileResponse:
    if not re.match(r"^[A-Za-z0-9_-]{3,60}$", run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    allowed = {
        "docx": ("optimized_resume.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        "pdf": ("optimized_resume.pdf", "application/pdf"),
        "md": ("optimized_resume.md", "text/markdown; charset=utf-8"),
        "txt": ("optimized_resume.txt", "text/plain; charset=utf-8"),
        "json": ("ats_report.json", "application/json"),
        "zip": ("resume_bundle.zip", "application/zip"),
    }
    if fmt not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported format '{fmt}'")
    fname, media = allowed[fmt]
    run_dir = OUTPUTS_DIR / run_id
    path = run_dir / fname
    if fmt == "zip" and not path.exists() and (run_dir / "ats_report.json").exists():
        create_run_zip(run_dir)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path=str(path), media_type=media, filename=f"{run_id}_{fname}")


@app.get("/api/health/providers")
def api_health_providers() -> dict[str, Any]:
    return health_monitor.get_latest_status()


@app.get("/api/health/history")
def api_health_history(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    return {"history": health_monitor.get_history(limit=limit)}


@app.post("/api/health/run-now")
def api_health_run_now(probe_inference: bool = Query(default=False)) -> dict[str, Any]:
    record = health_monitor.run_check(probe_inference=probe_inference)
    return {"schedule": health_monitor.get_schedule_status(), "result": record}


@app.post("/api/health/schedule")
def api_health_schedule(body: ScheduleUpdateRequest) -> dict[str, Any]:
    status = health_monitor.reschedule(interval_minutes=body.interval_minutes, paused=body.paused)
    return {"schedule": status}
