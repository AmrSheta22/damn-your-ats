"""CLI entry point for f_ur_ats."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import uvicorn

from furats.ats.evaluators import evaluate_all
from furats.benchmark import run_sample_benchmark
from furats.config import EXAMPLES_DIR, OUTPUTS_DIR, get_settings
from furats.llm.router import LLMRouter
from furats.parsers import extract_text_from_file
from furats.pipeline.keyword_intel import extract_keyword_intelligence
from furats.pipeline.optimizer import optimize_resume
from furats.scheduler.health_monitor import APIHealthMonitor


def _print_eval_table(before_eval, after_eval=None) -> None:
    if after_eval is None:
        print(f"\n{'ATS Library / Engine':<32} {'Raw':>10} {'ATS/100':>10} {'Status':>8}")
        print("-" * 64)
        for e in before_eval.engines:
            print(f"{e.library:<32} {e.raw_score:>10.2f} {e.ats_score_100:>10.1f} {'PASS' if e.passed else 'LOW':>8}")
        print("-" * 64)
        print(f"{'Overall ATS Score':<32} {'-':>10} {before_eval.overall_ats_score:>10.1f}")
        print(f"{'Explicit Keyword Coverage':<32} {'-':>10} {before_eval.explicit_keyword_coverage:>9.1f}%")
        print(f"{'Hidden Keyword Coverage':<32} {'-':>10} {before_eval.hidden_keyword_coverage:>9.1f}%")
        print(f"{'Readability / Coherence':<32} {'-':>10} {before_eval.readability.coherence_score_100:>10.1f} {'PASS' if before_eval.readability.human_readable_pass else 'WARN':>8}")
        return

    print(f"\n{'ATS Library / Engine':<30} {'Before':>9} {'After':>9} {'Delta':>9} {'Raw(After)':>12} {'Pass':>6}")
    print("-" * 80)
    after_map = {e.engine_id: e for e in after_eval.engines}
    for eb in before_eval.engines:
        ea = after_map.get(eb.engine_id, eb)
        delta = ea.ats_score_100 - eb.ats_score_100
        print(
            f"{eb.library:<30} {eb.ats_score_100:>9.1f} {ea.ats_score_100:>9.1f} "
            f"{delta:>+9.1f} {ea.raw_score:>12.2f} {'PASS' if ea.passed else 'LOW':>6}"
        )
    print("-" * 80)
    print(
        f"{'Structural Rubric':<30} {before_eval.structural_rubric['score_100']:>9.1f} "
        f"{after_eval.structural_rubric['score_100']:>9.1f} "
        f"{after_eval.structural_rubric['score_100'] - before_eval.structural_rubric['score_100']:>+9.1f}"
    )
    print(
        f"{'Explicit Keyword Coverage %':<30} {before_eval.explicit_keyword_coverage:>9.1f} "
        f"{after_eval.explicit_keyword_coverage:>9.1f} "
        f"{after_eval.explicit_keyword_coverage - before_eval.explicit_keyword_coverage:>+9.1f}"
    )
    print(
        f"{'Hidden Keyword Coverage %':<30} {before_eval.hidden_keyword_coverage:>9.1f} "
        f"{after_eval.hidden_keyword_coverage:>9.1f} "
        f"{after_eval.hidden_keyword_coverage - before_eval.hidden_keyword_coverage:>+9.1f}"
    )
    print(
        f"{'OVERALL ATS SCORE':<30} {before_eval.overall_ats_score:>9.1f} "
        f"{after_eval.overall_ats_score:>9.1f} "
        f"{after_eval.overall_ats_score - before_eval.overall_ats_score:>+9.1f}"
    )
    print(
        f"{'Human Readability / Coherence':<30} {before_eval.readability.coherence_score_100:>9.1f} "
        f"{after_eval.readability.coherence_score_100:>9.1f} "
        f"{'PASS' if after_eval.readability.human_readable_pass else 'WARN':>18}"
    )


def _cmd_check_apis(args: argparse.Namespace) -> int:
    settings = get_settings()
    router = LLMRouter(settings)
    monitor = APIHealthMonitor(settings, router)
    record = monitor.run_check(probe_inference=bool(args.inference))
    if args.json:
        print(json.dumps(record, indent=2))
        return 0
    print(f"\nAPI Health Check @ {record['checked_at']} (inference_probe={record['probe_inference']})")
    print(f"Healthy: {record['healthy_count']}/{record['total_providers']}\n")
    print(f"{'Provider':<14} {'Status':<15} {'Cat':<5} {'Inf':<5} {'Latency':>8}  {'Model / Error'}")
    print("-" * 92)
    for p in record["providers"]:
        cat = "OK" if p["catalog_ok"] else "FAIL"
        inf = "-" if p["inference_ok"] is None else ("OK" if p["inference_ok"] else "FAIL")
        info = p["active_model"] if p["status"] == "healthy" else (p["error_message"] or p["status"])
        print(f"{p['provider']:<14} {p['status']:<15} {cat:<5} {inf:<5} {p['latency_ms']:>6}ms  {info[:45]}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    res_txt = extract_text_from_file(args.resume)
    jd_txt = extract_text_from_file(args.jd)
    intel, _ = extract_keyword_intelligence(res_txt, jd_txt, router=None)
    bundle = evaluate_all(res_txt, jd_txt, intel)
    _print_eval_table(bundle)
    if bundle.readability.warnings:
        print("\nReadability warnings:")
        for w in bundle.readability.warnings:
            print(f"  - {w}")
    return 0


def _run_optimization(resume_path: Path, jd_path: Path, out_dir: Path, rounds: int, provider: str, market: str) -> int:
    settings = get_settings()
    router = LLMRouter(settings)
    res_txt = extract_text_from_file(resume_path)
    jd_txt = extract_text_from_file(jd_path)
    print(f"Loaded resume: {resume_path} ({len(res_txt)} chars)")
    print(f"Loaded JD:     {jd_path} ({len(jd_txt)} chars)")

    result = optimize_resume(
        resume_text=res_txt,
        jd_text=jd_txt,
        router=router,
        max_rounds=rounds,
        target_score=settings.ats_target_score,
        market=market,
        preferred_provider=provider,
        output_dir=out_dir,
        run_id=out_dir.name,
    )

    print(f"\nKeyword Intelligence via: {result.keyword_intel.provider_used} / {result.keyword_intel.model_used}")
    print(f"Explicit JD keywords ({len(result.keyword_intel.explicit_keywords)}): " +
          ", ".join(k.term for k in result.keyword_intel.explicit_keywords))
    print(f"Hidden/Implicit keywords ({len(result.keyword_intel.hidden_keywords)}): " +
          ", ".join(k.term for k in result.keyword_intel.hidden_keywords))

    _print_eval_table(result.before_eval, result.after_eval)

    print(f"\nRounds executed: {result.rounds_executed}")
    print(
        f"Readability stats: Flesch={result.after_eval.readability.flesch_reading_ease}, "
        f"Words={result.after_eval.readability.word_count}, "
        f"MaxKeywordDensity={result.after_eval.readability.max_keyword_density_pct}%, "
        f"MaxRepeats={result.after_eval.readability.max_term_repeats} ('{result.after_eval.readability.max_repeated_term}'), "
        f"InvisibleChars={result.after_eval.readability.invisible_chars_found}"
    )
    if result.after_eval.readability.warnings:
        print("Readability warnings:")
        for w in result.after_eval.readability.warnings:
            print(f"  - {w}")

    print(f"\nProject Adaptations ({len(result.project_adaptations)}):")
    for pa in result.project_adaptations:
        print(f"  * {pa.project_name}: integrated [{', '.join(pa.integrated_keywords[:8])}]")

    print("\nPDF Round-Trip Check:", json.dumps(result.pdf_roundtrip_verified))
    print("\nExported Artifacts:")
    for fmt, path in result.exported_files.items():
        print(f"  [{fmt.upper()}] {path}")
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    out_dir = Path(args.out) if args.out else (OUTPUTS_DIR / "run_cli")
    return _run_optimization(
        Path(args.resume), Path(args.jd), out_dir, args.rounds, args.provider, args.market
    )


def _cmd_demo(args: argparse.Namespace) -> int:
    resume_path = EXAMPLES_DIR / "sample_resume.pdf"
    if not resume_path.exists():
        resume_path = EXAMPLES_DIR / "sample_resume.md"
    jd_path = EXAMPLES_DIR / "sample_jd.txt"
    out_dir = OUTPUTS_DIR / "demo"
    return _run_optimization(
        resume_path, jd_path, out_dir, args.rounds, args.provider, args.market
    )


def _cmd_benchmark(args: argparse.Namespace) -> int:
    settings = get_settings()
    router = LLMRouter(settings)
    slugs = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    print(f"Running multi-resume benchmark (slugs={slugs or 'ALL'}, rounds={args.rounds}, provider={args.provider})...")
    summary = run_sample_benchmark(
        router=router,
        settings=settings,
        slugs=slugs,
        rounds=args.rounds,
        preferred_provider=args.provider,
    )
    print(f"\n{'Sample':<22} {'In':<5} {'Before':>7} {'After':>7} {'Exp%':>6} {'Hid%':>6} {'Read':>5} {'PDF%':>6} {'DOCX%':>6}")
    print("-" * 82)
    for r in summary["cases"]:
        print(
            f"{r['slug']:<22} {r['input_format'].upper():<5} {r['before_overall']:>7.1f} {r['after_overall']:>7.1f} "
            f"{r['explicit_cov']:>5.1f}% {r['hidden_cov']:>5.1f}% {'PASS' if r['readability_pass'] else 'WARN':>5} "
            f"{r['pdf_fidelity_pct']:>5.1f}% {r['docx_fidelity_pct']:>5.1f}%"
        )
    ag = summary["aggregates"]
    print("-" * 82)
    print(
        f"{'AVERAGE':<22} {'-':<5} {ag['avg_before_overall']:>7.1f} {ag['avg_after_overall']:>7.1f} "
        f"{ag['avg_explicit_cov']:>5.1f}% {ag['avg_hidden_cov']:>5.1f}% {ag['readability_pass_count']}/{ag['total_cases']:>3} "
        f"{ag['avg_pdf_fidelity']:>5.1f}% {ag['avg_docx_fidelity']:>5.1f}%"
    )
    print(f"\nSaved: {OUTPUTS_DIR / 'benchmark_summary.md'}")
    print(f"Saved: {OUTPUTS_DIR / 'benchmark_summary.json'}")
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    settings = get_settings()
    router = LLMRouter(settings)
    monitor = APIHealthMonitor(settings, router, interval_minutes=args.interval_minutes)
    monitor.start(probe_inference=bool(args.inference))
    print(f"Scheduler started (every {args.interval_minutes} min, inference={args.inference}). Running initial check...")
    monitor.run_check(probe_inference=bool(args.inference))
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(2)
    except KeyboardInterrupt:
        monitor.stop()
        print("Scheduler stopped.")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run("furats.api.app:app", host=args.host, port=args.port, reload=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="furats", description="f_ur_ats Tech ATS Resume Optimizer")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check-apis", help="Probe configured LLM providers and record health")
    p_check.add_argument("--inference", action="store_true", help="Also send a tiny ping completion")
    p_check.add_argument("--json", action="store_true", help="Print JSON output")
    p_check.set_defaults(func=_cmd_check_apis)

    p_eval = sub.add_parser("evaluate", help="Evaluate resume vs JD across all 6 local ATS libraries")
    p_eval.add_argument("--resume", required=True)
    p_eval.add_argument("--jd", required=True)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_opt = sub.add_parser("optimize", help="Optimize a resume coherently against a JD")
    p_opt.add_argument("--resume", required=True)
    p_opt.add_argument("--jd", required=True)
    p_opt.add_argument("--out", default="")
    p_opt.add_argument("--rounds", type=int, default=2)
    p_opt.add_argument("--provider", default="auto")
    p_opt.add_argument("--market", default="MENA Tech")
    p_opt.set_defaults(func=_cmd_optimize)

    p_demo = sub.add_parser("demo", help="Run end-to-end demo on sample tech resume + FinTech JD")
    p_demo.add_argument("--rounds", type=int, default=2)
    p_demo.add_argument("--provider", default="auto")
    p_demo.add_argument("--market", default="MENA Tech")
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("benchmark", help="Generate and benchmark all 4 sample tech resumes")
    p_bench.add_argument("--only", default="", help="Comma-separated sample slugs")
    p_bench.add_argument("--rounds", type=int, default=2)
    p_bench.add_argument("--provider", default="auto")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_sched = sub.add_parser("schedule", help="Run recurring foreground API health check scheduler")
    p_sched.add_argument("--interval-minutes", type=int, default=30)
    p_sched.add_argument("--inference", action="store_true")
    p_sched.set_defaults(func=_cmd_schedule)

    p_srv = sub.add_parser("serve", help="Start FastAPI server + Web UI + APScheduler monitor")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
