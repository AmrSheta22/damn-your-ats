"""Concurrent multi-provider API health monitor with APScheduler background checks."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler

from furats.config import DATA_DIR, PROVIDER_PRIORITY, Settings, mask_secret
from furats.llm.providers import ProviderCallError, classify_error, is_chat_model
from furats.llm.router import LLMRouter
from furats.models import ProviderHealthEntry


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pick_newest_models(provider: str, models: list[str], limit: int = 5) -> list[str]:
    chat_models = [m for m in models if is_chat_model(m)]
    if not chat_models:
        return []
    if provider == "gemini":
        preferred = [m for m in chat_models if any(k in m for k in ("gemini-4", "gemini-3.8", "gemini-3.7", "gemini-3.6", "gemini-3.5", "gemini-flash-latest"))]
        return (preferred or chat_models)[:limit]
    if provider == "groq":
        preferred = [m for m in chat_models if any(k in m.lower() for k in ("qwen3.8", "gpt-oss-120b", "gpt-oss-20b", "llama"))]
        return (preferred or chat_models)[:limit]
    if provider == "openrouter":
        free_models = [m for m in chat_models if m.endswith(":free")]
        return (free_models or chat_models)[:limit]
    if provider == "siliconflow":
        top = [m for m in chat_models if any(k in m.lower() for k in ("deepseek-v4", "qwen3.8", "glm-5.3", "kimi-k3"))]
        return (top or chat_models)[:limit]
    if provider == "cohere":
        top = [m for m in chat_models if "command-a" in m.lower()]
        return (top or chat_models)[:limit]
    return chat_models[:limit]


class APIHealthMonitor:
    """Checks all 8 LLM providers on demand or on an APScheduler recurring interval."""

    def __init__(
        self,
        settings: Settings,
        router: LLMRouter,
        history_path: Path | None = None,
        interval_minutes: int | None = None,
    ) -> None:
        self.settings = settings
        self.router = router
        self.history_path = history_path or (DATA_DIR / "health_history.jsonl")
        self.interval_minutes = interval_minutes or settings.health_check_interval_minutes
        self._lock = threading.RLock()
        self._scheduler = BackgroundScheduler(timezone="UTC")
        self._job_id = "furats_api_health_check"
        self._latest: dict[str, Any] = self._load_latest()
        self._total_runs = self._count_history_lines()
        self._probe_inference_default = False

    def _count_history_lines(self) -> int:
        if not self.history_path.exists():
            return 0
        try:
            with self.history_path.open("r", encoding="utf-8") as fh:
                return sum(1 for _ in fh)
        except Exception:
            return 0

    def _load_latest(self) -> dict[str, Any]:
        if not self.history_path.exists():
            return {}
        try:
            lines = [ln.strip() for ln in self.history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return json.loads(lines[-1])
        except Exception:
            pass
        return {}

    def _probe_single(self, name: str, probe_inference: bool) -> ProviderHealthEntry:
        provider = self.router.providers[name]
        key = self.settings.get_api_key(name)
        checked_at = _utc_now_iso()
        masked = mask_secret(key)

        if not provider.is_configured():
            return ProviderHealthEntry(
                provider=name,
                configured=False,
                status="unconfigured",
                masked_key="",
                checked_at=checked_at,
                error_message="API key not set in .env",
            )

        t0 = time.perf_counter()
        ok, models, status_code, err = provider.list_models(timeout=12.0)
        latency = int((time.perf_counter() - t0) * 1000)

        if not ok:
            kind, sc, _ra = classify_error(RuntimeError(err), http_status=status_code)
            self.router.rate_limiter.record_failure(name, kind, err or f"HTTP {status_code}")
            return ProviderHealthEntry(
                provider=name,
                configured=True,
                status=kind,  # type: ignore[arg-type]
                catalog_ok=False,
                inference_ok=None,
                active_model="",
                available_models_count=0,
                newest_models=[],
                latency_ms=latency,
                http_status=sc or status_code,
                error_message=err[:220],
                masked_key=masked,
                checked_at=checked_at,
            )

        newest = _pick_newest_models(name, models)
        resolved = provider.resolve_models()
        active_model = resolved[0] if resolved else (newest[0] if newest else "")

        if not probe_inference:
            # Do not wipe an existing balance_error/quota_limited state just from a catalog GET
            snap = self.router.rate_limiter.get_snapshot(name)
            st = snap["status"] if snap["status"] in {"healthy", "balance_error", "quota_limited"} else "healthy"
            return ProviderHealthEntry(
                provider=name,
                configured=True,
                status=st,  # type: ignore[arg-type]
                catalog_ok=True,
                inference_ok=None,
                active_model=active_model,
                available_models_count=len(models),
                newest_models=newest,
                latency_ms=latency,
                http_status=200,
                error_message="" if st == "healthy" else snap.get("last_error", ""),
                masked_key=masked,
                checked_at=checked_at,
            )

        # Tier 2: tiny inference ping (respecting rate limits)
        allowed, reason = self.router.rate_limiter.can_call(name)
        if not allowed and "auth_error" not in reason:
            snap = self.router.rate_limiter.get_snapshot(name)
            st = snap["status"] if snap["status"] in {"balance_error", "quota_limited", "auth_error"} else "quota_limited"
            return ProviderHealthEntry(
                provider=name,
                configured=True,
                status=st,  # type: ignore[arg-type]
                catalog_ok=True,
                inference_ok=False,
                active_model=active_model,
                available_models_count=len(models),
                newest_models=newest,
                latency_ms=latency,
                http_status=200,
                error_message=f"Inference skipped ({reason})",
                masked_key=masked,
                checked_at=checked_at,
            )

        # Try up to 3 candidate models on multi-model hosts (e.g. groq/openrouter)
        max_try = 3 if name in {"groq", "openrouter"} else 2
        last_err = ""
        last_kind = "error"
        last_status: int | None = None
        tried = 0
        quota_hits = 0
        last_retry_after: float | None = None
        for cand_model in resolved[:max_try]:
            tried += 1
            self.router.rate_limiter.record_attempt(name)
            try:
                resp = provider.generate(
                    system_prompt="Reply with only OK.",
                    user_prompt="Ping",
                    model=cand_model,
                    json_schema=None,
                    max_tokens=12,
                    timeout=20.0,
                )
                self.router.rate_limiter.record_success(name, model=cand_model)
                return ProviderHealthEntry(
                    provider=name,
                    configured=True,
                    status="healthy",
                    catalog_ok=True,
                    inference_ok=True,
                    active_model=cand_model,
                    available_models_count=len(models),
                    newest_models=newest,
                    latency_ms=resp.latency_ms,
                    http_status=200,
                    error_message="",
                    masked_key=masked,
                    checked_at=checked_at,
                )
            except ProviderCallError as exc:
                last_kind = exc.kind
                last_err = exc.message
                last_status = exc.http_status
                last_retry_after = exc.retry_after
                if exc.kind in {"auth_error", "balance_error"}:
                    self.router.rate_limiter.record_failure(name, exc.kind, exc.message, retry_after=exc.retry_after)
                    break
                if exc.kind == "quota_limited" and name in {"groq", "openrouter"}:
                    quota_hits += 1
                    self.router.rate_limiter.record_model_rate_limit(name, cand_model, exc.message, retry_after=exc.retry_after)
                    continue
                self.router.rate_limiter.record_failure(name, exc.kind, exc.message, retry_after=exc.retry_after)
                if exc.kind == "quota_limited":
                    break
            except Exception as exc:
                last_kind = "error"
                last_err = str(exc)[:220]
                self.router.rate_limiter.record_failure(name, "error", last_err)

        if tried > 0 and quota_hits == tried and name in {"groq", "openrouter"}:
            self.router.rate_limiter.record_failure(name, "quota_limited", last_err, retry_after=last_retry_after)

        return ProviderHealthEntry(
            provider=name,
            configured=True,
            status=last_kind,  # type: ignore[arg-type]
            catalog_ok=True,
            inference_ok=False,
            active_model=active_model,
            available_models_count=len(models),
            newest_models=newest,
            latency_ms=latency,
            http_status=last_status,
            error_message=last_err[:220],
            masked_key=masked,
            checked_at=checked_at,
        )

    def run_check(self, probe_inference: bool | None = None) -> dict[str, Any]:
        """Run concurrent health checks across all providers and persist to JSONL."""
        do_inf = self._probe_inference_default if probe_inference is None else probe_inference
        entries: dict[str, ProviderHealthEntry] = {}
        with ThreadPoolExecutor(max_workers=min(8, len(PROVIDER_PRIORITY))) as pool:
            futs = {pool.submit(self._probe_single, name, do_inf): name for name in PROVIDER_PRIORITY}
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    entries[name] = fut.result()
                except Exception as exc:
                    entries[name] = ProviderHealthEntry(
                        provider=name,
                        configured=self.router.providers[name].is_configured(),
                        status="error",
                        error_message=str(exc)[:220],
                        checked_at=_utc_now_iso(),
                    )

        ordered = [entries[n].model_dump() for n in PROVIDER_PRIORITY if n in entries]
        healthy_count = sum(1 for e in ordered if e["status"] == "healthy")
        record = {
            "checked_at": _utc_now_iso(),
            "probe_inference": do_inf,
            "healthy_count": healthy_count,
            "total_providers": len(ordered),
            "providers": ordered,
        }

        with self._lock:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            self._latest = record
            self._total_runs += 1
        return record

    def start(self, probe_inference: bool = False) -> None:
        self._probe_inference_default = probe_inference
        if not self._scheduler.running:
            self._scheduler.add_job(
                func=self.run_check,
                trigger="interval",
                minutes=max(1, self.interval_minutes),
                id=self._job_id,
                replace_existing=True,
                kwargs={"probe_inference": probe_inference},
            )
            self._scheduler.start()

    def stop(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)

    def reschedule(self, interval_minutes: int | None = None, paused: bool | None = None) -> dict[str, Any]:
        if interval_minutes is not None:
            self.interval_minutes = max(1, int(interval_minutes))
            if self._scheduler.running:
                self._scheduler.reschedule_job(
                    self._job_id,
                    trigger="interval",
                    minutes=self.interval_minutes,
                )
        if paused is True and self._scheduler.running:
            self._scheduler.pause_job(self._job_id)
        elif paused is False and self._scheduler.running:
            self._scheduler.resume_job(self._job_id)
        return self.get_schedule_status()

    def get_schedule_status(self) -> dict[str, Any]:
        job = self._scheduler.get_job(self._job_id) if self._scheduler.running else None
        next_run = job.next_run_time.isoformat() if (job and job.next_run_time) else None
        return {
            "running": self._scheduler.running,
            "paused": bool(job is not None and job.next_run_time is None),
            "interval_minutes": self.interval_minutes,
            "next_run_time": next_run,
            "total_runs": self._total_runs,
        }

    def get_latest_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schedule": self.get_schedule_status(),
                "latest": self._latest,
                "rate_limits": {
                    p: self.router.rate_limiter.get_snapshot(p) for p in PROVIDER_PRIORITY
                },
            }

    def get_history(self, limit: int = 25) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        lines = [ln.strip() for ln in self.history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        selected = lines[-max(1, limit) :]
        out: list[dict[str, Any]] = []
        for ln in reversed(selected):
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        return out
