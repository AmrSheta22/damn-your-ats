"""Multi-provider failover router with per-model 429 cooldowns, JSON repair, and trace logging."""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from furats.config import PROVIDER_PRIORITY, Settings
from furats.llm.providers import BaseLLMProvider, ProviderCallError, build_providers
from furats.llm.rate_limiter import ProviderRateLimiter
from furats.models import ProviderAttempt

T = TypeVar("T", bound=BaseModel)

MULTI_MODEL_QUOTA_HOSTS: frozenset[str] = frozenset({"groq", "openrouter", "gemini"})


def extract_json_object(raw_text: str) -> str:
    """Strip reasoning tags, code fences, and extract the outermost JSON object."""
    text = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S | re.I).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I)
    if fence:
        text = fence.group(1).strip()

    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object opening brace found in model output.")

    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return text[start:]


def parse_and_validate_json(raw_text: str, schema_model: type[T]) -> T:
    """Parse JSON with light trailing-comma repair and validate against a Pydantic model."""
    candidate = extract_json_object(raw_text)
    attempts = [
        candidate,
        re.sub(r",\s*([}\]])", r"\1", candidate),
    ]
    last_err: Exception | None = None
    for text in attempts:
        try:
            obj = json.loads(text)
            return schema_model.model_validate(obj)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_err = exc
    raise ValueError(f"JSON validation failed: {last_err}") from last_err


class LLMRouter:
    """Routes structured generation calls across all healthy providers & sibling models."""

    def __init__(
        self,
        settings: Settings,
        providers: dict[str, BaseLLMProvider] | None = None,
        rate_limiter: ProviderRateLimiter | None = None,
    ) -> None:
        self.settings = settings
        self.providers = providers if providers is not None else build_providers(settings)
        self.rate_limiter = rate_limiter or ProviderRateLimiter(settings)

    def _ordered_providers(self, preferred_provider: str | None = None) -> list[str]:
        order = list(PROVIDER_PRIORITY)
        if preferred_provider and preferred_provider in self.providers and preferred_provider != "auto":
            order = [preferred_provider] + [p for p in order if p != preferred_provider]
        return order

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
        stage: str = "generation",
        preferred_provider: str | None = None,
        max_tokens: int = 4096,
        max_models_per_provider: int = 3,
        validator: Any = None,
    ) -> tuple[T, str, str, list[ProviderAttempt]]:
        """Generate and validate structured JSON with per-model & cross-provider failover."""
        schema_dict: dict[str, Any] = schema_model.model_json_schema()
        schema_hint = json.dumps(schema_dict, indent=2)
        enriched_user_prompt = (
            f"{user_prompt}\n\n"
            f"STRICT JSON SCHEMA TO MATCH:\n```json\n{schema_hint}\n```"
        )

        trace: list[ProviderAttempt] = []
        for pname in self._ordered_providers(preferred_provider):
            provider = self.providers.get(pname)
            if provider is None or not provider.is_configured():
                continue

            allowed, reason = self.rate_limiter.can_call(pname)
            if not allowed:
                trace.append(
                    ProviderAttempt(
                        provider=pname,
                        model="-",
                        stage=stage,
                        success=False,
                        latency_ms=0,
                        error=f"skipped ({reason})",
                    )
                )
                continue

            is_serverless = bool(os.getenv("VERCEL"))
            eff_max_models = min(max_models_per_provider, 2) if is_serverless else max_models_per_provider
            if is_serverless:
                call_timeout = 75.0 if pname == "azure_foundry" else 40.0
            else:
                call_timeout = 90.0 if pname == "azure_foundry" else 75.0
            models = provider.resolve_models()[:eff_max_models]
            tried_count = 0
            quota_hits = 0
            last_quota_msg = ""
            last_retry_after: float | None = None

            for model_id in models:
                m_allowed, m_reason = self.rate_limiter.can_call_model(pname, model_id)
                if not m_allowed:
                    trace.append(
                        ProviderAttempt(
                            provider=pname,
                            model=model_id,
                            stage=stage,
                            success=False,
                            latency_ms=0,
                            error=f"skipped ({m_reason})",
                        )
                    )
                    continue

                tried_count += 1
                self.rate_limiter.record_attempt(pname)
                try:
                    resp = provider.generate(
                        system_prompt=system_prompt,
                        user_prompt=enriched_user_prompt,
                        model=model_id,
                        json_schema=schema_dict,
                        max_tokens=max_tokens,
                        timeout=call_timeout,
                    )
                    if not resp.text.strip():
                        raise ValueError("Empty response text returned by model.")
                    parsed = parse_and_validate_json(resp.text, schema_model)
                    if validator is not None:
                        ok, reason = validator(parsed)
                        if not ok:
                            raise ValueError(f"Completeness check failed: {reason}")
                    self.rate_limiter.record_success(pname, model=model_id)
                    trace.append(
                        ProviderAttempt(
                            provider=pname,
                            model=model_id,
                            stage=stage,
                            success=True,
                            latency_ms=resp.latency_ms,
                        )
                    )
                    return (parsed, pname, model_id, trace)
                except ProviderCallError as exc:
                    trace.append(
                        ProviderAttempt(
                            provider=pname,
                            model=model_id,
                            stage=stage,
                            success=False,
                            latency_ms=0,
                            error=f"[{exc.kind}] {exc.message[:180]}",
                        )
                    )
                    if exc.kind in {"auth_error", "balance_error"}:
                        self.rate_limiter.record_failure(
                            pname, exc.kind, exc.message, retry_after=exc.retry_after
                        )
                        break
                    if exc.kind == "quota_limited":
                        quota_hits += 1
                        last_quota_msg = exc.message
                        last_retry_after = exc.retry_after
                        if pname in MULTI_MODEL_QUOTA_HOSTS:
                            self.rate_limiter.record_model_rate_limit(
                                pname, model_id, exc.message, retry_after=exc.retry_after
                            )
                            continue
                        self.rate_limiter.record_failure(
                            pname, exc.kind, exc.message, retry_after=exc.retry_after
                        )
                        break
                except Exception as exc:
                    trace.append(
                        ProviderAttempt(
                            provider=pname,
                            model=model_id,
                            stage=stage,
                            success=False,
                            latency_ms=0,
                            error=f"[parse_or_runtime] {str(exc)[:180]}",
                        )
                    )

            # Only trip provider-wide quota breaker if EVERY attempted sibling model hit 429
            if tried_count > 0 and quota_hits == tried_count and pname in MULTI_MODEL_QUOTA_HOSTS:
                self.rate_limiter.record_failure(
                    pname, "quota_limited", last_quota_msg, retry_after=last_retry_after
                )

        summary = "; ".join(f"{t.provider}/{t.model}: {t.error}" for t in trace)
        raise RuntimeError(f"All LLM providers failed for stage '{stage}'. Trace: {summary}")
