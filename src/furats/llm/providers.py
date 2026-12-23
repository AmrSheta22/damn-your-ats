"""Provider adapters for Gemini (Interactions API), OpenAI-compatible hosts, and Cohere v2."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import cohere
import httpx
from google import genai
from openai import OpenAI

from furats.config import PROVIDER_SPECS, ProviderSpec, Settings


class ProviderCallError(RuntimeError):
    """Classified error raised by an LLM provider adapter."""

    def __init__(
        self,
        provider: str,
        kind: str,  # auth_error | balance_error | quota_limited | error
        message: str,
        http_status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.kind = kind
        self.message = message
        self.http_status = http_status
        self.retry_after = retry_after


def classify_error(exc: Exception, http_status: int | None = None) -> tuple[str, int | None, float | None]:
    """Classify HTTP/SDK exceptions into circuit-breaker categories."""
    status = http_status
    if status is None:
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if not isinstance(status, int):
            resp = getattr(exc, "response", None)
            if resp is not None:
                sc = getattr(resp, "status_code", None)
                if isinstance(sc, int):
                    status = sc

    msg = str(exc).lower()
    retry_after: float | None = None
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        ra = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
        if ra:
            try:
                retry_after = float(ra)
            except ValueError:
                pass

    if status in (401, 403) or (
        status == 400 and ("api key not valid" in msg or "invalid api key" in msg or "api_key_invalid" in msg)
    ):
        return ("auth_error", status, retry_after)
    if "api key not valid" in msg or "invalid api key" in msg or "api_key_invalid" in msg:
        return ("auth_error", status or 401, retry_after)
    if status == 402 or "insufficient balance" in msg or "insufficient_quota" in msg or "credit" in msg and "balance" in msg:
        return ("balance_error", status or 402, retry_after)
    if status == 429 or "rate limit" in msg or "resource_exhausted" in msg or "too many requests" in msg:
        return ("quota_limited", status or 429, retry_after)
    return ("error", status, retry_after)


def _strip_reasoning_and_fences(text: str) -> str:
    # Remove <think>...</think> reasoning blocks if a reasoning model emits them
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.I)
    if fence:
        return fence.group(1).strip()
    return cleaned


@dataclass
class GenerationResponse:
    text: str
    provider: str
    model: str
    latency_ms: int


NON_CHAT_MODEL_TOKENS: tuple[str, ...] = (
    "whisper",
    "orpheus",
    "prompt-guard",
    "safeguard",
    "tts",
    "image",
    "transcribe",
    "embed",
    "bge",
    "rerank",
)


def is_chat_model(model_id: str) -> bool:
    low = (model_id or "").lower()
    return bool(low) and not any(tok in low for tok in NON_CHAT_MODEL_TOKENS)


class BaseLLMProvider:
    def __init__(self, spec: ProviderSpec, api_key: str) -> None:
        self.spec = spec
        self.name = spec.name
        self.api_key = api_key
        self._cached_models: list[str] = []

    def is_configured(self) -> bool:
        return bool(self.api_key.strip())

    def list_models(self, timeout: float = 12.0) -> tuple[bool, list[str], int | None, str]:
        """Fetch live model catalog with zero token cost."""
        raise NotImplementedError

    def resolve_models(self) -> list[str]:
        """Prefer live-discovered newest chat models intersected with defaults."""
        defaults = [m for m in self.spec.default_models if is_chat_model(m)]
        if not self._cached_models:
            return defaults
        live_set = {m for m in self._cached_models if is_chat_model(m)}
        ordered = [m for m in defaults if m in live_set]
        if self.name == "openrouter":
            free_live = [m for m in self._cached_models if m.endswith(":free") and is_chat_model(m)]
            for fm in free_live:
                if fm not in ordered:
                    ordered.append(fm)
        elif self.name == "gemini":
            normalized = [m.split("/", 1)[-1] for m in self._cached_models]
            norm_set = {nm for nm in normalized if is_chat_model(nm)}
            ordered = [m for m in defaults if m in norm_set]
            for nm in normalized:
                if ("flash" in nm or "hydrogen" in nm) and nm not in ordered and is_chat_model(nm):
                    ordered.append(nm)
        return ordered or defaults

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        timeout: float = 75.0,
    ) -> GenerationResponse:
        raise NotImplementedError


class GeminiProvider(BaseLLMProvider):
    """Google Gemini adapter using google-genai Interactions API (no deprecated sampling params)."""

    def __init__(self, spec: ProviderSpec, api_key: str) -> None:
        super().__init__(spec, api_key)
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def list_models(self, timeout: float = 12.0) -> tuple[bool, list[str], int | None, str]:
        url = f"{self.spec.base_url}/models"
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(url, params={"key": self.api_key})
            if r.status_code != 200:
                return (False, [], r.status_code, r.text[:220])
            data = r.json()
            models = [m.get("name", "").split("/", 1)[-1] for m in data.get("models", []) if m.get("name")]
            self._cached_models = models
            return (True, models, 200, "")
        except Exception as exc:
            return (False, [], None, str(exc)[:220])

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        timeout: float = 75.0,
    ) -> GenerationResponse:
        start = time.perf_counter()
        try:
            client = self._get_client()
            kwargs: dict[str, Any] = {
                "model": model,
                "input": user_prompt,
                "system_instruction": system_prompt,
                "generation_config": {"thinking_level": "low"},
            }
            if json_schema is not None:
                kwargs["response_format"] = {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": json_schema,
                }
            interaction = client.interactions.create(**kwargs)
            text = getattr(interaction, "output_text", None) or ""
            if not text:
                outputs = getattr(interaction, "outputs", None) or []
                if outputs:
                    text = getattr(outputs[-1], "text", "") or ""
            latency = int((time.perf_counter() - start) * 1000)
            return GenerationResponse(text=text, provider=self.name, model=model, latency_ms=latency)
        except Exception as exc:
            kind, status, retry_after = classify_error(exc)
            raise ProviderCallError(self.name, kind, str(exc)[:300], status, retry_after) from exc


class OpenAICompatProvider(BaseLLMProvider):
    """Adapter for Groq, SiliconFlow, Gonka Broker, OpenRouter, DeepSeek, and Mistral."""

    def __init__(self, spec: ProviderSpec, api_key: str) -> None:
        super().__init__(spec, api_key)

    def _make_client(self, timeout: float = 75.0) -> OpenAI:
        return OpenAI(
            api_key=self.api_key,
            base_url=self.spec.base_url,
            default_headers=self.spec.extra_headers or None,
            timeout=timeout,
            max_retries=0,
        )

    def list_models(self, timeout: float = 12.0) -> tuple[bool, list[str], int | None, str]:
        url = f"{self.spec.base_url.rstrip('/')}/models"
        headers = {"Authorization": f"Bearer {self.api_key}", **self.spec.extra_headers}
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(url, headers=headers)
            if r.status_code != 200:
                return (False, [], r.status_code, r.text[:220])
            data = r.json()
            models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
            self._cached_models = models
            return (True, models, 200, "")
        except Exception as exc:
            return (False, [], None, str(exc)[:220])

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        timeout: float = 75.0,
    ) -> GenerationResponse:
        start = time.perf_counter()
        client = self._make_client(timeout=timeout)
        sys_msg = system_prompt
        if json_schema is not None:
            sys_msg = (
                f"{system_prompt}\n\n"
                "Return ONLY valid JSON matching the requested schema. "
                "Do not wrap in markdown fences or include commentary."
            )
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
        }
        # Only request response_format json_object where broadly supported; retry without if rejected
        use_json_mode = json_schema is not None and self.name in {"groq", "deepseek", "mistral", "siliconflow", "gonka"}
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            # If the provider/model rejects json_object response_format, retry once without it
            if use_json_mode and "response_format" in str(exc).lower():
                kwargs.pop("response_format", None)
                try:
                    resp = client.chat.completions.create(**kwargs)
                except Exception as exc2:
                    kind, status, retry_after = classify_error(exc2)
                    raise ProviderCallError(self.name, kind, str(exc2)[:300], status, retry_after) from exc2
            else:
                kind, status, retry_after = classify_error(exc)
                raise ProviderCallError(self.name, kind, str(exc)[:300], status, retry_after) from exc

        text = ""
        if resp.choices:
            msg = resp.choices[0].message
            text = (msg.content or "") if msg else ""
        latency = int((time.perf_counter() - start) * 1000)
        return GenerationResponse(text=_strip_reasoning_and_fences(text), provider=self.name, model=model, latency_ms=latency)


class CohereProvider(BaseLLMProvider):
    """Cohere v2 Chat API adapter."""

    def __init__(self, spec: ProviderSpec, api_key: str) -> None:
        super().__init__(spec, api_key)

    def list_models(self, timeout: float = 12.0) -> tuple[bool, list[str], int | None, str]:
        url = f"{self.spec.base_url.rstrip('/')}/models"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(url, headers=headers)
            if r.status_code != 200:
                return (False, [], r.status_code, r.text[:220])
            data = r.json()
            models = [m.get("name") or m.get("id", "") for m in data.get("models", []) if (m.get("name") or m.get("id"))]
            self._cached_models = models
            return (True, models, 200, "")
        except Exception as exc:
            return (False, [], None, str(exc)[:220])

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        timeout: float = 75.0,
    ) -> GenerationResponse:
        start = time.perf_counter()
        try:
            co = cohere.ClientV2(api_key=self.api_key, timeout=timeout)
            sys_msg = system_prompt
            if json_schema is not None:
                sys_msg = f"{system_prompt}\n\nReturn ONLY a valid JSON object matching the requested schema."
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_tokens,
            }
            def _extract_cohere_text(resp_obj: Any) -> str:
                parts: list[str] = []
                msg = getattr(resp_obj, "message", None)
                content = getattr(msg, "content", None) or []
                for item in content:
                    item_type = getattr(item, "type", "text")
                    if item_type not in (None, "text"):
                        continue
                    txt = getattr(item, "text", None)
                    if txt:
                        parts.append(txt)
                return _strip_reasoning_and_fences("".join(parts))

            text = ""
            if json_schema is not None:
                try:
                    kwargs_json = dict(kwargs, response_format={"type": "json_object"})
                    resp = co.chat(**kwargs_json)
                    text = _extract_cohere_text(resp)
                except Exception as exc_rf:
                    if "response_format" not in str(exc_rf).lower():
                        raise
                    text = ""
                if not text.strip():
                    # Retry once without json_object mode (e.g., command-a-plus-05-2026 may return empty text)
                    resp = co.chat(**kwargs)
                    text = _extract_cohere_text(resp)
            else:
                resp = co.chat(**kwargs)
                text = _extract_cohere_text(resp)

            latency = int((time.perf_counter() - start) * 1000)
            return GenerationResponse(
                text=text,
                provider=self.name,
                model=model,
                latency_ms=latency,
            )
        except Exception as exc:
            kind, status, retry_after = classify_error(exc)
            raise ProviderCallError(self.name, kind, str(exc)[:300], status, retry_after) from exc


class AzureFoundryAgentProvider(BaseLLMProvider):
    """Adapter for a named Azure AI Foundry agent via the project-scoped Responses API."""

    def __init__(
        self,
        spec: ProviderSpec,
        api_key: str,
        project_endpoint: str = "",
        agent_name: str = "",
        models_endpoint: str = "",
    ) -> None:
        super().__init__(spec, api_key)
        self.project_endpoint = (project_endpoint or spec.base_url.replace("/openai/v1", "")).rstrip("/")
        self.agent_name = (agent_name or spec.default_models[0]).strip()
        self.models_endpoint = (models_endpoint or "").rstrip("/")

    def is_configured(self) -> bool:
        return bool(self.api_key.strip() and self.project_endpoint and self.agent_name)

    def resolve_models(self) -> list[str]:
        return [self.agent_name] if self.agent_name else list(self.spec.default_models)

    def list_models(self, timeout: float = 12.0) -> tuple[bool, list[str], int | None, str]:
        if not self.is_configured():
            return (False, [], None, "AZURE_OPENAI_API_KEY or AZURE_AI_PROJECT_ENDPOINT missing")
        probe_base = self.models_endpoint or f"{self.project_endpoint}/openai/v1"
        url = f"{probe_base.rstrip('/')}/models"
        headers = {"api-key": self.api_key}
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(url, headers=headers)
            if r.status_code != 200:
                return (False, [], r.status_code, r.text[:220])
            return (True, [self.agent_name], 200, "")
        except Exception as exc:
            return (False, [], None, str(exc)[:220])

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        timeout: float = 75.0,
    ) -> GenerationResponse:
        start = time.perf_counter()
        sys_msg = system_prompt
        if json_schema is not None:
            sys_msg = (
                f"{system_prompt}\n\n"
                "Return ONLY valid JSON matching the requested schema. "
                "Do not wrap in markdown fences or include commentary."
            )
        target_agent = (model or self.agent_name).strip()
        base_url = f"{self.project_endpoint}/openai/v1/"
        # Reasoning models (e.g. gpt-oss-120b) count reasoning + visible tokens against max_output_tokens.
        effective_max_tokens = max(max_tokens, 16384)
        try:
            client = OpenAI(
                base_url=base_url,
                api_key=self.api_key,
                default_headers={"api-key": self.api_key},
                timeout=timeout,
                max_retries=0,
            )
            combined_prompt = f"System instructions:\n{sys_msg}\n\nUser request:\n{user_prompt}" if sys_msg else user_prompt
            resp = client.responses.create(
                input=[{"role": "user", "content": combined_prompt}],
                max_output_tokens=effective_max_tokens,
                extra_body={
                    "agent_reference": {
                        "type": "agent_reference",
                        "name": target_agent,
                    }
                },
            )
            text = getattr(resp, "output_text", None) or ""
            status = getattr(resp, "status", None)
            if status == "incomplete":
                inc = getattr(resp, "incomplete_details", None)
                reason = getattr(inc, "reason", None) or "incomplete"
                raise ProviderCallError(
                    self.name,
                    "error",
                    f"Response incomplete ({reason}); output_chars={len(text)}",
                    None,
                )
            latency = int((time.perf_counter() - start) * 1000)
            return GenerationResponse(
                text=_strip_reasoning_and_fences(text),
                provider=self.name,
                model=target_agent,
                latency_ms=latency,
            )
        except ProviderCallError:
            raise
        except Exception as exc:
            kind, status, retry_after = classify_error(exc)
            raise ProviderCallError(self.name, kind, str(exc)[:300], status, retry_after) from exc


def build_providers(settings: Settings) -> dict[str, BaseLLMProvider]:
    """Instantiate all configured providers."""
    providers: dict[str, BaseLLMProvider] = {}
    for name, spec in PROVIDER_SPECS.items():
        key = settings.get_api_key(name)
        if spec.kind == "azure_foundry":
            providers[name] = AzureFoundryAgentProvider(
                spec,
                key,
                project_endpoint=settings.azure_ai_project_endpoint,
                agent_name=settings.azure_ai_agent_name,
                models_endpoint=settings.azure_openai_endpoint,
            )
        elif spec.kind == "gemini":
            providers[name] = GeminiProvider(spec, key)
        elif spec.kind == "cohere":
            providers[name] = CohereProvider(spec, key)
        else:
            providers[name] = OpenAICompatProvider(spec, key)
    return providers
