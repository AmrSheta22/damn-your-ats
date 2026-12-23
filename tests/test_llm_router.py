from pathlib import Path
from unittest.mock import MagicMock, patch
from pydantic import BaseModel

from furats.config import PROVIDER_PRIORITY, PROVIDER_SPECS, Settings
from furats.llm.providers import AzureFoundryAgentProvider, BaseLLMProvider, CohereProvider, GenerationResponse, ProviderCallError
from furats.llm.rate_limiter import ProviderRateLimiter
from furats.llm.router import LLMRouter, parse_and_validate_json


class _DummySchema(BaseModel):
    status: str
    items: list[str]


class _FakeProvider(BaseLLMProvider):
    def __init__(self, spec_name: str, api_key: str, mode: str, model_modes: dict[str, str] | None = None):
        super().__init__(PROVIDER_SPECS[spec_name], api_key)
        self.mode = mode
        self.model_modes = model_modes or {}
        self.calls: list[str] = []

    def list_models(self, timeout: float = 12.0):
        return (True, list(self.spec.default_models), 200, "")

    def generate(self, system_prompt, user_prompt, model, json_schema=None, max_tokens=4096, timeout=75.0):
        self.calls.append(model)
        eff = self.model_modes.get(model, self.mode)
        if eff == "auth_error":
            raise ProviderCallError(self.name, "auth_error", "API key not valid", 400)
        if eff == "quota_limited":
            raise ProviderCallError(self.name, "quota_limited", "Rate limit exceeded", 429)
        if eff == "balance_error":
            raise ProviderCallError(self.name, "balance_error", "Insufficient balance", 402)
        return GenerationResponse(
            text='<think>reasoning here</think>\n```json\n{"status": "ok", "items": ["python", "aws"],}\n```',
            provider=self.name,
            model=model,
            latency_ms=42,
        )


def test_extract_and_repair_think_fenced_json():
    raw = '<think>ignore me</think> Here is result:\n```json\n{"status": "done", "items": ["fastapi",],}\n```'
    parsed = parse_and_validate_json(raw, _DummySchema)
    assert parsed.status == "done"
    assert parsed.items == ["fastapi"]


def test_router_failover_and_circuit_breaker(tmp_path: Path):
    settings = Settings(_env_file=None)
    rl = ProviderRateLimiter(settings, state_path=tmp_path / "rl.json")
    providers = {
        "gemini": _FakeProvider("gemini", "k1", "auth_error"),
        "groq": _FakeProvider("groq", "k2", "quota_limited"),
        "siliconflow": _FakeProvider("siliconflow", "k3", "balance_error"),
        "gonka": _FakeProvider("gonka", "k4", "ok"),
    }
    router = LLMRouter(settings, providers=providers, rate_limiter=rl)

    parsed, used_provider, _used_model, _trace = router.generate_json(
        "sys", "user", _DummySchema, stage="test"
    )
    assert parsed.status == "ok"
    assert used_provider == "gonka"
    assert len(providers["gemini"].calls) == 1
    assert len(providers["groq"].calls) == 3  # tried all 3 sibling models before tripping provider
    assert len(providers["siliconflow"].calls) == 1

    # Subsequent call skips tripped circuit breakers immediately
    parsed2, used2, _, _ = router.generate_json("sys", "user", _DummySchema, stage="test2")
    assert parsed2.status == "ok"
    assert used2 == "gonka"
    assert len(providers["gemini"].calls) == 1
    assert len(providers["groq"].calls) == 3
    assert len(providers["siliconflow"].calls) == 1


def test_per_model_429_falls_over_to_sibling_model(tmp_path: Path):
    settings = Settings(_env_file=None)
    rl = ProviderRateLimiter(settings, state_path=tmp_path / "rl_sib.json")
    groq = _FakeProvider(
        "groq",
        "k2",
        "ok",
        model_modes={"qwen/qwen3.8-27b": "quota_limited", "openai/gpt-oss-120b": "ok"},
    )
    router = LLMRouter(settings, providers={"groq": groq}, rate_limiter=rl)

    parsed, prov, model, _trace = router.generate_json("sys", "user", _DummySchema, stage="sib")
    assert parsed.status == "ok"
    assert prov == "groq"
    assert model == "openai/gpt-oss-120b"
    assert rl.can_call("groq")[0] is True  # provider itself is NOT blocked
    assert rl.can_call_model("groq", "qwen/qwen3.8-27b")[0] is False  # only throttled model is cooled down


def test_cohere_retries_without_json_object_on_empty_response():
    prov = CohereProvider(PROVIDER_SPECS["cohere"], "fake-key")
    empty_resp = MagicMock()
    empty_resp.message.content = [MagicMock(type="thinking", text="hidden")]
    ok_resp = MagicMock()
    ok_resp.message.content = [MagicMock(type="text", text='{"status": "ok", "items": ["sql"]}')]

    mock_client = MagicMock()
    mock_client.chat.side_effect = [empty_resp, ok_resp]

    with patch("furats.llm.providers.cohere.ClientV2", return_value=mock_client):
        res = prov.generate("sys", "user", "command-a-plus-05-2026", json_schema={"type": "object"})
    assert mock_client.chat.call_count == 2
    assert "response_format" in mock_client.chat.call_args_list[0].kwargs
    assert "response_format" not in mock_client.chat.call_args_list[1].kwargs
    assert '"status": "ok"' in res.text


def test_rate_limiter_enforces_rpm_and_rpd(tmp_path: Path):
    settings = Settings(_env_file=None, gemini_max_rpm=2, gemini_max_rpd=3)
    rl = ProviderRateLimiter(settings, state_path=tmp_path / "rl2.json")
    assert rl.can_call("gemini")[0] is True
    rl.record_attempt("gemini")
    rl.record_attempt("gemini")
    allowed, reason = rl.can_call("gemini")
    assert allowed is False
    assert "rpm_limit_reached" in reason


def test_router_validator_rejects_truncated_output_and_fails_over(tmp_path: Path):
    settings = Settings(_env_file=None)
    rl = ProviderRateLimiter(settings, state_path=tmp_path / "rl_val.json")

    class _TruncatingProvider(BaseLLMProvider):
        def __init__(self, name: str, items: list[str]):
            super().__init__(PROVIDER_SPECS[name], "k")
            self.items = items

        def list_models(self, timeout: float = 12.0):
            return (True, list(self.spec.default_models), 200, "")

        def generate(self, system_prompt, user_prompt, model, json_schema=None, max_tokens=4096, timeout=75.0):
            import json
            return GenerationResponse(
                text=json.dumps({"status": "ok", "items": self.items}),
                provider=self.name,
                model=model,
                latency_ms=10,
            )

    router = LLMRouter(
        settings,
        providers={
            "groq": _TruncatingProvider("groq", ["only_one"]),
            "cohere": _TruncatingProvider("cohere", ["job1", "job2", "proj1", "edu1"]),
        },
        rate_limiter=rl,
    )
    parsed, used_prov, _used_model, _trace = router.generate_json(
        "sys",
        "user",
        _DummySchema,
        stage="opt",
        validator=lambda obj: (len(obj.items) >= 3, f"only {len(obj.items)} items"),
    )
    assert used_prov == "cohere"
    assert len(parsed.items) == 4


def test_azure_foundry_is_first_priority_and_uses_agent_reference(tmp_path: Path):
    assert PROVIDER_PRIORITY[0] == "azure_foundry"
    prov = AzureFoundryAgentProvider(
        PROVIDER_SPECS["azure_foundry"],
        "fake-azure-key",
        project_endpoint="https://cdsamribrahim74201-9815-resource.services.ai.azure.com/api/projects/cdsamribrahim74201-9815",
        agent_name="sweet-agent-3rtf8dzxw8",
        models_endpoint="https://cdsamribrahim74201-9815-resource.openai.azure.com/openai/v1",
    )
    mock_resp = MagicMock()
    mock_resp.output_text = '{"status": "ok", "items": ["azure"]}'
    mock_resp.status = "completed"
    mock_client = MagicMock()
    mock_client.responses.create.return_value = mock_resp

    with patch("furats.llm.providers.OpenAI", return_value=mock_client) as mock_ctor:
        res = prov.generate("sys", "user", "sweet-agent-3rtf8dzxw8", json_schema={"type": "object"})

    assert mock_ctor.call_args.kwargs["base_url"].endswith("/api/projects/cdsamribrahim74201-9815/openai/v1/")
    assert mock_ctor.call_args.kwargs["default_headers"] == {"api-key": "fake-azure-key"}
    sent_input = mock_client.responses.create.call_args.kwargs["input"]
    assert len(sent_input) == 1 and sent_input[0]["role"] == "user"
    assert mock_client.responses.create.call_args.kwargs["max_output_tokens"] >= 16384
    assert mock_client.responses.create.call_args.kwargs["extra_body"] == {
        "agent_reference": {"type": "agent_reference", "name": "sweet-agent-3rtf8dzxw8"}
    }
    assert res.provider == "azure_foundry"
    assert res.model == "sweet-agent-3rtf8dzxw8"

    # Incomplete status raises ProviderCallError instead of passing truncated JSON downstream
    inc_resp = MagicMock()
    inc_resp.output_text = '{"status": "ok", "items": ["trunc'
    inc_resp.status = "incomplete"
    inc_resp.incomplete_details.reason = "max_output_tokens"
    mock_client.responses.create.return_value = inc_resp
    import pytest
    with patch("furats.llm.providers.OpenAI", return_value=mock_client):
        with pytest.raises(ProviderCallError, match="max_output_tokens"):
            prov.generate("sys", "user", "sweet-agent-3rtf8dzxw8", json_schema={"type": "object"})

    settings = Settings(_env_file=None)
    rl = ProviderRateLimiter(settings, state_path=tmp_path / "rl_az.json")
    router = LLMRouter(
        settings,
        providers={
            "azure_foundry": _FakeProvider("azure_foundry", "ak", "ok"),
            "groq": _FakeProvider("groq", "gk", "ok"),
        },
        rate_limiter=rl,
    )
    parsed, used_prov, _used_model, _trace = router.generate_json("sys", "user", _DummySchema, stage="first")
    assert used_prov == "azure_foundry"
    assert parsed.status == "ok"
