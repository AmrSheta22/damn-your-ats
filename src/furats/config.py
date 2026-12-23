"""Configuration and provider registry for f_ur_ats."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT: Path = _find_project_root()
_IS_SERVERLESS: bool = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
DATA_DIR: Path = Path("/tmp/damn_your_ats/data") if _IS_SERVERLESS else (PROJECT_ROOT / "data")
OUTPUTS_DIR: Path = Path("/tmp/damn_your_ats/outputs") if _IS_SERVERLESS else (PROJECT_ROOT / "outputs")
EXAMPLES_DIR: Path = PROJECT_ROOT / "examples"
WEB_DIR: Path = PROJECT_ROOT / "web"


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    display_name: str
    kind: str  # "azure_foundry" | "gemini" | "openai_compat" | "cohere" | "mistral"
    base_url: str
    env_key: str
    fallback_env_key: str | None
    default_models: tuple[str, ...]
    max_rpm: int
    max_rpd: int
    extra_headers: dict[str, str] = field(default_factory=dict)
    notes: str = ""


PROVIDER_PRIORITY: tuple[str, ...] = (
    "azure_foundry",
    "gemini",
    "groq",
    "siliconflow",
    "gonka",
    "openrouter",
    "cohere",
    "deepseek",
    "mistral",
)

PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "azure_foundry": ProviderSpec(
        name="azure_foundry",
        display_name="Azure AI Foundry Agent",
        kind="azure_foundry",
        base_url="https://cdsamribrahim74201-9815-resource.services.ai.azure.com/api/projects/cdsamribrahim74201-9815/openai/v1",
        env_key="AZURE_OPENAI_API_KEY",
        fallback_env_key=None,
        default_models=("sweet-agent-3rtf8dzxw8",),
        max_rpm=60,
        max_rpd=1000,
        notes="Primary choice: named Azure AI Foundry agent via project Responses API",
    ),
    "gemini": ProviderSpec(
        name="gemini",
        display_name="Google Gemini",
        kind="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        env_key="GEMINI_API_KEY",
        fallback_env_key=None,
        default_models=(
            "gemini-3.8-flash",
            "gemini-flash-latest",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-4-hydrogen",
        ),
        max_rpm=5,
        max_rpd=25,
        notes="Free tier rate-limit protected (uses Interactions API, no legacy sampling args)",
    ),
    "groq": ProviderSpec(
        name="groq",
        display_name="Groq LPU",
        kind="openai_compat",
        base_url="https://api.groq.com/openai/v1",
        env_key="GROQ_API_KEY",
        fallback_env_key=None,
        default_models=(
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ),
        max_rpm=30,
        max_rpd=1000,
        extra_headers={"User-Agent": "f_ur_ats/1.0"},
        notes="Ultra-fast LPU inference",
    ),
    "siliconflow": ProviderSpec(
        name="siliconflow",
        display_name="SiliconFlow",
        kind="openai_compat",
        base_url="https://api.siliconflow.com/v1",
        env_key="SILICONFLOW_API_KEY",
        fallback_env_key=None,
        default_models=(
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "Qwen/Qwen3.8-27B",
            "zai-org/GLM-5.3-Flash",
            "deepseek-ai/DeepSeek-V4-Pro",
        ),
        max_rpm=30,
        max_rpd=1000,
        notes="Open-weight flagship host",
    ),
    "gonka": ProviderSpec(
        name="gonka",
        display_name="Gonka Broker",
        kind="openai_compat",
        base_url="https://proxy.gonkabroker.com/v1",
        env_key="GONKA_API_KEY",
        fallback_env_key="GONKA_BROKER_API_KEY",
        default_models=(
            "deepseek-ai/DeepSeek-V4-Flash-0731",
            "zai-org/GLM-5.3-Flash",
            "MiniMaxAI/MiniMax-M2.7",
        ),
        max_rpm=20,
        max_rpd=500,
        notes="Managed OpenAI-compatible proxy network",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        display_name="OpenRouter (:free)",
        kind="openai_compat",
        base_url="https://openrouter.ai/api/v1",
        env_key="OPENROUTER_API_KEY",
        fallback_env_key=None,
        default_models=(
            "google/gemma-4-31b-it:free",
            "z-ai/glm-5.3:free",
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "prime-intellect/intellect-4:free",
            "openrouter/free",
        ),
        max_rpm=15,
        max_rpd=200,
        extra_headers={
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "f_ur_ats",
        },
        notes="Prioritizes zero-cost :free models with live discovery",
    ),
    "cohere": ProviderSpec(
        name="cohere",
        display_name="Cohere v2",
        kind="cohere",
        base_url="https://api.cohere.com/v1",
        env_key="COHERE_API_KEY",
        fallback_env_key=None,
        default_models=(
            "command-a-03-2025",
            "command-a-plus-05-2026",
            "command-r-plus-08-2024",
        ),
        max_rpm=20,
        max_rpd=500,
        notes="Command A Plus / Command A v2 chat API",
    ),
    "deepseek": ProviderSpec(
        name="deepseek",
        display_name="DeepSeek",
        kind="openai_compat",
        base_url="https://api.deepseek.com/v1",
        env_key="DEEPSEEK_API_KEY",
        fallback_env_key=None,
        default_models=(
            "deepseek-flash",
            "deepseek-v4-pro",
        ),
        max_rpm=30,
        max_rpd=1000,
        notes="Direct DeepSeek API",
    ),
    "mistral": ProviderSpec(
        name="mistral",
        display_name="Mistral AI",
        kind="openai_compat",
        base_url="https://api.mistral.ai/v1",
        env_key="MISTRAL_API_KEY",
        fallback_env_key=None,
        default_models=(
            "mistral-large-latest",
            "mistral-small-latest",
        ),
        max_rpm=20,
        max_rpd=500,
        notes="La Plateforme OpenAI-compatible API",
    ),
}


def mask_secret(value: str | None) -> str:
    """Mask API keys for safe display in logs, CLI, and API responses."""
    if not value:
        return ""
    cleaned = value.strip()
    if len(cleaned) <= 8:
        return "***"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_client_id: str = ""
    gemini_api_key: str = ""
    google_cse_id: str = ""
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_deployment: str = "gpt-oss-120b"
    azure_ai_project_endpoint: str = ""
    azure_ai_agent_name: str = "sweet-agent-3rtf8dzxw8"
    tavily_api_key: str = ""
    deepseek_api_key: str = ""
    groq_api_key: str = ""
    mistral_api_key: str = ""
    cohere_api_key: str = ""
    openrouter_api_key: str = ""
    gonka_api_key: str = ""
    gonka_broker_api_key: str = ""
    siliconflow_api_key: str = ""

    health_check_interval_minutes: int = 30
    gemini_max_rpm: int = 5
    gemini_max_rpd: int = 25
    ats_target_score: float = 95.0
    max_optimization_rounds: int = 2

    def get_api_key(self, provider_name: str) -> str:
        spec = PROVIDER_SPECS[provider_name]
        primary = getattr(self, spec.env_key.lower(), "") or ""
        if primary.strip():
            return primary.strip()
        if spec.fallback_env_key:
            fb = getattr(self, spec.fallback_env_key.lower(), "") or ""
            if fb.strip():
                return fb.strip()
        return ""

    def get_rate_limits(self, provider_name: str) -> tuple[int, int]:
        if provider_name == "gemini":
            return (self.gemini_max_rpm, self.gemini_max_rpd)
        spec = PROVIDER_SPECS[provider_name]
        return (spec.max_rpm, spec.max_rpd)

    def ensure_dirs(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
