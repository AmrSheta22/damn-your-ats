"""Thread-safe per-provider and per-model RPM/RPD rate limiter and circuit breaker."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from furats.config import DATA_DIR, Settings


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class ProviderRateLimiter:
    """Persists RPM sliding windows, daily RPD counts, provider breakers, and per-model cooldowns."""

    def __init__(self, settings: Settings, state_path: Path | None = None) -> None:
        self._settings = settings
        self._path = state_path or (DATA_DIR / "rate_limit_state.json")
        self._lock = threading.RLock()
        self._state: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def _entry(self, provider: str) -> dict[str, Any]:
        today = _today_utc()
        entry = self._state.setdefault(provider, {})
        if entry.get("day") != today:
            entry["day"] = today
            entry["day_count"] = 0
            entry["timestamps"] = []
        entry.setdefault("cooldown_until", 0.0)
        entry.setdefault("status", "unknown")
        entry.setdefault("last_error", "")
        entry.setdefault("consecutive_429", 0)
        entry.setdefault("timestamps", [])
        entry.setdefault("model_cooldowns", {})
        return entry

    def can_call(self, provider: str) -> tuple[bool, str]:
        """Return (allowed, reason) for provider-level circuit breaker and budgets."""
        with self._lock:
            now = time.time()
            entry = self._entry(provider)
            cooldown_until = float(entry.get("cooldown_until", 0.0))
            if cooldown_until > now:
                remaining = int(cooldown_until - now)
                return (False, f"circuit_open:{entry.get('status')} ({remaining}s remaining)")

            rpm_limit, rpd_limit = self._settings.get_rate_limits(provider)
            if int(entry.get("day_count", 0)) >= rpd_limit:
                return (False, f"daily_budget_reached:{entry['day_count']}/{rpd_limit}")

            recent = [t for t in entry.get("timestamps", []) if now - float(t) < 60.0]
            entry["timestamps"] = recent
            if len(recent) >= rpm_limit:
                return (False, f"rpm_limit_reached:{len(recent)}/{rpm_limit}")

            return (True, "ok")

    def can_call_model(self, provider: str, model: str) -> tuple[bool, str]:
        """Return (allowed, reason) checking both provider breaker and per-model cooldown."""
        allowed, reason = self.can_call(provider)
        if not allowed:
            return (False, reason)
        with self._lock:
            now = time.time()
            entry = self._entry(provider)
            mcd = entry.get("model_cooldowns", {})
            until = float(mcd.get(model, 0.0))
            if until > now:
                remaining = int(until - now)
                return (False, f"model_cooldown:{model} ({remaining}s remaining)")
            return (True, "ok")

    def record_attempt(self, provider: str) -> None:
        with self._lock:
            now = time.time()
            entry = self._entry(provider)
            entry["timestamps"] = [t for t in entry.get("timestamps", []) if now - float(t) < 60.0]
            entry["timestamps"].append(now)
            entry["day_count"] = int(entry.get("day_count", 0)) + 1
            self._save()

    def record_success(self, provider: str, model: str | None = None) -> None:
        with self._lock:
            entry = self._entry(provider)
            entry["status"] = "healthy"
            entry["cooldown_until"] = 0.0
            entry["last_error"] = ""
            entry["consecutive_429"] = 0
            if model:
                mcd = entry.setdefault("model_cooldowns", {})
                mcd.pop(model, None)
            self._save()

    def record_model_rate_limit(
        self,
        provider: str,
        model: str,
        message: str,
        retry_after: float | None = None,
    ) -> None:
        """Cooldown a single model on a multi-model host without blocking sibling models."""
        with self._lock:
            now = time.time()
            entry = self._entry(provider)
            wait = max(float(retry_after or 0.0), 60.0)
            mcd = entry.setdefault("model_cooldowns", {})
            mcd[model] = now + min(wait, 300.0)
            entry["last_error"] = f"[{model}] {message[:200]}"
            self._save()

    def record_failure(
        self,
        provider: str,
        kind: str,
        message: str,
        retry_after: float | None = None,
    ) -> None:
        """Open provider-wide circuit breaker based on failure classification."""
        with self._lock:
            now = time.time()
            entry = self._entry(provider)
            entry["last_error"] = message[:240]
            if kind == "auth_error":
                entry["status"] = "auth_error"
                entry["cooldown_until"] = now + 900.0  # 15 min
            elif kind == "balance_error":
                entry["status"] = "balance_error"
                entry["cooldown_until"] = now + 1800.0  # 30 min
            elif kind == "quota_limited":
                hits = int(entry.get("consecutive_429", 0)) + 1
                entry["consecutive_429"] = hits
                entry["status"] = "quota_limited"
                backoff = min(300.0, 60.0 * (2 ** (hits - 1)))
                wait = max(retry_after or 0.0, backoff)
                entry["cooldown_until"] = now + wait
            else:
                entry["status"] = "error"
                entry["cooldown_until"] = now + 45.0
            self._save()

    def get_snapshot(self, provider: str) -> dict[str, Any]:
        with self._lock:
            entry = self._entry(provider)
            now = time.time()
            rpm_limit, rpd_limit = self._settings.get_rate_limits(provider)
            recent = [t for t in entry.get("timestamps", []) if now - float(t) < 60.0]
            active_model_cooldowns = {
                m: max(0, int(float(ts) - now))
                for m, ts in entry.get("model_cooldowns", {}).items()
                if float(ts) > now
            }
            return {
                "status": entry.get("status", "unknown"),
                "rpm_used": len(recent),
                "rpm_limit": rpm_limit,
                "rpd_used": int(entry.get("day_count", 0)),
                "rpd_limit": rpd_limit,
                "cooldown_remaining_s": max(0, int(float(entry.get("cooldown_until", 0.0)) - now)),
                "model_cooldowns": active_model_cooldowns,
                "last_error": entry.get("last_error", ""),
            }
