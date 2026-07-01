"""Configurable OpenAI-compatible LLM backends for SECSA experiments."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any, Iterable


logger = logging.getLogger("secsa.core.llm_backends")


PROVIDER_DEFAULTS = {
    "deepseek": {
        "model": "deepseek-v4-flash",
        "base_url": "https://api.deepseek.com",
        "api_key_envs": ("SECSA_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"),
    },
    "openai": {
        "model": "",
        "base_url": "",
        "api_key_envs": ("OPENAI_API_KEY",),
    },
}


def _env(*keys: str, default: str = "") -> str:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default


def _provider_prefix(provider: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in provider.upper())


def normalize_env_names(value: str | Iterable[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        raw_items = value.replace(";", ",").split(",")
    else:
        raw_items = list(value)
    return tuple(str(item).strip() for item in raw_items if str(item).strip())


def default_api_key_envs(provider: str) -> tuple[str, ...]:
    provider = (provider or "deepseek").lower()
    defaults = PROVIDER_DEFAULTS.get(provider, {})
    provider_env = f"{_provider_prefix(provider)}_API_KEY"
    envs = ("SECSA_LLM_API_KEY",) + tuple(defaults.get("api_key_envs", (provider_env,)))
    return tuple(dict.fromkeys(envs))


@dataclass(frozen=True)
class LLMBackendConfig:
    provider: str = "deepseek"
    model: str = "deepseek-v4-flash"
    base_url: str = "https://api.deepseek.com"
    api_key: str = ""
    api_key_envs: tuple[str, ...] = ("SECSA_LLM_API_KEY", "SECSA_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY")
    temperature: float = 0.3
    reasoning_effort: str = ""
    thinking: str = ""
    timeout_seconds: float = 60.0
    max_retries: int = 1

    @classmethod
    def from_env(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_envs: str | Iterable[str] | None = None,
        temperature: float | str | None = None,
        reasoning_effort: str | None = None,
        thinking: str | None = None,
        timeout_seconds: float | str | None = None,
        max_retries: int | str | None = None,
    ) -> "LLMBackendConfig":
        resolved_provider = (provider or _env("SECSA_LLM_PROVIDER", default="deepseek") or "deepseek").strip().lower()
        defaults = PROVIDER_DEFAULTS.get(resolved_provider, {})
        prefix = _provider_prefix(resolved_provider)
        resolved_envs = normalize_env_names(api_key_envs) or default_api_key_envs(resolved_provider)
        resolved_model = (
            model
            or _env("SECSA_LLM_MODEL", f"{prefix}_MODEL", default=str(defaults.get("model", "")))
            or ""
        )
        resolved_base_url = (
            base_url
            or _env("SECSA_LLM_BASE_URL", f"{prefix}_BASE_URL", default=str(defaults.get("base_url", "")))
            or ""
        )
        resolved_api_key = api_key or _env(*resolved_envs, default="")
        try:
            resolved_temperature = float(
                temperature
                if temperature is not None and str(temperature).strip() != ""
                else _env("SECSA_LLM_TEMPERATURE", default="0.3")
            )
        except ValueError:
            resolved_temperature = 0.3
        resolved_reasoning_effort = (
            reasoning_effort
            or _env("SECSA_LLM_REASONING_EFFORT", f"{prefix}_REASONING_EFFORT", default="")
            or ""
        )
        resolved_thinking = (
            thinking
            or _env("SECSA_LLM_THINKING", f"{prefix}_THINKING", default="")
            or ""
        )
        try:
            resolved_timeout_seconds = float(
                timeout_seconds
                if timeout_seconds is not None and str(timeout_seconds).strip() != ""
                else _env("SECSA_LLM_TIMEOUT_SECONDS", f"{prefix}_TIMEOUT_SECONDS", default="60")
            )
        except ValueError:
            resolved_timeout_seconds = 60.0
        try:
            resolved_max_retries = int(
                max_retries
                if max_retries is not None and str(max_retries).strip() != ""
                else _env("SECSA_LLM_MAX_RETRIES", f"{prefix}_MAX_RETRIES", default="1")
            )
        except ValueError:
            resolved_max_retries = 1

        return cls(
            provider=resolved_provider,
            model=str(resolved_model),
            base_url=str(resolved_base_url),
            api_key=str(resolved_api_key),
            api_key_envs=tuple(resolved_envs),
            temperature=resolved_temperature,
            reasoning_effort=str(resolved_reasoning_effort).strip(),
            thinking=str(resolved_thinking).strip().lower(),
            timeout_seconds=max(1.0, resolved_timeout_seconds),
            max_retries=max(0, resolved_max_retries),
        )

    def public_metadata(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "thinking": self.thinking,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "api_key_configured": bool(self.api_key),
            "api_key_envs": list(self.api_key_envs),
        }


class OpenAICompatibleLLM:
    """Small adapter exposing ``_call(prompt)`` for legacy SECSA modules."""

    def __init__(
        self,
        config: LLMBackendConfig | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        self.config = config or LLMBackendConfig.from_env()
        self.client = client or self._build_client()
        self._missing_key_warned = False
        self.last_error = ""

    def _build_client(self) -> Any | None:
        if not self.config.api_key:
            return None
        from openai import OpenAI

        kwargs = {
            "api_key": self.config.api_key,
            "timeout": self.config.timeout_seconds,
            "max_retries": self.config.max_retries,
        }
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        return OpenAI(**kwargs)

    def metadata(self) -> dict:
        return self.config.public_metadata()

    def _call(self, prompt: str) -> str:
        if self.client is None:
            self.last_error = "missing_api_key"
            if not self._missing_key_warned:
                logger.warning(
                    "LLM call skipped because no API key is configured. "
                    "Set SECSA_LLM_API_KEY or a provider-specific key."
                )
                self._missing_key_warned = True
            return ""
        if not self.config.model:
            self.last_error = "missing_model"
            logger.error("LLM call skipped because no model is configured.")
            return ""
        try:
            self.last_error = ""
            request = {
                "model": self.config.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.config.temperature,
            }
            if self.config.reasoning_effort:
                request["reasoning_effort"] = self.config.reasoning_effort
            if self.config.provider == "deepseek" and self.config.thinking in {"enabled", "disabled"}:
                request["extra_body"] = {"thinking": {"type": self.config.thinking}}
            response = self.client.chat.completions.create(**request)
            return response.choices[0].message.content or ""
        except Exception as exc:
            self.last_error = f"{exc.__class__.__name__}: {exc}"
            logger.error("LLM Error: %s", exc)
            return ""

    def call(self, prompt: str) -> str:
        return self._call(prompt)


def build_llm_backend(**kwargs: Any) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(LLMBackendConfig.from_env(**kwargs))
