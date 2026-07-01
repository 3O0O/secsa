"""Shared LLM option helpers for experiment runners."""

from __future__ import annotations

from secsa.core.llm_backends import LLMBackendConfig


def configure_legacy_llm_backend(
    *,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key_envs: str | list[str] | None = None,
    llm_temperature: float | str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_thinking: str | None = None,
    llm_timeout_seconds: float | str | None = None,
    llm_max_retries: int | str | None = None,
) -> dict:
    """Resolve runner LLM options and sync them into legacy KG_CONFIG."""

    config = LLMBackendConfig.from_env(
        provider=llm_provider,
        model=llm_model,
        base_url=llm_base_url,
        api_key_envs=llm_api_key_envs,
        temperature=llm_temperature,
        reasoning_effort=llm_reasoning_effort,
        thinking=llm_thinking,
        timeout_seconds=llm_timeout_seconds,
        max_retries=llm_max_retries,
    )
    try:
        from secsa.legacy.kg_config import KG_CONFIG

        KG_CONFIG["llm_provider"] = config.provider
        KG_CONFIG["llm_model"] = config.model
        KG_CONFIG["base_url"] = config.base_url
        KG_CONFIG["llm_api_key"] = config.api_key
        KG_CONFIG["llm_temperature"] = config.temperature
        KG_CONFIG["llm_reasoning_effort"] = config.reasoning_effort
        KG_CONFIG["llm_thinking"] = config.thinking
        KG_CONFIG["llm_timeout_seconds"] = config.timeout_seconds
        KG_CONFIG["llm_max_retries"] = config.max_retries
        if config.provider == "deepseek":
            KG_CONFIG["deepseek_api_key"] = config.api_key
    except Exception:
        pass
    return config.public_metadata()
