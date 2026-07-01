from types import SimpleNamespace

from secsa.core.llm_backends import LLMBackendConfig, OpenAICompatibleLLM


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="backend response"))
            ]
        )


class FakeClient:
    def __init__(self):
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


def test_llm_backend_config_uses_deepseek_aliases_without_exposing_key(monkeypatch):
    monkeypatch.delenv("SECSA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SECSA_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-key")
    monkeypatch.setenv("SECSA_LLM_MODEL", "deepseek-reasoner")
    monkeypatch.setenv("SECSA_LLM_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("SECSA_LLM_MAX_RETRIES", "2")

    config = LLMBackendConfig.from_env()

    assert config.provider == "deepseek"
    assert config.model == "deepseek-reasoner"
    assert config.api_key == "secret-key"
    assert config.timeout_seconds == 45.0
    assert config.max_retries == 2
    metadata = config.public_metadata()
    assert metadata["api_key_configured"] is True
    assert "secret-key" not in str(metadata)


def test_openai_compatible_llm_uses_configured_model_and_temperature():
    client = FakeClient()
    config = LLMBackendConfig(
        provider="unit",
        model="unit-model",
        base_url="https://example.test",
        api_key="key",
        temperature=0.1,
        timeout_seconds=30,
        max_retries=0,
    )
    llm = OpenAICompatibleLLM(config, client=client)

    assert llm._call("hello") == "backend response"

    call = client.completions.calls[0]
    assert call["model"] == "unit-model"
    assert call["temperature"] == 0.1
    assert call["messages"][0]["content"] == "hello"


def test_openai_compatible_llm_passes_reasoning_and_thinking_options():
    client = FakeClient()
    config = LLMBackendConfig(
        provider="deepseek",
        model="deepseek-v4-pro",
        base_url="https://api.deepseek.com",
        api_key="key",
        temperature=0.2,
        reasoning_effort="high",
        thinking="enabled",
        timeout_seconds=30,
        max_retries=0,
    )
    llm = OpenAICompatibleLLM(config, client=client)

    assert llm._call("think") == "backend response"

    call = client.completions.calls[0]
    assert call["reasoning_effort"] == "high"
    assert call["extra_body"] == {"thinking": {"type": "enabled"}}
