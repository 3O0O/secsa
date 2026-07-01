import os

from secsa.env import load_project_env, parse_env_lines


def test_parse_env_lines_supports_quotes_exports_and_comments():
    parsed = parse_env_lines(
        [
            "# ignored",
            "export SECSA_LLM_PROVIDER=deepseek",
            'SECSA_LLM_MODEL="deepseek-chat" # local default',
            "SECSA_CACHE_DIR=/tmp/secsa cache",
            "BAD-KEY=value",
        ]
    )

    assert parsed == {
        "SECSA_LLM_PROVIDER": "deepseek",
        "SECSA_LLM_MODEL": "deepseek-chat",
        "SECSA_CACHE_DIR": "/tmp/secsa cache",
    }


def test_load_project_env_does_not_override_real_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("SECSA_LLM_MODEL=from-file\nSECSA_CACHE_DIR=/tmp/cache\n", encoding="utf-8")
    monkeypatch.setenv("SECSA_LLM_MODEL", "from-shell")
    monkeypatch.delenv("SECSA_CACHE_DIR", raising=False)

    loaded = load_project_env(env_file, force=True)

    assert os.environ["SECSA_LLM_MODEL"] == "from-shell"
    assert os.environ["SECSA_CACHE_DIR"] == "/tmp/cache"
    assert loaded == {"SECSA_CACHE_DIR": "/tmp/cache"}


def test_load_project_env_can_override_when_requested(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("SECSA_LLM_MODEL=from-file\n", encoding="utf-8")
    monkeypatch.setenv("SECSA_LLM_MODEL", "from-shell")

    loaded = load_project_env(env_file, override=True, force=True)

    assert os.environ["SECSA_LLM_MODEL"] == "from-file"
    assert loaded == {"SECSA_LLM_MODEL": "from-file"}
