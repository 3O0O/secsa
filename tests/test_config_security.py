from pathlib import Path


def test_legacy_config_does_not_store_plaintext_secret():
    config_source = Path("secsa/legacy/kg_config.py").read_text(encoding="utf-8")
    assert "sk-" not in config_source
    assert "SECSA_DEEPSEEK_API_KEY" in config_source
