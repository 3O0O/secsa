import json

from experiments.check_deepseek_secsa_smoke import (
    build_smoke_report,
    check_llm_connectivity,
    check_prerequisites,
    main,
)


class FakeLLM:
    def __init__(self, text="", last_error=""):
        self.text = text
        self.last_error = last_error

    def call(self, prompt):
        return self.text


def test_deepseek_smoke_prerequisites_detect_key_graph_and_cache(tmp_path, monkeypatch):
    graph = tmp_path / "graph.json"
    cache = tmp_path / "cache"
    graph.write_text("{}", encoding="utf-8")
    cache.mkdir()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret")

    report = check_prerequisites(
        graph_path=graph,
        embedding_cache_dir=cache,
        llm_model="deepseek-chat",
        llm_timeout_seconds="45",
        llm_max_retries="2",
    )

    assert report["llm"]["api_key_configured"] is True
    assert report["llm"]["timeout_seconds"] == 45.0
    assert report["llm"]["max_retries"] == 2
    assert "sk-test-secret" not in str(report)
    assert report["graph_exists"] is True
    assert report["embedding_cache_exists"] is True


def test_deepseek_smoke_report_checks_static_and_evolving_thresholds():
    report = build_smoke_report(
        summary={
            "static": {"metrics": {"has_choice_prediction": 1.0, "has_correctness_prediction": 1.0, "choice_accuracy": 0.5}},
            "evolving": {"metrics": {"has_choice_prediction": 1.0, "has_correctness_prediction": 1.0, "choice_accuracy": 0.6}},
        },
        prerequisites={"llm": {"provider": "deepseek"}},
        min_choice_prediction_rate=0.95,
        min_correctness_prediction_rate=0.95,
        min_choice_accuracy=0.4,
    )

    assert report["passed"] is True
    assert {check["name"] for check in report["checks"]} == {
        "static_choice_prediction_rate",
        "static_correctness_prediction_rate",
        "static_choice_accuracy",
        "evolving_choice_prediction_rate",
        "evolving_correctness_prediction_rate",
        "evolving_choice_accuracy",
    }


def test_deepseek_smoke_preflight_reports_empty_llm_response(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret")

    report = check_llm_connectivity(
        llm_model="deepseek-v4-flash",
        llm_thinking="disabled",
        backend=FakeLLM(text="", last_error="APIConnectionError: Connection error."),
    )

    assert report["attempted"] is True
    assert report["passed"] is False
    assert report["response_chars"] == 0
    assert "Connection error" in report["error"]


def test_deepseek_smoke_main_reports_missing_prerequisites(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("SECSA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SECSA_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    exit_code = main(
        [
            "--graph",
            str(tmp_path / "missing_graph.json"),
            "--embedding-cache-dir",
            str(tmp_path / "missing_cache"),
            "--check-only",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert payload["passed"] is False
    assert set(payload["missing"]) == {"llm_api_key", "graph_path", "embedding_cache_dir"}
