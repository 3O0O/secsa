import json

from experiments.run_paper_suite import (
    build_suite_plan,
    compact_suite_summary,
    load_paper_suite_config,
    run_paper_suite,
)


def _write_config(tmp_path, config):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _config(tmp_path):
    return {
        "schema_version": "secsa.paper_suite.v1",
        "name": "unit_suite",
        "defaults": {
            "max_episodes": 20,
            "min_history": 0,
            "eval_split": "test",
            "include_groups": False,
        },
        "runs": [
            {"id": "majority_question", "type": "majority_question"},
            {"id": "majority_kc", "type": "majority_kc", "enabled": False},
            {
                "id": "agent4edu",
                "type": "agent4edu_official",
                "required_env": ["MISSING_AGENT4EDU_ROOT"],
                "options": {"agent4edu_root": "$MISSING_AGENT4EDU_ROOT"},
            },
            {
                "id": "secsa_missing_graph",
                "type": "secsa_evolution_comparison",
                "required_paths": ["graph_path"],
                "options": {"graph_path": str(tmp_path / "missing_graph.json")},
            },
        ],
    }


def test_load_paper_suite_config_validates_schema_and_runs(tmp_path):
    path = _write_config(tmp_path, _config(tmp_path))

    config = load_paper_suite_config(path)

    assert config["name"] == "unit_suite"
    assert build_suite_plan(config)[0]["status"] == "planned"
    assert build_suite_plan(config)[1]["status"] == "skipped"
    assert build_suite_plan(config)[2]["reason"] == "missing_env:MISSING_AGENT4EDU_ROOT"
    assert build_suite_plan(config)[3]["reason"] == "missing_paths:graph_path"


def test_run_paper_suite_executes_enabled_runs_and_writes_suite_summary(tmp_path):
    path = _write_config(tmp_path, _config(tmp_path))

    summary = run_paper_suite(
        config_path=path,
        output_dir=tmp_path / "runs",
    )

    assert summary["schema_version"] == "secsa.paper_suite_result.v1"
    assert summary["n_completed"] == 1
    assert summary["n_skipped"] == 3
    assert summary["n_failed"] == 0
    assert summary["runs"][0]["summary"]["baseline"] == "majority_per_question"
    assert (tmp_path / "runs" / "majority_question" / "manifest.json").exists()
    assert (tmp_path / "runs" / "suite_summary.json").exists()


def test_run_paper_suite_can_skip_packet_artifacts(tmp_path):
    config = _config(tmp_path)
    config["runs"] = [
        {
            "id": "majority_question",
            "type": "majority_question",
            "options": {"save_packets": False},
        }
    ]
    path = _write_config(tmp_path, config)

    summary = run_paper_suite(
        config_path=path,
        output_dir=tmp_path / "runs_without_packets",
    )

    manifest_path = tmp_path / "runs_without_packets" / "majority_question" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert summary["n_completed"] == 1
    assert "packets" not in manifest["artifact_files"]
    assert not (tmp_path / "runs_without_packets" / "majority_question" / "packets.jsonl").exists()


def test_run_paper_suite_merges_existing_records_for_incremental_runs(tmp_path):
    config = _config(tmp_path)
    config["runs"] = [
        {"id": "majority_question", "type": "majority_question"},
        {"id": "majority_kc", "type": "majority_kc"},
    ]
    path = _write_config(tmp_path, config)
    output_dir = tmp_path / "incremental_runs"

    first = run_paper_suite(
        config_path=path,
        output_dir=output_dir,
        run_ids=["majority_question"],
    )
    assert first["n_completed"] == 1

    second = run_paper_suite(
        config_path=path,
        output_dir=output_dir,
        run_ids=["majority_kc"],
    )

    records = {record["id"]: record for record in second["runs"]}
    assert second["n_completed"] == 2
    assert records["majority_question"]["status"] == "completed"
    assert records["majority_question"]["preserved_from_existing"] is True
    assert records["majority_kc"]["status"] == "completed"


def test_compact_suite_summary_omits_large_nested_analysis_fields():
    summary = {
        "schema_version": "secsa.paper_suite_result.v1",
        "suite": "unit",
        "n_runs": 1,
        "n_completed": 1,
        "n_failed": 0,
        "n_skipped": 0,
        "n_planned": 0,
        "runs": [
            {
                "id": "majority_question",
                "type": "majority_question",
                "status": "completed",
                "summary": {
                    "baseline": "majority_per_question",
                    "n_eval": 10,
                    "metrics": {"correctness_accuracy": 0.7, "choice_accuracy": 0.6},
                    "groups": {"by_question": {"q1": {"n": 10}}},
                    "wrong_choice_distribution": {"true_wrong": {"counts": {"A": 5}}},
                },
            }
        ],
    }

    compact = compact_suite_summary(summary)

    run = compact["runs"][0]
    assert run["metrics"] == {"correctness_accuracy": 0.7, "choice_accuracy": 0.6}
    assert "groups" not in run
    assert "wrong_choice_distribution" not in run


def test_run_paper_suite_dry_run_only_plans_ready_runs(tmp_path):
    path = _write_config(tmp_path, _config(tmp_path))

    summary = run_paper_suite(
        config_path=path,
        output_dir=tmp_path / "dry",
        dry_run=True,
    )

    assert summary["n_planned"] == 1
    assert summary["n_completed"] == 0
    assert not (tmp_path / "dry" / "majority_question" / "manifest.json").exists()


def test_run_paper_suite_dry_run_does_not_overwrite_existing_summary(tmp_path):
    config = _config(tmp_path)
    config["runs"] = [
        {"id": "majority_question", "type": "majority_question"},
        {"id": "majority_kc", "type": "majority_kc"},
    ]
    path = _write_config(tmp_path, config)
    output_dir = tmp_path / "runs"

    run_paper_suite(config_path=path, output_dir=output_dir, run_ids=["majority_question"])
    before = json.loads((output_dir / "suite_summary.json").read_text(encoding="utf-8"))

    run_paper_suite(
        config_path=path,
        output_dir=output_dir,
        run_ids=["majority_kc"],
        dry_run=True,
    )

    after = json.loads((output_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert before["runs"][0]["status"] == "completed"
    assert after["runs"][0]["status"] == "completed"
    assert (output_dir / "suite_plan.json").exists()


def test_suite_plan_supports_alternative_env_prerequisites(tmp_path, monkeypatch):
    config = {
        "schema_version": "secsa.paper_suite.v1",
        "name": "env_alias_suite",
        "runs": [
            {
                "id": "direct_llm",
                "type": "direct_llm",
                "required_env_any": [["SECSA_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"]],
            }
        ],
    }
    monkeypatch.delenv("SECSA_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    assert build_suite_plan(config)[0]["reason"] == (
        "missing_env_any:SECSA_DEEPSEEK_API_KEY|DEEPSEEK_API_KEY"
    )

    monkeypatch.setenv("DEEPSEEK_API_KEY", "key")

    assert build_suite_plan(config)[0]["status"] == "planned"


def test_suite_plan_applies_llm_option_overrides_only_to_llm_runs(tmp_path, monkeypatch):
    graph = tmp_path / "graph.json"
    graph.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("SECSA_LLM_API_KEY", "key")

    config = {
        "schema_version": "secsa.paper_suite.v1",
        "name": "override_suite",
        "defaults": {"max_episodes": 2},
        "runs": [
            {"id": "majority_question", "type": "majority_question"},
            {
                "id": "direct_llm",
                "type": "direct_llm",
                "required_env_any": [["SECSA_LLM_API_KEY"]],
                "options": {"llm_provider": "deepseek", "llm_model": "deepseek-v4-flash"},
            },
            {
                "id": "secsa",
                "type": "secsa_evolution_comparison",
                "required_env_any": [["SECSA_LLM_API_KEY"]],
                "required_paths": ["graph_path"],
                "options": {"graph_path": str(graph), "llm_provider": "deepseek"},
            },
            {
                "id": "agent4edu",
                "type": "agent4edu_official",
                "options": {"llm_provider": "mock"},
            },
        ],
    }

    plan = build_suite_plan(
        config,
        option_overrides={
            "llm_provider": "openai",
            "llm_model": "gpt-unit",
            "llm_base_url": "https://example.test/v1",
            "llm_thinking": "disabled",
            "llm_timeout_seconds": "45",
            "llm_max_retries": "2",
        },
    )

    assert "llm_provider" not in plan[0]["options"]
    assert plan[1]["options"]["llm_provider"] == "openai"
    assert plan[1]["options"]["llm_model"] == "gpt-unit"
    assert plan[1]["options"]["llm_base_url"] == "https://example.test/v1"
    assert plan[1]["options"]["llm_thinking"] == "disabled"
    assert plan[1]["options"]["llm_timeout_seconds"] == "45"
    assert plan[1]["options"]["llm_max_retries"] == "2"
    assert plan[2]["options"]["llm_provider"] == "openai"
    assert plan[3]["options"]["llm_provider"] == "openai"
    assert plan[3]["options"]["llm_model"] == "gpt-unit"
