from __future__ import annotations

import sys
from pathlib import Path

from experiments.audit_paper_readiness import audit_paper_readiness
from secsa.core.artifacts import write_json


def _touch_all(directory: Path, filenames: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        (directory / filename).write_text("ok\n", encoding="utf-8")


def _completed_run(run_id: str, summary: dict | None = None):
    return {
        "id": run_id,
        "type": run_id,
        "status": "completed",
        "summary": summary or {
            "n": 100,
            "n_eval": 100,
            "metrics": {
                "has_choice_prediction": 1.0,
                "has_correctness_prediction": 1.0,
            }
        },
    }


def _completed_ablation_run(ablation_id: str, n: int = 100, coverage: float = 1.0):
    metrics = {
        "has_choice_prediction": coverage,
        "has_correctness_prediction": coverage,
    }
    return {
        "id": ablation_id,
        "status": "completed",
        "summary": {
            "n_eval": n,
            "static": {"n": n, "metrics": dict(metrics)},
            "evolving": {"n": n, "metrics": dict(metrics)},
        },
    }


def test_paper_readiness_audit_passes_complete_artifacts(tmp_path):
    suite_dir = tmp_path / "main"
    ablation_dir = tmp_path / "ablations"
    suite_summary = write_json(
        suite_dir / "suite_summary.json",
        {
            "schema_version": "secsa.paper_suite_result.v1",
            "suite": "unit",
            "runs": [
                _completed_run("majority_question"),
                _completed_run("majority_kc"),
                _completed_run("irt_rasch"),
                _completed_run("bkt"),
                _completed_run("direct_llm"),
                _completed_run(
                    "agent4edu_official",
                    {
                        "n": 100,
                        "n_eval": 100,
                        "n_matched": 100,
                        "llm_provider": "deepseek",
                        "metrics": {
                            "has_choice_prediction": 1.0,
                            "has_correctness_prediction": 1.0,
                        },
                    },
                ),
                _completed_run(
                    "secsa_static_vs_evolving",
                    {
                        "static": {
                            "n": 100,
                            "metrics": {
                                "has_choice_prediction": 1.0,
                                "has_correctness_prediction": 1.0,
                            }
                        },
                        "evolving": {
                            "n": 100,
                            "metrics": {
                                "has_choice_prediction": 1.0,
                                "has_correctness_prediction": 1.0,
                            }
                        },
                    },
                ),
            ],
        },
    )
    _touch_all(
        suite_dir / "tables",
        ["paper_tables.json", "main_comparison.csv", "paper_tables.md", "paired_significance.csv"],
    )
    _touch_all(
        suite_dir / "analyses",
        [
            "paper_analyses.json",
            "trace_analysis.csv",
            "qualitative_cases.jsonl",
            "evolution_analysis.csv",
            "evolution_timeline.csv",
        ],
    )
    ablation_summary = write_json(
        ablation_dir / "ablation_summary.json",
        {
            "schema_version": "secsa.ablation_suite.v1",
            "agent": "secsa_ablation_suite",
            "runs": [
                _completed_ablation_run("full"),
                _completed_ablation_run("no_episodic_memory"),
                _completed_ablation_run("no_negative_strategies"),
                _completed_ablation_run("no_working_memory_decay"),
                _completed_ablation_run("no_trigger_hybrid_matching"),
            ],
        },
    )
    _touch_all(
        ablation_dir / "tables",
        ["ablation_tables.json", "ablation_comparison.csv", "ablation_tables.md"],
    )
    agent4edu_root = tmp_path / "Agent4Edu"
    cache_dir = tmp_path / "cache"
    (agent4edu_root / "Code").mkdir(parents=True)
    (agent4edu_root / "Code" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    cache_dir.mkdir()

    audit = audit_paper_readiness(
        suite_summary_path=suite_summary,
        ablation_summary_path=ablation_summary,
        env={
            "SECSA_DEEPSEEK_API_KEY": "key",
            "AGENT4EDU_ROOT": str(agent4edu_root),
            "AGENT4EDU_LLM_PROVIDER": "deepseek",
            "AGENT4EDU_PYTHON": sys.executable,
            "SECSA_CACHE_DIR": str(cache_dir),
        },
    )

    assert audit["ready"] is True
    assert audit["n_failed"] == 0


def test_paper_readiness_audit_reports_missing_prerequisites(tmp_path):
    audit = audit_paper_readiness(
        suite_summary_path=tmp_path / "missing_suite.json",
        ablation_summary_path=tmp_path / "missing_ablation.json",
        env={},
    )

    assert audit["ready"] is False
    failed_names = {item["name"] for item in audit["critical_failures"]}
    assert "llm_credentials_configured" in failed_names
    assert "agent4edu_root_exists" in failed_names
    assert "agent4edu_entrypoint_exists" in failed_names
    assert "agent4edu_llm_provider_configured" in failed_names
    assert "agent4edu_python_configured" in failed_names
    assert "main_suite_summary_exists" in failed_names


def test_paper_readiness_audit_accepts_provider_specific_llm_key(tmp_path):
    audit = audit_paper_readiness(
        suite_summary_path=tmp_path / "missing_suite.json",
        ablation_summary_path=tmp_path / "missing_ablation.json",
        env={"SECSA_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "key"},
    )

    failed_names = {item["name"] for item in audit["critical_failures"]}
    assert "llm_credentials_configured" not in failed_names


def test_paper_readiness_audit_rejects_tiny_completed_smoke(tmp_path):
    suite_dir = tmp_path / "main"
    suite_summary = write_json(
        suite_dir / "suite_summary.json",
        {
            "schema_version": "secsa.paper_suite_result.v1",
            "suite": "tiny",
            "runs": [
                _completed_run("majority_question", {"n": 1, "n_eval": 1, "metrics": {}}),
                _completed_run("majority_kc", {"n": 1, "n_eval": 1, "metrics": {}}),
                _completed_run("irt_rasch", {"n": 1, "n_eval": 1, "metrics": {}}),
                _completed_run("bkt", {"n": 1, "n_eval": 1, "metrics": {}}),
                _completed_run("direct_llm", {"n": 1, "n_eval": 1, "metrics": {}}),
                _completed_run(
                    "agent4edu_official",
                    {"n": 1, "n_eval": 100, "n_matched": 1, "metrics": {}},
                ),
                _completed_run(
                    "secsa_static_vs_evolving",
                    {"static": {"n": 1, "metrics": {}}, "evolving": {"n": 1, "metrics": {}}},
                ),
            ],
        },
    )
    ablation_summary = write_json(
        tmp_path / "ablations" / "ablation_summary.json",
        {
            "schema_version": "secsa.ablation_suite.v1",
            "agent": "secsa_ablation_suite",
            "runs": [
                _completed_ablation_run("full", n=1, coverage=0.0),
                _completed_ablation_run("no_episodic_memory", n=1, coverage=0.0),
                _completed_ablation_run("no_negative_strategies", n=1, coverage=0.0),
                _completed_ablation_run("no_working_memory_decay", n=1, coverage=0.0),
                _completed_ablation_run("no_trigger_hybrid_matching", n=1, coverage=0.0),
            ],
        },
    )

    audit = audit_paper_readiness(
        suite_summary_path=suite_summary,
        ablation_summary_path=ablation_summary,
        min_eval_episodes=100,
        env={
            "SECSA_DEEPSEEK_API_KEY": "key",
            "AGENT4EDU_ROOT": str(tmp_path),
            "AGENT4EDU_PYTHON": sys.executable,
            "SECSA_CACHE_DIR": str(tmp_path),
        },
    )

    failed_names = {item["name"] for item in audit["critical_failures"]}
    assert "main_run_min_eval:majority_question" in failed_names
    assert "agent4edu_match_coverage" in failed_names
    assert "ablation_min_eval:full:static" in failed_names
    assert "prediction_coverage:ablation:full:evolving" in failed_names
