import json

from experiments.build_paper_tables import build_paper_tables, write_paper_tables
from secsa.core.artifacts import write_run_bundle, write_named_artifact_bundle, write_json


def _metric_summary(method_name):
    key = "baseline" if method_name.startswith("majority") else "agent"
    return {
        "dataset": "dbe_kt22",
        key: method_name,
        "n_episodes": 20,
        "n_eval": 5,
        "metrics": {
            "correctness_accuracy": 0.6,
            "macro_f1": 0.55,
            "auc": 0.7,
            "brier_score": 0.2,
            "expected_calibration_error": 0.1,
            "choice_accuracy": 0.4,
            "has_correctness_prediction": 1.0,
            "has_correctness_probability": 1.0,
            "has_choice_prediction": 1.0,
            "true_correct": 0.5,
        },
        "wrong_choice_distribution": {"js_divergence": 0.25},
    }


def test_build_paper_tables_reads_embedded_and_manifest_summaries(tmp_path):
    suite_dir = tmp_path / "suite"
    embedded_summary = _metric_summary("majority_per_question")
    manifest_summary = _metric_summary("majority_per_kc")
    write_run_bundle(
        suite_dir / "majority_kc",
        summary=manifest_summary,
        packets=[],
    )
    suite_summary = {
        "schema_version": "secsa.paper_suite_result.v1",
        "suite": "unit_suite",
        "output_dir": str(suite_dir),
        "runs": [
            {
                "id": "majority_question",
                "type": "majority_question",
                "status": "completed",
                "reason": "",
                "summary": embedded_summary,
            },
            {
                "id": "majority_kc",
                "type": "majority_kc",
                "status": "completed",
                "reason": "",
                "run_dir": str(suite_dir / "majority_kc"),
            },
            {
                "id": "agent4edu",
                "type": "agent4edu_official",
                "status": "skipped",
                "reason": "missing_env:AGENT4EDU_ROOT",
            },
        ],
    }
    suite_path = write_json(suite_dir / "suite_summary.json", suite_summary)

    tables = build_paper_tables(suite_path)

    assert tables["schema_version"] == "secsa.paper_tables.v1"
    assert tables["main_comparison"][0]["method"] == "majority_per_question"
    assert tables["main_comparison"][0]["correctness_accuracy"] == 0.6
    assert tables["main_comparison"][0]["macro_f1"] == 0.55
    assert tables["main_comparison"][1]["method"] == "majority_per_kc"
    assert tables["main_comparison"][2]["status"] == "skipped"
    assert tables["deltas"] == []


def test_build_paper_tables_splits_secsa_evolution_comparison(tmp_path):
    suite_dir = tmp_path / "suite"
    comparison_summary = {
        "dataset": "dbe_kt22",
        "agent": "secsa_static_vs_evolving",
        "n_episodes": 20,
        "n_eval": 5,
        "static": {
            "n": 5,
            "metrics": {"correctness_accuracy": 0.4, "macro_f1": 0.3, "choice_accuracy": 0.2},
            "wrong_choice_distribution": {"js_divergence": 0.5},
        },
        "evolving": {
            "n": 5,
            "metrics": {"correctness_accuracy": 0.6, "macro_f1": 0.5, "choice_accuracy": 0.4},
            "wrong_choice_distribution": {"js_divergence": 0.3},
        },
        "delta_metrics": {"correctness_accuracy": 0.2, "macro_f1": 0.2, "choice_accuracy": 0.2},
        "delta_wrong_choice_js_divergence": -0.2,
        "n_evolution_updates": 5,
    }
    write_named_artifact_bundle(
        suite_dir / "secsa_static_vs_evolving",
        summary=comparison_summary,
        jsonl_artifacts={"static_packets": [], "evolving_packets": [], "evolution_packets": []},
    )
    suite_path = write_json(
        suite_dir / "suite_summary.json",
        {
            "schema_version": "secsa.paper_suite_result.v1",
            "suite": "unit_suite",
            "output_dir": str(suite_dir),
            "runs": [
                {
                    "id": "secsa_static_vs_evolving",
                    "type": "secsa_evolution_comparison",
                    "status": "completed",
                    "reason": "",
                    "run_dir": str(suite_dir / "secsa_static_vs_evolving"),
                }
            ],
        },
    )

    tables = build_paper_tables(suite_path)

    assert [row["method"] for row in tables["main_comparison"]] == ["secsa_static", "secsa_evolving"]
    assert tables["main_comparison"][1]["n_evolution_updates"] == 5
    assert tables["deltas"][0]["delta_correctness_accuracy"] == 0.2
    assert tables["deltas"][0]["delta_macro_f1"] == 0.2
    assert tables["deltas"][0]["delta_wrong_choice_js_divergence"] == -0.2


def test_write_paper_tables_creates_json_csv_and_markdown(tmp_path):
    tables = {
        "schema_version": "secsa.paper_tables.v1",
        "suite": "unit_suite",
        "source_suite_summary": "suite_summary.json",
        "main_comparison": [
            {
                "suite": "unit_suite",
                "run_id": "majority_question",
                "method": "majority_per_question",
                "status": "completed",
                "reason": "",
                "dataset": "dbe_kt22",
                "n_eval": 5,
                "n_episodes": 20,
                "correctness_accuracy": 0.6,
                "correctness_accuracy_ci_low": 0.5,
                "correctness_accuracy_ci_high": 0.7,
                "macro_f1": 0.55,
                "macro_f1_ci_low": 0.45,
                "macro_f1_ci_high": 0.65,
                "auc": 0.7,
                "auc_ci_low": 0.6,
                "auc_ci_high": 0.8,
                "brier_score": 0.2,
                "brier_score_ci_low": 0.1,
                "brier_score_ci_high": 0.3,
                "expected_calibration_error": 0.1,
                "expected_calibration_error_ci_low": 0.05,
                "expected_calibration_error_ci_high": 0.15,
                "choice_accuracy": 0.4,
                "choice_accuracy_ci_low": 0.3,
                "choice_accuracy_ci_high": 0.5,
                "has_correctness_prediction": 1.0,
                "has_correctness_probability": 1.0,
                "has_choice_prediction": 1.0,
                "true_correct_rate": 0.5,
                "wrong_choice_js_divergence": 0.25,
                "n_evolution_updates": "",
                "manifest": "",
            }
        ],
        "deltas": [],
        "significance": [
            {
                "suite": "unit_suite",
                "metric": "correctness_accuracy",
                "left_run_id": "a",
                "right_run_id": "b",
                "left_method": "A",
                "right_method": "B",
                "n_pairs": 2,
                "left_mean": 0.5,
                "right_mean": 1.0,
                "difference": 0.5,
                "difference_ci_low": 0.0,
                "difference_ci_high": 1.0,
                "p_value": 0.5,
            }
        ],
    }

    paths = write_paper_tables(tmp_path / "tables", tables)

    assert json.loads(paths["tables_json"].read_text(encoding="utf-8"))["suite"] == "unit_suite"
    assert "majority_per_question" in paths["main_csv"].read_text(encoding="utf-8")
    assert "paired_significance.csv" in str(paths["significance_csv"])
    assert "Main Comparison" in paths["markdown"].read_text(encoding="utf-8")


def test_build_paper_tables_adds_ci_and_paired_significance_from_packets(tmp_path):
    suite_dir = tmp_path / "suite"
    summary_a = _metric_summary("majority_per_question")
    summary_b = _metric_summary("majority_per_kc")
    packets_a = [
        {"episode": {"episode_id": "e1"}, "metrics": {"true_correct": 1.0, "predicted_correct": 1.0, "predicted_correct_probability": 0.9, "correctness_accuracy": 1.0, "choice_accuracy": 1.0}},
        {"episode": {"episode_id": "e2"}, "metrics": {"true_correct": 0.0, "predicted_correct": 1.0, "predicted_correct_probability": 0.7, "correctness_accuracy": 0.0, "choice_accuracy": 0.0}},
    ]
    packets_b = [
        {"episode": {"episode_id": "e1"}, "metrics": {"true_correct": 1.0, "predicted_correct": 1.0, "predicted_correct_probability": 0.9, "correctness_accuracy": 1.0, "choice_accuracy": 1.0}},
        {"episode": {"episode_id": "e2"}, "metrics": {"true_correct": 0.0, "predicted_correct": 0.0, "predicted_correct_probability": 0.2, "correctness_accuracy": 1.0, "choice_accuracy": 1.0}},
    ]
    write_run_bundle(suite_dir / "majority_question", summary=summary_a, packets=packets_a)
    write_run_bundle(suite_dir / "majority_kc", summary=summary_b, packets=packets_b)
    suite_path = write_json(
        suite_dir / "suite_summary.json",
        {
            "schema_version": "secsa.paper_suite_result.v1",
            "suite": "unit_suite",
            "output_dir": str(suite_dir),
            "runs": [
                {"id": "majority_question", "type": "majority_question", "status": "completed", "reason": "", "run_dir": str(suite_dir / "majority_question")},
                {"id": "majority_kc", "type": "majority_kc", "status": "completed", "reason": "", "run_dir": str(suite_dir / "majority_kc")},
            ],
        },
    )

    tables = build_paper_tables(suite_path, bootstrap_samples=30, random_seed=3)

    assert tables["main_comparison"][0]["correctness_accuracy_ci_low"] is not None
    assert tables["main_comparison"][0]["macro_f1_ci_high"] is not None
    assert tables["significance"][0]["n_pairs"] == 2
    assert tables["significance"][0]["right_method"] == "majority_per_kc"


def test_build_paper_tables_can_skip_packet_statistics(tmp_path):
    suite_dir = tmp_path / "suite"
    summary = _metric_summary("majority_per_question")
    write_run_bundle(suite_dir / "majority_question", summary=summary, packets=[{"episode_id": "e1"}])
    (suite_dir / "majority_question" / "packets.jsonl").write_text("not-json\n", encoding="utf-8")
    suite_path = write_json(
        suite_dir / "suite_summary.json",
        {
            "schema_version": "secsa.paper_suite_result.v1",
            "suite": "unit_suite",
            "output_dir": str(suite_dir),
            "runs": [
                {
                    "id": "majority_question",
                    "type": "majority_question",
                    "status": "completed",
                    "reason": "",
                    "run_dir": str(suite_dir / "majority_question"),
                }
            ],
        },
    )

    tables = build_paper_tables(suite_path, use_packet_statistics=False)

    row = tables["main_comparison"][0]
    assert row["correctness_accuracy"] == 0.6
    assert row["correctness_accuracy_ci_low"] is None
    assert tables["significance"] == []
