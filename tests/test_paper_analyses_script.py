import json

from experiments.build_paper_analyses import (
    build_paper_analyses,
    build_suite_paper_analyses,
    write_paper_analyses,
)
from secsa.core.artifacts import write_json, write_named_artifact_bundle


def test_build_paper_analyses_reads_run_manifest(tmp_path):
    run_dir = tmp_path / "run"
    packet = {
        "episode": {
            "episode_id": "e1",
            "student_profile": {"student_id": "s1"},
            "problem_context": {"problem_id": "q1", "kc_names": ["KC"]},
        },
        "run_result": {
            "predicted_choice": "A",
            "final_answer": "A",
            "trace": {
                "execution_steps": [{"skill_id": "L3_1", "p_slip": 0.8, "slipped": True}],
                "working_memory": {"cognitive_load": 0.2},
            },
        },
        "metrics": {"has_choice_prediction": 1.0, "true_correct": 0.0},
        "trace_quality": {"true_choice_id": "B"},
    }
    evolution_packet = {
        "evaluation_packet": {"episode": {"episode_id": "e1"}},
        "update_summary": {
            "evolution_records": {
                "model": {"changes": [{"node_id": "L3_1", "delta": -1.0}]}
            }
        },
    }
    write_named_artifact_bundle(
        run_dir,
        summary={"dataset": "dbe_kt22", "agent": "unit", "n_eval": 1},
        jsonl_artifacts={
            "evolving_packets": [packet],
            "evolution_packets": [evolution_packet],
        },
    )

    analyses = build_paper_analyses(run_dir=run_dir, max_cases=3)
    paths = write_paper_analyses(tmp_path / "analysis", analyses)

    assert analyses["trace_analysis"][0]["artifact"] == "evolving_packets"
    assert analyses["evolution_analysis"][0]["total_model_updates"] == 1
    assert analyses["qualitative_cases"][0]["episode_id"] == "e1"
    saved = json.loads(paths["analyses_json"].read_text(encoding="utf-8"))
    assert saved["schema_version"] == "secsa.paper_analyses.v1"
    assert paths["trace_csv"].exists()
    assert paths["evolution_timeline_csv"].exists()
    assert paths["skipped_artifacts_csv"].exists()


def test_build_paper_analyses_skips_artifacts_over_size_limit(tmp_path):
    run_dir = tmp_path / "run"
    packet = {
        "episode": {"episode_id": "e1"},
        "run_result": {"trace": {}},
        "metrics": {},
        "trace_quality": {},
    }
    write_named_artifact_bundle(
        run_dir,
        summary={"dataset": "dbe_kt22", "agent": "unit", "n_eval": 1},
        jsonl_artifacts={"packets": [packet]},
    )

    analyses = build_paper_analyses(
        run_dir=run_dir,
        max_cases=3,
        max_artifact_mb=0.000001,
    )

    assert analyses["trace_analysis"] == []
    assert analyses["qualitative_cases"] == []
    assert analyses["skipped_artifacts"][0]["artifact"] == "packets"
    assert analyses["skipped_artifacts"][0]["reason"] == "artifact_too_large"


def test_build_suite_paper_analyses_reads_completed_manifests(tmp_path):
    run_dir = tmp_path / "suite" / "secsa"
    packet = {
        "episode": {
            "episode_id": "e1",
            "student_profile": {"student_id": "s1"},
            "problem_context": {"problem_id": "q1", "kc_names": ["KC"]},
        },
        "run_result": {
            "predicted_choice": "A",
            "final_answer": "A",
            "trace": {
                "execution_steps": [{"skill_id": "L3_1", "p_slip": 0.8, "slipped": True}],
                "working_memory": {"cognitive_load": 0.2},
            },
        },
        "metrics": {"has_choice_prediction": 1.0, "true_correct": 0.0},
        "trace_quality": {"true_choice_id": "B"},
    }
    paths = write_named_artifact_bundle(
        run_dir,
        summary={"dataset": "dbe_kt22", "agent": "unit", "n_eval": 1},
        jsonl_artifacts={"packets": [packet]},
    )
    suite_summary_path = write_json(
        tmp_path / "suite" / "suite_summary.json",
        {
            "schema_version": "secsa.paper_suite_result.v1",
            "suite": "suite",
            "output_dir": str(tmp_path / "suite"),
            "runs": [
                {
                    "id": "secsa",
                    "type": "secsa_evolution_comparison",
                    "status": "completed",
                    "manifest": str(paths["manifest"]),
                },
                {"id": "agent4edu", "type": "agent4edu_official", "status": "skipped"},
            ],
        },
    )

    analyses = build_suite_paper_analyses(suite_summary_path=suite_summary_path, max_cases=2)

    assert analyses["schema_version"] == "secsa.paper_suite_analyses.v1"
    assert analyses["trace_analysis"][0]["run_id"] == "secsa"
    assert analyses["qualitative_cases"][0]["run_type"] == "secsa_evolution_comparison"
    assert analyses["runs"][1]["status"] == "skipped"
