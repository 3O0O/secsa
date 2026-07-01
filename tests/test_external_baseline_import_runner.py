import json

from experiments.import_external_baseline_results import import_external_baseline_results
from secsa.core.harness import Episode, ProblemContext, StudentProfile


def _episode(episode_id: str, split: str = "test") -> Episode:
    return Episode(
        episode_id=episode_id,
        student_profile=StudentProfile(student_id="s1"),
        problem_context=ProblemContext(
            problem_id="q1",
            problem_text="Pick beta.",
            choices=[
                {"id": "A", "text": "Alpha", "is_correct": False},
                {"id": "B", "text": "Beta", "is_correct": True},
            ],
            kc_names=["KC"],
        ),
        split=split,
        ground_truth={"true_correct": True, "selected_choice_text": "Beta"},
    )


def test_import_external_baseline_results_matches_episode_predictions(tmp_path):
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        json.dumps(
            {
                "episode_id": "s1:q1",
                "predicted_correct": True,
                "predicted_choice": "Beta",
                "predicted_correct_probability": 0.8,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = import_external_baseline_results(
        predictions_path=predictions_path,
        baseline_name="external_agent",
        episodes=[_episode("s1:q0", split="train"), _episode("s1:q1", split="test")],
    )

    assert result["summary"]["baseline"] == "external_agent"
    assert result["summary"]["n_eval"] == 1
    assert result["summary"]["n_matched"] == 1
    assert result["summary"]["metrics"]["choice_accuracy"] == 1.0
    assert result["packets"][0]["run_result"]["agent_name"] == "external_agent"
