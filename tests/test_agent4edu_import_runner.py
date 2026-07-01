import json

from experiments.import_agent4edu_results import evaluate_agent4edu_results


def test_agent4edu_import_runner_evaluates_matching_episode(tmp_path):
    output_path = tmp_path / "actions.json"
    output_path.write_text(
        json.dumps(
            [
                {
                    "episode_id": "2:2882:q_188",
                    "predicted_correct": True,
                    "predicted_choice": "The final answer is User security clearance and Data classification.",
                }
            ]
        ),
        encoding="utf-8",
    )

    result = evaluate_agent4edu_results(
        results_path=output_path,
        max_episodes=50,
    )

    assert result["summary"]["baseline"] == "agent4edu"
    assert result["summary"]["n_imported_results"] == 1
    assert result["summary"]["n_matched"] == 1
    assert result["packets"][0]["run_result"]["agent_name"] == "agent4edu"
    assert result["packets"][0]["run_result"]["predicted_choice"] == "C"
    assert result["packets"][0]["run_result"]["metadata"]["choice_selection"]["method"] == "text_containment"


def test_agent4edu_import_runner_reads_official_result_directory(tmp_path):
    student_dir = tmp_path / "student_0"
    student_dir.mkdir()
    (student_dir / "actions.json").write_text(
        json.dumps(
            [
                {"exercise_id": "q_history", "parsed_response": {"task4": "Yes"}},
                {
                    "exercise_id": "2:2882:q_188",
                    "parsed_response": {
                        "task3": "User security clearance and Data classification",
                        "task4": "Yes",
                    },
                },
            ]
        ),
        encoding="utf-8",
    )

    result = evaluate_agent4edu_results(
        results_path=tmp_path,
        max_episodes=50,
    )

    assert result["summary"]["n_imported_results"] == 2
    assert result["summary"]["n_matched"] == 1
    assert result["summary"]["n_unmatched"] == 1
