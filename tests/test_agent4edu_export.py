import json

from secsa.baselines.agent4edu import (
    AGENT4EDU_CASES_FILE,
    AGENT4EDU_TRUTH_FILE,
    agent4edu_record_to_run_result,
    export_agent4edu_dataset,
    import_agent4edu_results,
)
from secsa.core.harness import Episode, ProblemContext, StudentProfile


def _episode(episode_id: str, split: str, correct: bool = True):
    return Episode(
        episode_id=episode_id,
        student_profile=StudentProfile(student_id=episode_id.split(":")[0]),
        problem_context=ProblemContext(
            problem_id="q1",
            problem_text="A collection of distinct elements is a ____.",
            choices=[
                {"id": "A", "text": "Tuple", "is_correct": False},
                {"id": "B", "text": "Set", "is_correct": True},
            ],
            kc_names=["Set"],
        ),
        split=split,
        ground_truth={"true_correct": correct, "selected_choice_text": "Set" if correct else "Tuple"},
        metadata={"interaction_id": episode_id.split(":")[1]},
    )


def test_export_agent4edu_dataset_writes_logs_profiles_and_cases(tmp_path):
    train = [_episode("s1:i1:q1", "train")]
    eval_episodes = [_episode("s1:i2:q1", "test", correct=False)]

    paths = export_agent4edu_dataset(train, eval_episodes, tmp_path)

    stu_logs = json.loads(paths["stu_logs"].read_text(encoding="utf-8"))
    profile = json.loads(paths["profile"].read_text(encoding="utf-8"))
    know_name = json.loads(paths["know_name_list"].read_text(encoding="utf-8"))
    know_course = json.loads(paths["know_course_list"].read_text(encoding="utf-8"))
    kcg = json.loads(paths["kcg"].read_text(encoding="utf-8"))
    official_logs = json.loads(paths["official_stu_logs"].read_text(encoding="utf-8"))
    official_profile = json.loads(paths["official_profile"].read_text(encoding="utf-8"))
    official_index = (paths["official_eval_index"]).read_text(encoding="utf-8").strip()
    case_line = (tmp_path / AGENT4EDU_CASES_FILE).read_text(encoding="utf-8").strip()
    truth_line = (tmp_path / AGENT4EDU_TRUTH_FILE).read_text(encoding="utf-8").strip()
    case = json.loads(case_line)
    truth = json.loads(truth_line)

    assert stu_logs[0]["user_id"] == "s1"
    assert stu_logs[0]["logs"][0]["score"] == 1
    assert profile["s1"].split("\t")[0] == "s1"
    assert know_name["Set"] == 0
    assert know_course["Set"] == "database systems"
    assert kcg == []
    assert official_logs[0]["user_id"] == "0"
    assert official_logs[0]["logs"][-1]["exer_id"] == "s1:i2:q1"
    assert official_logs[0]["logs"][-1]["score"] == 0
    assert official_logs[0]["logs"][-1]["exer_answer"] == ""
    assert official_profile["0"].split("\t")[0] == "0"
    assert json.loads(official_index)["target_episode_id"] == "s1:i2:q1"
    assert "score" not in case["target"]
    assert case["target"]["exer_analysis"] == ""
    assert "ground_truth" not in case
    assert truth["ground_truth"]["true_correct"] is False
    assert paths["manifest"].exists()


def test_import_agent4edu_results_converts_records_to_harness_results(tmp_path):
    output_path = tmp_path / "actions.json"
    output_path.write_text(
        json.dumps(
            {
                "actions": [
                    {
                        "episode_id": "s1:i2:q1",
                        "predicted_correct": "false",
                        "selected_choice": "Tuple",
                        "reasoning": "The learner selected Tuple.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = import_agent4edu_results(output_path)[0]
    direct = agent4edu_record_to_run_result(
        {
            "episode_id": "s2:i1:q2",
            "score": 1,
            "answer": "Set",
        }
    )

    assert result.episode_id == "s1:i2:q1"
    assert result.predicted_correct is False
    assert result.predicted_choice == "Tuple"
    assert result.runtime["status"] == "imported"
    assert direct.predicted_correct is True
    assert direct.final_answer == "Set"


def test_import_agent4edu_official_action_output():
    result = agent4edu_record_to_run_result(
        {
            "exercise_id": "s1:i2:q1",
            "parsed_response": {
                "task3": "The answer is Tuple.",
                "task4": "No",
            },
            "task_scores": {"task4": 1},
        }
    )

    assert result.episode_id == "s1:i2:q1"
    assert result.predicted_correct is False
    assert result.predicted_choice == "The answer is Tuple."


def test_import_agent4edu_results_reads_official_result_directory(tmp_path):
    student_dir = tmp_path / "student_0"
    student_dir.mkdir()
    (student_dir / "actions.json").write_text(
        json.dumps(
            [
                {"exercise_id": "q_history", "parsed_response": {"task4": "Yes"}},
                {"exercise_id": "s1:i2:q1", "parsed_response": {"task3": "Tuple", "task4": "No"}},
            ]
        ),
        encoding="utf-8",
    )

    results = import_agent4edu_results(tmp_path)

    assert [result.episode_id for result in results] == ["q_history", "s1:i2:q1"]
