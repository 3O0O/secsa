from secsa.baselines.majority import MajorityKCBaseline, MajorityQuestionBaseline
from secsa.core.harness import AgentRunConfig, Episode, ProblemContext, StudentProfile
from secsa.evaluation.dbe import evaluate_dbe_response
from secsa.evaluation.metrics import aggregate_packets


def _episode(episode_id: str, problem_id: str, choice: str, correct: bool, split: str = "train") -> Episode:
    return Episode(
        episode_id=episode_id,
        student_profile=StudentProfile(student_id=episode_id.split(":")[0]),
        problem_context=ProblemContext(
            problem_id=problem_id,
            problem_text="Question text",
            choices=[
                {"id": "A", "text": "Tuple", "is_correct": False},
                {"id": "B", "text": "Set", "is_correct": True},
            ],
            kc_names=["Set"],
        ),
        split=split,
        ground_truth={
            "selected_choice_text": choice,
            "true_correct": correct,
        },
    )


def test_majority_baseline_runs_through_dbe_evaluator():
    train = [
        _episode("s1:1", "q1", "Set", True),
        _episode("s2:1", "q1", "Set", True),
        _episode("s3:1", "q1", "Tuple", False),
    ]
    test = [_episode("s4:1", "q1", "Set", True, split="test")]

    baseline = MajorityQuestionBaseline.fit(train)
    result = baseline.run_episode(test[0], AgentRunConfig(agent_name=baseline.name))
    packet = evaluate_dbe_response(test[0], result)
    summary = aggregate_packets([packet])

    assert result.predicted_correct is True
    assert result.predicted_choice == "Set"
    assert result.metadata["predicted_correct_probability"] == 2 / 3
    assert packet.metrics["choice_accuracy"] == 1.0
    assert summary["metrics"]["correctness_accuracy"] == 1.0


def test_majority_kc_baseline_generalizes_across_questions_with_same_kc():
    train = [
        _episode("s1:1", "q1", "Set", True),
        _episode("s2:1", "q2", "Set", True),
        _episode("s3:1", "q3", "Tuple", False),
    ]
    test = [_episode("s4:1", "q99", "Set", True, split="test")]

    baseline = MajorityKCBaseline.fit(train)
    result = baseline.run_episode(test[0], AgentRunConfig(agent_name=baseline.name))

    assert result.predicted_correct is True
    assert result.predicted_choice == "Set"
    assert result.metadata["predicted_correct_probability"] == 2 / 3
    assert result.trace["source"] == "kc_majority"
