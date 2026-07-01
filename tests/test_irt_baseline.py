from secsa.baselines.irt import RaschIRTBaseline
from secsa.core.harness import AgentRunConfig, Episode, ProblemContext, StudentProfile
from secsa.evaluation.dbe import evaluate_dbe_response


def _episode(
    episode_id: str,
    student_id: str,
    problem_id: str,
    choice: str,
    correct: bool,
    *,
    history=None,
    choices=None,
    split: str = "train",
) -> Episode:
    return Episode(
        episode_id=episode_id,
        student_profile=StudentProfile(student_id=student_id, history=history or []),
        problem_context=ProblemContext(
            problem_id=problem_id,
            problem_text="Question text",
            choices=choices
            or [
                {"id": "A", "text": "Alpha", "is_correct": False},
                {"id": "B", "text": "Beta", "is_correct": True},
            ],
            kc_names=["KC"],
        ),
        split=split,
        ground_truth={
            "selected_choice_text": choice,
            "true_correct": correct,
        },
    )


def test_rasch_irt_uses_visible_history_and_train_choices_without_current_answer_leak():
    train = [
        _episode("s1:1", "s1", "q1", "Beta", True),
        _episode("s2:1", "s2", "q1", "Beta", True),
        _episode("s3:1", "s3", "q1", "Alpha", False),
    ]
    test = _episode(
        "s4:1",
        "s4",
        "q1",
        "Beta",
        True,
        history=[
            {"problem_id": "q0", "true_correct": True},
            {"problem_id": "q2", "true_correct": True},
        ],
        choices=[
            {"id": "A", "text": "Alpha", "is_correct": True},
            {"id": "B", "text": "Beta", "is_correct": False},
        ],
        split="test",
    )

    baseline = RaschIRTBaseline.fit(train)
    result = baseline.run_episode(test, AgentRunConfig(agent_name=baseline.name))
    packet = evaluate_dbe_response(test, result)

    assert result.predicted_correct is True
    assert result.predicted_choice == "Beta"
    assert result.trace["ability_source"] == "visible_history"
    assert result.trace["choice_source"] == "question_correct_choice"
    assert result.metadata["predicted_correct_probability"] > 0.5
    assert packet.metrics["choice_accuracy"] == 1.0


def test_rasch_irt_selects_train_wrong_choice_for_low_ability_prediction():
    train = [
        _episode("s1:1", "s1", "q1", "Beta", True),
        _episode("s2:1", "s2", "q1", "Alpha", False),
        _episode("s3:1", "s3", "q1", "Alpha", False),
    ]
    test = _episode(
        "s4:1",
        "s4",
        "q1",
        "Alpha",
        False,
        history=[
            {"problem_id": "q0", "true_correct": False},
            {"problem_id": "q2", "true_correct": False},
        ],
        split="test",
    )

    baseline = RaschIRTBaseline.fit(train)
    result = baseline.run_episode(test, AgentRunConfig(agent_name=baseline.name))

    assert result.predicted_correct is False
    assert result.predicted_choice == "Alpha"
    assert result.trace["choice_source"] == "question_wrong_choice"
    assert result.metadata["predicted_correct_probability"] < 0.5
