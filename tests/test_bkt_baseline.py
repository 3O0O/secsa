from secsa.baselines.bkt import BKTBaseline
from secsa.core.harness import AgentRunConfig, Episode, ProblemContext, StudentProfile


def _episode(
    episode_id: str,
    student_id: str,
    problem_id: str,
    choice: str,
    correct: bool,
    *,
    history=None,
    kc_names=None,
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
            kc_names=kc_names or ["KC"],
        ),
        split=split,
        ground_truth={
            "selected_choice_text": choice,
            "true_correct": correct,
        },
    )


def test_bkt_baseline_updates_mastery_from_visible_kc_history():
    train = [
        _episode("s1:1", "s1", "q1", "Beta", True),
        _episode("s2:1", "s2", "q2", "Beta", True),
        _episode("s3:1", "s3", "q3", "Alpha", False),
    ]
    test = _episode(
        "s4:1",
        "s4",
        "q4",
        "Beta",
        True,
        history=[
            {"problem_id": "q0", "kc_names": ["KC"], "true_correct": True},
            {"problem_id": "q5", "kc_names": ["Other"], "true_correct": False},
        ],
        split="test",
    )

    baseline = BKTBaseline.fit(train, p_learn=0.2)
    result = baseline.run_episode(test, AgentRunConfig(agent_name=baseline.name))

    assert result.predicted_correct is True
    assert result.predicted_choice == "Beta"
    assert result.trace["history_updates"] == 1
    assert result.metadata["predicted_correct_probability"] > 0.5


def test_bkt_baseline_selects_wrong_choice_for_low_mastery_prediction():
    train = [
        _episode("s1:1", "s1", "q1", "Beta", True),
        _episode("s2:1", "s2", "q2", "Alpha", False),
        _episode("s3:1", "s3", "q3", "Alpha", False),
    ]
    test = _episode(
        "s4:1",
        "s4",
        "q4",
        "Alpha",
        False,
        history=[
            {"problem_id": "q0", "kc_names": ["KC"], "true_correct": False},
            {"problem_id": "q5", "kc_names": ["KC"], "true_correct": False},
        ],
        split="test",
    )

    baseline = BKTBaseline.fit(train)
    result = baseline.run_episode(test, AgentRunConfig(agent_name=baseline.name))

    assert result.predicted_correct is False
    assert result.predicted_choice == "Alpha"
    assert result.trace["choice_source"] == "kc_wrong_choice"
    assert result.metadata["predicted_correct_probability"] < 0.5
