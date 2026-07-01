from secsa.core.harness import AgentRunResult, Episode, ProblemContext, StudentProfile
from secsa.evaluation.dbe import evaluate_dbe_response, resolve_choice


def _episode() -> Episode:
    return Episode(
        episode_id="s1:q1",
        student_profile=StudentProfile(student_id="s1"),
        problem_context=ProblemContext(
            problem_id="q1",
            problem_text="A collection of distinct elements is a ____.",
            choices=[
                {"id": "A", "text": "Tuple", "is_correct": False},
                {"id": "B", "text": "Set", "is_correct": True},
            ],
        ),
        split="test",
        ground_truth={
            "true_correct": True,
            "selected_choice_text": "Set",
        },
    )


def test_resolve_choice_by_id_or_text():
    episode = _episode()
    assert resolve_choice("B", episode.problem_context.choices)["text"] == "Set"
    assert resolve_choice("set", episode.problem_context.choices)["id"] == "B"


def test_evaluate_dbe_response_scores_correctness_and_choice():
    episode = _episode()
    result = AgentRunResult(
        episode_id=episode.episode_id,
        agent_name="unit",
        predicted_correct=True,
        predicted_choice="B",
    )

    packet = evaluate_dbe_response(episode, result)

    assert packet.metrics["correctness_accuracy"] == 1.0
    assert packet.metrics["choice_accuracy"] == 1.0
    assert packet.metrics["predicted_choice_is_correct"] == 1.0
    assert packet.trace_quality["predicted_choice_id"] == "B"
    assert packet.trace_quality["predicted_choice_text"] == "Set"


def test_evaluate_dbe_response_derives_correctness_from_predicted_choice():
    episode = _episode()
    result = AgentRunResult(
        episode_id=episode.episode_id,
        agent_name="unit",
        predicted_choice="B",
    )

    packet = evaluate_dbe_response(episode, result)

    assert packet.metrics["correctness_accuracy"] == 1.0
    assert packet.metrics["has_correctness_prediction"] == 1.0
    assert packet.metrics["predicted_correct"] == 1.0
    assert packet.trace_quality["predicted_correct_source"] == "predicted_choice_correctness"


def test_evaluate_dbe_response_extracts_correctness_probability():
    episode = _episode()
    result = AgentRunResult(
        episode_id=episode.episode_id,
        agent_name="unit",
        predicted_correct=True,
        predicted_choice="B",
        metadata={"predicted_correct_probability": 0.8},
    )

    packet = evaluate_dbe_response(episode, result)

    assert packet.metrics["predicted_correct_probability"] == 0.8
    assert packet.metrics["has_correctness_probability"] == 1.0


def test_evaluate_dbe_response_converts_negative_label_confidence():
    episode = _episode()
    result = AgentRunResult(
        episode_id=episode.episode_id,
        agent_name="unit",
        predicted_correct=False,
        predicted_choice="A",
        metadata={"confidence": 0.7},
    )

    packet = evaluate_dbe_response(episode, result)

    assert packet.metrics["predicted_correct_probability"] == 0.30000000000000004
