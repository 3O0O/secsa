from secsa.core.harness import AgentRunResult, Episode, ProblemContext, StudentProfile
from secsa.evaluation.dbe import evaluate_dbe_response
from secsa.evaluation.metrics import (
    aggregate_binary_classification_metrics,
    aggregate_packets,
    aggregate_by,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
)


def _packet(problem_id: str, kc_name: str, predicted_correct: bool, true_correct: bool):
    episode = Episode(
        episode_id=f"s1:{problem_id}",
        student_profile=StudentProfile(student_id="s1"),
        problem_context=ProblemContext(
            problem_id=problem_id,
            problem_text="Question",
            choices=[{"id": "A", "text": "A", "is_correct": true_correct}],
            kc_names=[kc_name],
        ),
        split="test",
        ground_truth={"true_correct": true_correct, "selected_choice_text": "A"},
    )
    result = AgentRunResult(
        episode_id=episode.episode_id,
        agent_name="unit",
        predicted_correct=predicted_correct,
        predicted_choice="A",
    )
    return evaluate_dbe_response(episode, result)


def test_aggregate_by_question_and_kc():
    packets = [
        _packet("q1", "Set", True, True),
        _packet("q1", "Set", False, True),
        _packet("q2", "Relation", False, False),
    ]

    by_question = aggregate_by(packets, "question")
    groups = aggregate_standard_groups(packets)

    assert by_question["q1"]["n"] == 2
    assert by_question["q1"]["metrics"]["correctness_accuracy"] == 0.5
    assert groups["by_kc"]["Relation"]["metrics"]["correctness_accuracy"] == 1.0


def test_wrong_choice_distribution_summary():
    packets = [
        _packet("q1", "Set", False, False),
        _packet("q2", "Set", False, False),
        _packet("q3", "Set", True, True),
    ]

    distribution = aggregate_wrong_choice_distribution(packets)

    assert distribution["true_wrong"]["n"] == 2
    assert distribution["predicted_wrong"]["n"] == 2
    assert distribution["js_divergence"] == 0.0


def test_aggregate_packets_adds_binary_classification_metrics():
    packets = [
        _packet("q1", "Set", True, True),
        _packet("q2", "Set", False, False),
    ]
    packets[0].metrics["predicted_correct_probability"] = 0.9
    packets[1].metrics["predicted_correct_probability"] = 0.2

    summary = aggregate_packets(packets)

    assert summary["metrics"]["macro_f1"] == 1.0
    assert summary["metrics"]["auc"] == 1.0
    assert round(summary["metrics"]["brier_score"], 6) == 0.025
    assert round(summary["metrics"]["expected_calibration_error"], 6) == 0.15


def test_aggregate_binary_classification_metrics_handles_missing_probability():
    packets = [_packet("q1", "Set", True, True)]
    packets[0].metrics["predicted_correct_probability"] = None

    metrics = aggregate_binary_classification_metrics(packets)

    assert metrics["n_classification"] == 1
    assert metrics["n_probability"] == 0
    assert metrics["auc"] is None
