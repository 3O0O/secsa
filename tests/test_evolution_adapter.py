from secsa.core.harness import AgentRunResult, Episode, ProblemContext, StudentProfile
from secsa.evaluation.dbe import evaluate_dbe_response
from secsa.evolution import (
    build_evolution_result,
    build_evolution_trace,
    build_feedback_signals,
    evolve_evaluation_packet,
)


def _episode(true_correct=True) -> Episode:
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
            kc_names=["Set"],
        ),
        split="test",
        ground_truth={
            "true_correct": true_correct,
            "selected_choice_text": "Set" if true_correct else "Tuple",
        },
    )


def test_build_evolution_trace_falls_back_to_kcs_and_collects_slips():
    packet = evaluate_dbe_response(
        _episode(true_correct=False),
        AgentRunResult(
            episode_id="s1:q1",
            agent_name="unit",
            predicted_choice="A",
            trace={
                "selected_strategy": "Guess tuple",
                "strategy_type": "negative",
                "execution_steps": [
                    {
                        "skill_id": "L3_1",
                        "skill_name": "Read collection",
                        "slipped": True,
                    }
                ],
            },
        ),
    )

    trace = build_evolution_trace(packet)

    assert trace.problem_id == "q1"
    assert trace.selected_concepts == ["Set"]
    assert trace.slips_occurred == ["Read collection"]


def test_feedback_uses_observed_student_correctness_for_mastery_updates():
    packet = evaluate_dbe_response(
        _episode(true_correct=False),
        AgentRunResult(
            episode_id="s1:q1",
            agent_name="unit",
            predicted_choice="A",
            trace={
                "execution_steps": [
                    {"skill_id": "L3_1", "skill_name": "Read collection"},
                    {"skill_id": "L3_1", "skill_name": "Read collection"},
                    {
                        "skill_id": "L3_2",
                        "skill_name": "Wrong trap",
                        "generative_error_info": {
                            "skill_name": "Wrong trap",
                            "error_description": "Confused set with tuple",
                        },
                    },
                ],
            },
        ),
    )

    feedback = build_feedback_signals(packet)

    assert feedback["observed_student_correct"] is False
    assert feedback["prediction_match_score"] == 1.0
    assert feedback["mastery_updates_dedup_stats"] == {
        "before": 3,
        "after": 2,
        "removed": 1,
    }
    assert feedback["mastery_updates"][0]["delta"] == -1.0
    assert feedback["mastery_updates"][0]["count"] == 2
    assert feedback["error_consolidation"]["errors"][0]["error_description"] == "Confused set with tuple"


def test_feedback_decreases_negative_strategy_trigger_after_observed_success():
    packet = evaluate_dbe_response(
        _episode(true_correct=True),
        AgentRunResult(
            episode_id="s1:q1",
            agent_name="unit",
            predicted_choice="B",
            trace={
                "selected_strategy": "Over-apply tuple misconception",
                "strategy_type": "negative",
                "execution_steps": [{"skill_id": "L3_1"}],
            },
        ),
    )

    result = build_evolution_result(packet)

    assert result.is_correct is True
    assert result.score == 1.0
    assert result.feedback_signals["trigger_adjustment"] == {
        "action": "decrease_weight",
        "strategy": "Over-apply tuple misconception",
        "reason": "observed_student_correct_after_negative_strategy",
    }


def test_evolve_evaluation_packet_calls_engine_with_legacy_views():
    class FakeEvolution:
        def __init__(self):
            self.received = None

        def evolve(self, trace, result):
            self.received = (trace, result)
            return {"changed": True, "problem_id": trace.problem_id}

    packet = evaluate_dbe_response(
        _episode(true_correct=True),
        AgentRunResult(
            episode_id="s1:q1",
            agent_name="unit",
            predicted_choice="B",
            trace={"execution_steps": [{"skill_id": "L3_1"}]},
        ),
    )
    engine = FakeEvolution()

    evolution_packet = evolve_evaluation_packet(packet, engine)

    trace, result = engine.received
    assert trace.problem_text.startswith("A collection")
    assert result.feedback_signals["mastery_updates"][0]["delta"] == 1.0
    assert evolution_packet.update_summary == {"changed": True, "problem_id": "q1"}
