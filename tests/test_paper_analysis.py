from secsa.evaluation.paper_analysis import (
    analyze_evolution_packets,
    analyze_trace_packets,
    select_qualitative_cases,
)


def _packet(episode_id="e1", true_correct=0.0):
    return {
        "episode": {
            "episode_id": episode_id,
            "student_profile": {"student_id": "s1"},
            "problem_context": {
                "problem_id": "q1",
                "kc_names": ["KC"],
            },
        },
        "run_result": {
            "predicted_choice": "A",
            "final_answer": "A",
            "trace": {
                "selected_concepts": ["KC"],
                "selected_strategy": "Negative strategy",
                "strategy_type": "negative",
                "execution_steps": [
                    {
                        "skill_id": "L3_1",
                        "skill_name": "step one",
                        "p_slip": 0.7,
                        "slipped": True,
                        "error_type": "known_trap",
                    },
                    {
                        "skill_id": "L3_2",
                        "skill_name": "step two",
                        "p_slip": 0.1,
                        "slipped": False,
                    },
                ],
                "strategic_shifts": [{"from_strategy": "a", "to_strategy": "b"}],
                "backtrack_events": [{"step_index": 0}],
                "working_memory": {"cognitive_load": 0.4},
            },
        },
        "metrics": {
            "has_choice_prediction": 1.0,
            "has_correctness_prediction": 1.0,
            "true_correct": true_correct,
        },
        "trace_quality": {"true_choice_id": "B"},
    }


def test_analyze_trace_packets_summarizes_trace_and_error_realism():
    summary = analyze_trace_packets([_packet()], artifact_name="evolving_packets")

    assert summary["artifact"] == "evolving_packets"
    assert summary["n_packets"] == 1
    assert summary["trace_completion_rate"] == 1.0
    assert summary["choice_prediction_rate"] == 1.0
    assert summary["slip_rate_per_step"] == 0.5
    assert summary["known_trap_rate_per_step"] == 0.5
    assert summary["negative_strategy_rate"] == 1.0
    assert summary["error_realism"]["wrong_with_trace_error_rate"] == 1.0
    assert summary["slip_rate_by_p_slip_bucket"]["high"] == 1.0


def test_select_qualitative_cases_orders_trace_rich_cases():
    cases = select_qualitative_cases(
        [_packet("low"), _packet("high")],
        max_cases=1,
        artifact_name="packets",
    )

    assert len(cases) == 1
    assert cases[0]["artifact"] == "packets"
    assert cases[0]["n_slips"] == 1
    assert cases[0]["selected_concepts"] == ["KC"]


def test_analyze_evolution_packets_builds_timeline():
    summary = analyze_evolution_packets(
        [
            {
                "evaluation_packet": {"episode": {"episode_id": "e1"}},
                "update_summary": {
                    "evolution_records": {
                        "model": {
                            "changes": [
                                {"node_id": "L3_1", "delta": 1.0},
                                {"node_id": "L3_2", "delta": -1.0},
                            ]
                        },
                        "context": {"changes": [{"action": "store_failure_case"}]},
                    }
                },
            }
        ]
    )

    assert summary["n_packets"] == 1
    assert summary["total_model_updates"] == 2
    assert summary["positive_mastery_updates"] == 1
    assert summary["negative_mastery_updates"] == 1
    assert summary["context_actions"]["store_failure_case"] == 1
    assert summary["timeline"][0]["episode_id"] == "e1"
