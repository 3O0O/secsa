from secsa.core.harness import (
    AgentRunConfig,
    AgentRunResult,
    Episode,
    EvaluationPacket,
    ProblemContext,
    StudentProfile,
)


def test_harness_contracts_serialize_nested_episode_and_result():
    profile = StudentProfile(
        student_id="s1",
        history=[{"problem_id": "q1", "correct": True}],
        kc_summary={"Set": {"accuracy": 1.0}},
    )
    problem = ProblemContext(
        problem_id="q2",
        problem_text="A collection of distinct elements is a ____.",
        choices=[{"id": "C", "text": "Set"}],
        kc_names=["Set"],
    )
    episode = Episode(
        episode_id="s1:q2",
        student_profile=profile,
        problem_context=problem,
        split="test",
        ground_truth={"selected_choice": "C", "correct": True},
    )
    config = AgentRunConfig(agent_name="secsa_full")
    result = AgentRunResult(
        episode_id=episode.episode_id,
        agent_name=config.agent_name,
        predicted_correct=True,
        predicted_choice="C",
        trace={"selected_strategy": "Canonical approach for Set"},
    )
    packet = EvaluationPacket(
        episode=episode,
        run_result=result,
        metrics={"accuracy": 1.0},
    )

    data = packet.to_dict()

    assert data["episode"]["student_profile"]["student_id"] == "s1"
    assert data["episode"]["problem_context"]["choices"][0]["text"] == "Set"
    assert data["run_result"]["predicted_choice"] == "C"
    assert data["metrics"]["accuracy"] == 1.0

