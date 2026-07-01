import pytest

from experiments.run_direct_llm_baseline import run_direct_llm_baseline
from secsa.baselines.direct_llm import DirectLLMBaseline, parse_direct_llm_response
from secsa.core.harness import AgentRunConfig, Episode, ProblemContext, StudentProfile


class FakeLLM:
    def __init__(self, response: str):
        self.response = response
        self.prompts = []

    def _call(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


class FakeFailedLLM:
    last_error = "APIConnectionError: Connection error."

    def _call(self, prompt: str) -> str:
        return ""


def _episode():
    return Episode(
        episode_id="s1:i1:q1",
        student_profile=StudentProfile(
            student_id="s1",
            history=[{"problem_id": "q0", "true_correct": False}],
        ),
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
        ground_truth={"true_correct": True, "selected_choice_text": "Set"},
    )


def test_direct_llm_baseline_parses_json_response_without_choice_leak():
    llm = FakeLLM('{"predicted_correct": true, "predicted_correct_probability": 0.82, "predicted_choice": "B", "final_answer": "B"}')
    baseline = DirectLLMBaseline(llm=llm)

    result = baseline.run_episode(_episode(), AgentRunConfig(agent_name=baseline.name))

    assert result.predicted_correct is True
    assert result.predicted_choice == "B"
    assert result.metadata["predicted_correct_probability"] == 0.82
    assert "is_correct" not in llm.prompts[0]
    assert "Current question:" in llm.prompts[0]


def test_parse_direct_llm_response_falls_back_to_final_answer():
    parsed = parse_direct_llm_response("not json")

    assert parsed["final_answer"] == "not json"


def test_direct_llm_baseline_marks_backend_empty_error_as_failed():
    baseline = DirectLLMBaseline(llm=FakeFailedLLM())

    result = baseline.run_episode(_episode(), AgentRunConfig(agent_name=baseline.name))

    assert result.runtime["status"] == "failed"
    assert result.trace["error_type"] == "LLMBackendError"
    assert "Connection error" in result.trace["error"]
    assert result.final_answer == ""


def test_direct_llm_baseline_raises_backend_empty_error_when_requested():
    baseline = DirectLLMBaseline(llm=FakeFailedLLM())

    with pytest.raises(RuntimeError, match="Connection error"):
        baseline.run_episode(
            _episode(),
            AgentRunConfig(
                agent_name=baseline.name,
                options={"raise_on_error": True},
            ),
        )


def test_direct_llm_runner_returns_packets_with_fake_llm():
    result = run_direct_llm_baseline(
        max_episodes=20,
        llm=FakeLLM('{"predicted_correct": false, "predicted_choice": "A"}'),
        llm_provider="deepseek",
        llm_model="deepseek-reasoner",
    )

    assert result["summary"]["baseline"] == "direct_llm"
    assert result["summary"]["n_eval"] > 0
    assert result["summary"]["llm"]["provider"] == "deepseek"
    assert result["summary"]["llm"]["model"] == "deepseek-reasoner"
    assert result["packets"]


def test_direct_llm_runner_enforces_prediction_coverage_gate():
    with pytest.raises(RuntimeError, match="has_choice_prediction"):
        run_direct_llm_baseline(
            max_episodes=20,
            llm=FakeLLM("{}"),
            min_choice_prediction_rate=1.0,
        )
