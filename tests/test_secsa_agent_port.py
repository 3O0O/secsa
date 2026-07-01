from dataclasses import replace

from secsa.core.harness import AgentRunConfig, Episode, ProblemContext, StudentProfile
from secsa.actuation import select_choice_from_answer, select_choice_from_trace
from secsa.core.ports import (
    SECSAAgentPort,
    format_episode_for_reasoner,
    format_student_context_for_reasoner,
    match_choice_from_answer,
)


class FakeTrace:
    final_answer = "A = {p, q} and B = {x, y}"

    def to_dict(self):
        return {
            "final_answer": self.final_answer,
            "selected_strategy": "fake_strategy",
        }


class FakeReasoner:
    def __init__(self):
        self.calls = []

    def reason(
        self,
        problem_text: str,
        problem_id: str,
        concept_labels=None,
        student_context: str = "",
    ):
        self.calls.append(
            {
                "problem_text": problem_text,
                "problem_id": problem_id,
                "concept_labels": concept_labels,
                "student_context": student_context,
            }
        )
        return FakeTrace()


class CalibratingFakeReasoner(FakeReasoner):
    def calibrate_choice(self, **kwargs):
        self.calibration_call = kwargs
        return {
            "selected_choice": "B",
            "confidence": 0.9,
            "rationale": "student-like distractor",
        }


def _episode(problem_text: str = "If A x B = ..., then A = ____ and B = ____."):
    return Episode(
        episode_id="s1:i1:q1",
        student_profile=StudentProfile(
            student_id="s1",
            history=[
                {
                    "problem_id": "q0",
                    "true_correct": False,
                    "kc_names": ["Cartesian product"],
                    "selected_choice_text": "A = {p} and B = {q, x, y}",
                }
            ],
            kc_summary={
                "Cartesian product": {
                    "attempts": 1,
                    "correct": 0,
                    "accuracy": 0.0,
                }
            },
        ),
        problem_context=ProblemContext(
            problem_id="q1",
            problem_text=problem_text,
            choices=[
                {"id": "A", "text": "A = {p, q} and B = {x, y}", "is_correct": True},
                {"id": "B", "text": "A = {p} and B = {q, x, y}", "is_correct": False},
            ],
            kc_names=["Cartesian product"],
        ),
        split="test",
        ground_truth={"true_correct": True, "selected_choice_text": "A = {p, q} and B = {x, y}"},
    )


def test_format_episode_for_reasoner_adds_choices_without_correctness_leak():
    prompt = format_episode_for_reasoner(_episode())

    assert "Choices:" in prompt
    assert "A. A = {p, q} and B = {x, y}" in prompt
    assert "is_correct" not in prompt
    assert "True" not in prompt


def test_format_student_context_for_reasoner_uses_prior_history_only():
    context = format_student_context_for_reasoner(_episode())

    assert "Student id: s1" in context
    assert "Cartesian product: 0/1 correct" in context
    assert "selected A = {p} and B = {q, x, y}" in context
    assert "A = {p, q} and B = {x, y}" not in context


def test_format_student_context_for_reasoner_includes_related_kc_evidence():
    base = _episode()
    episode = replace(
        base,
        problem_context=replace(base.problem_context, kc_names=["Difference"]),
        student_profile=replace(
            base.student_profile,
            kc_summary={
                "Set": {"attempts": 2, "correct": 1, "accuracy": 0.5},
                "DML": {"attempts": 1, "correct": 0, "accuracy": 0.0},
            },
        ),
    )

    context = format_student_context_for_reasoner(episode)

    assert "Related KC evidence" in context
    assert "Set: 1/2 correct" in context


def test_match_choice_from_answer_handles_choice_text_and_label():
    choices = _episode().problem_context.choices

    assert match_choice_from_answer("A", choices) == "A"
    assert match_choice_from_answer("Option B.", choices) == "B"
    assert match_choice_from_answer("The answer is A = {p, q} and B = {x, y}.", choices) == "A"
    assert match_choice_from_answer("A = {x, y}", choices) == ""


def test_choice_selection_is_auditable_and_handles_trace_candidates():
    choices = _episode().problem_context.choices

    exact = select_choice_from_answer("A = {p, q} and B = {x, y}", choices)
    from_trace = select_choice_from_trace(
        {
            "final_answer": "",
            "execution_steps": [
                {"result": "not enough information", "variables": {}},
                {"result": "", "variables": {"answer": "A = {p, q} and B = {x, y}"}},
            ],
        },
        choices,
    )

    assert exact.predicted_choice == "A"
    assert exact.method == "exact_text"
    assert from_trace.predicted_choice == "A"
    assert from_trace.source == "execution_steps[-1].variables.answer"


def test_choice_selection_treats_equal_length_multiple_hits_as_ambiguous():
    choices = [
        {"id": "A", "text": "5"},
        {"id": "B", "text": "6"},
    ]

    selection = select_choice_from_answer("The result compares 5 and 6 rows.", choices)

    assert selection.predicted_choice == ""
    assert selection.method == "ambiguous_text_match"


def test_trace_choice_selection_falls_back_after_ambiguous_long_text():
    choices = [
        {"id": "A", "text": "Select"},
        {"id": "B", "text": "Join"},
        {"id": "C", "text": "Union"},
    ]

    selection = select_choice_from_trace(
        {
            "final_answer": "SELECT * FROM table1 INNER JOIN table2 ON table1.id = table2.id",
            "execution_steps": [
                {"result": "Join", "variables": {"operation": "Join"}},
            ],
        },
        choices,
    )

    assert selection.predicted_choice == "B"
    assert selection.source == "execution_steps[-1].variables.operation"


def test_trace_choice_selection_prioritizes_results_over_operand_variables():
    choices = [
        {"id": "A", "text": "{2,3}"},
        {"id": "B", "text": "{6,7}"},
        {"id": "C", "text": "{2,3,4,5}"},
    ]

    selection = select_choice_from_trace(
        {
            "final_answer": "A != B",
            "execution_steps": [
                {
                    "result": "{6,7}",
                    "variables": {"A": "{2,3,4,5}", "result": "{6,7}"},
                },
            ],
        },
        choices,
    )

    assert selection.predicted_choice == "B"
    assert selection.source == "execution_steps[-1].variables.result"


def test_trace_choice_selection_allows_answer_like_variables_before_results():
    choices = [
        {"id": "A", "text": "delete table R"},
        {"id": "B", "text": "drop table R"},
        {"id": "C", "text": "delete from R"},
    ]

    selection = select_choice_from_trace(
        {
            "final_answer": "all tuples are removed",
            "execution_steps": [
                {
                    "result": "all tuples are removed",
                    "variables": {"selected_command": "drop table R"},
                },
            ],
        },
        choices,
    )

    assert selection.predicted_choice == "B"
    assert selection.source == "execution_steps[-1].variables.selected_command"


def test_trace_choice_selection_prefers_explicit_trace_label_over_low_confidence_final_text():
    choices = [
        {"id": "A", "text": "delete table R"},
        {"id": "B", "text": "drop table R"},
        {"id": "C", "text": "delete from R"},
    ]

    selection = select_choice_from_trace(
        {
            "final_answer": "DELETE TABLE R removes all tuples while keeping the schema.",
            "execution_steps": [
                {
                    "result": "B. drop table R",
                    "variables": {"selected_answer": "B"},
                    "output": {"is_aware_of_error": False},
                },
            ],
        },
        choices,
        final_answer="DELETE TABLE R removes all tuples while keeping the schema.",
    )

    assert selection.predicted_choice == "B"
    assert selection.method in {"exact_label", "label_reference"}


def test_trace_choice_selection_skips_self_aware_correction_steps():
    choices = [
        {"id": "A", "text": "delete table R"},
        {"id": "B", "text": "drop table R"},
        {"id": "C", "text": "delete from R"},
        {"id": "D", "text": "drop from R"},
    ]

    selection = select_choice_from_trace(
        {
            "final_answer": "all tuples are removed",
            "execution_steps": [
                {
                    "result": "drop from R",
                    "variables": {"command": "drop from R"},
                    "output": {"is_aware_of_error": False},
                },
                {
                    "result": "delete from R",
                    "variables": {"command": "delete from R"},
                    "output": {"is_aware_of_error": True},
                },
            ],
        },
        choices,
    )

    assert selection.predicted_choice == "D"
    assert selection.source == "execution_steps[-2].variables.command"


def test_trace_choice_selection_maps_structural_deletion_misconception():
    choices = [
        {"id": "A", "text": "delete table R"},
        {"id": "B", "text": "drop table R"},
        {"id": "C", "text": "delete from R"},
        {"id": "D", "text": "drop from R"},
    ]

    selection = select_choice_from_trace(
        {
            "selected_strategy": "Confusing Data Deletion with Structural Deletion",
            "strategy_type": "negative",
            "final_answer": "remaining_structure = none",
            "execution_steps": [
                {
                    "result": "drop from R",
                    "variables": {"command": "drop from R"},
                    "output": {"is_aware_of_error": False},
                },
            ],
        },
        choices,
    )

    assert selection.predicted_choice == "B"
    assert selection.method == "semantic_structural_deletion"


def test_secsa_agent_port_wraps_reasoner_trace_as_run_result():
    fake_reasoner = FakeReasoner()
    agent = SECSAAgentPort(reasoner=fake_reasoner)
    episode = _episode()

    result = agent.run_episode(episode, AgentRunConfig(agent_name="secsa_test"))

    assert fake_reasoner.calls[0]["problem_id"] == "q1"
    assert fake_reasoner.calls[0]["concept_labels"] is None
    assert "is_correct" not in fake_reasoner.calls[0]["problem_text"]
    assert "Student context" in fake_reasoner.calls[0]["student_context"]
    assert result.agent_name == "secsa_test"
    assert result.final_answer == FakeTrace.final_answer
    assert result.predicted_choice == "A"
    assert result.predicted_correct is None
    assert result.metadata["choice_mapping"] == "exact_text"
    assert result.metadata["choice_selection"]["source"] == "final_answer"
    assert result.metadata["student_context_used"] is True
    assert result.trace["selected_strategy"] == "fake_strategy"


def test_secsa_agent_port_can_pass_problem_kc_labels_when_enabled():
    fake_reasoner = FakeReasoner()
    agent = SECSAAgentPort(reasoner=fake_reasoner)

    agent.run_episode(
        _episode(),
        AgentRunConfig(
            agent_name="secsa_test",
            options={"use_problem_kc_labels": True},
        ),
    )

    assert fake_reasoner.calls[0]["concept_labels"] == ["Cartesian product"]


def test_secsa_agent_port_can_calibrate_visible_choice_when_enabled():
    fake_reasoner = CalibratingFakeReasoner()
    agent = SECSAAgentPort(reasoner=fake_reasoner)

    result = agent.run_episode(
        _episode(),
        AgentRunConfig(
            agent_name="secsa_test",
            options={"calibrate_visible_choice": True},
        ),
    )

    assert result.predicted_choice == "B"
    assert result.metadata["choice_selection"]["source"] == "choice_calibration"
    assert result.metadata["choice_calibration"]["rationale"] == "student-like distractor"
    assert fake_reasoner.calibration_call["choices"] == [
        {"id": "A", "text": "A = {p, q} and B = {x, y}"},
        {"id": "B", "text": "A = {p} and B = {q, x, y}"},
    ]
