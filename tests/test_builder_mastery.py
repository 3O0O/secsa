import numpy as np

from secsa.core.builder import SECSABuilder
from secsa.core.builder_types import BuilderProblem
from secsa.core.config import SECSABuilderConfig, BuilderRuntimeConfig


class FakeEmbedder:
    def encode(self, texts):
        return np.array([self.encode_single(text) for text in texts])

    def encode_single(self, text):
        if "Confuse" in text or "Misconception" in text:
            return np.array([0.0, 1.0])
        return np.array([1.0, 0.0])


class FakeLLMBackend:
    def generate_concept_name(self, texts, concept_label=None):
        return concept_label or "Set", "A collection of distinct elements"

    def generate_misconception_strategy(self, concept_name, wrong_evidence):
        return {
            "name": f"Misconception for {concept_name}",
            "trigger": "tuple relation function",
            "description": "Confuses sets with related structures",
        }

    def explode_strategy_steps(self, strategy_name, strategy_type="positive", **kwargs):
        if strategy_type == "negative":
            return ["Confuse set definition with tuple ordering"]
        return ["Identify set definition"]

    def diagnose_failure_point(self, problem_text, correct_steps):
        return {}

    def hallucinate_common_error(self, correct_step_text):
        return {}


def test_builder_writes_unified_mastery_for_positive_and_negative_nodes():
    config = SECSABuilderConfig(
        runtime=BuilderRuntimeConfig(persist_graph=False),
        domain="database systems",
        dataset_name="unit",
    )
    builder = SECSABuilder(
        config=config,
        embedder=FakeEmbedder(),
        llm_backend=FakeLLMBackend(),
    )
    problems = [
        BuilderProblem(
            problem_id="q1",
            text="A collection of distinct elements is a ____.",
            cohort_accuracy=0.2,
            n_attempts=10,
            n_correct=2,
            wrong_evidence=["Tuple", "Relation"],
            concept_labels=["Set"],
        ),
        BuilderProblem(
            problem_id="q2",
            text="Which structure has unique unordered elements?",
            cohort_accuracy=0.2,
            n_attempts=10,
            n_correct=2,
            wrong_evidence=["Tuple", "Function"],
            concept_labels=["Set"],
        ),
    ]

    result = builder.build(problems, dataset_meta={"dataset_name": "unit"})

    cognitive_nodes = [
        data
        for _, data in result.graph.nodes(data=True)
        if data.get("layer") in {"L1", "L2", "L3"}
    ]
    assert cognitive_nodes
    assert all("mastery" in data for data in cognitive_nodes)
    assert all("misconception_prior" in data for data in cognitive_nodes)

    negative_nodes = [
        data
        for _, data in result.graph.nodes(data=True)
        if data.get("strategy_type") == "negative" or data.get("rule_type") == "negative"
    ]
    assert negative_nodes
    assert all(data["mastery_semantics"] == "misconception_resistance" for data in negative_nodes)
    assert all(data["mastery"] < 0.5 for data in negative_nodes)
    assert all(data["misconception_prior"] > data["success_prior"] for data in negative_nodes)

