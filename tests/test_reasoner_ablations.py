import networkx as nx
import numpy as np
import pytest

from secsa.reasoning import (
    ReasonerAblationConfig,
    SECSAController,
    WorkingMemory,
)
from secsa_evolution import SECSAEvolution


class FakeEmbedder:
    def encode_single(self, text):
        return np.array([1.0])


def _graph_with_negative_strategy():
    graph = nx.DiGraph()
    graph.add_node("L1_1", layer="L1", name="Concept", mastery=0.8)
    graph.add_node(
        "L2_pos",
        layer="L2",
        name="Positive strategy",
        strategy_type="positive",
        mastery=0.8,
    )
    graph.add_node(
        "L2_neg",
        layer="L2",
        name="Negative strategy",
        strategy_type="negative",
        trigger="tempting trigger",
        mastery=0.1,
    )
    graph.add_edge("L1_1", "L2_pos")
    graph.add_edge("L1_1", "L2_neg")
    return graph


def _graph_with_concepts_and_strategies():
    graph = nx.DiGraph()
    for node_id, name in [
        ("L1_mac", "Mandatory Access Control (MAC)"),
        ("L1_access", "Access Control"),
        ("L1_join", "Join"),
        ("L1_dml", "DML"),
        ("L1_difference", "Difference"),
        ("L1_intersection", "Intersection"),
    ]:
        graph.add_node(node_id, layer="L1", name=name, mastery=0.8)
        strategy_id = node_id.replace("L1", "L2")
        graph.add_node(
            strategy_id,
            layer="L2",
            name=f"Strategy for {name}",
            strategy_type="positive",
            mastery=0.8,
        )
        graph.add_edge(node_id, strategy_id)
    return graph


def test_reasoner_ablation_config_round_trips_known_switches():
    config = ReasonerAblationConfig.from_dict(
        {
            "disable_episodic_memory": True,
            "disable_negative_strategies": True,
            "disable_working_memory_decay": True,
            "disable_trigger_hybrid_matching": True,
            "unknown": True,
        }
    )

    assert config.is_active()
    assert config.to_dict() == {
        "disable_episodic_memory": True,
        "disable_negative_strategies": True,
        "disable_working_memory_decay": True,
        "disable_trigger_hybrid_matching": True,
    }


def test_no_working_memory_decay_ablation_keeps_old_variables():
    memory = WorkingMemory(problem_text="problem", capacity=1, decay_rate=1.0, decay_enabled=False)

    memory.add_step_result("s1", "r1", {"x": "1"})
    memory.add_step_result("s2", "r2", {"y": "2"})
    memory.add_step_result("s3", "r3", {"z": "3"})

    assert memory.variables == {"x": "1", "y": "2", "z": "3"}
    assert memory.to_dict()["decay_enabled"] is False
    assert memory.to_dict()["decayed_variables"] == {}


def test_no_negative_strategies_ablation_filters_negative_candidates():
    controller = SECSAController(
        _graph_with_negative_strategy(),
        FakeEmbedder(),
        ablation_config=ReasonerAblationConfig(disable_negative_strategies=True),
    )

    strategies = controller.plan("problem with tempting trigger", ["L1_1"])

    assert [item[0] for item in strategies] == ["L2_pos"]


def test_no_trigger_hybrid_matching_uses_dense_trigger_score():
    controller = SECSAController(
        _graph_with_negative_strategy(),
        FakeEmbedder(),
        ablation_config=ReasonerAblationConfig(disable_trigger_hybrid_matching=True),
    )

    strategies = controller.plan("problem with tempting trigger", ["L1_1"])
    negative = next(item for item in strategies if item[0] == "L2_neg")

    assert negative[1] == pytest.approx(1.1)


def test_negative_strategy_requires_explicit_trigger_or_direct_weak_kc():
    controller = SECSAController(_graph_with_negative_strategy(), FakeEmbedder())

    strategies = controller.plan("neutral problem without the cue", ["L1_1"])

    assert [item[0] for item in strategies] == ["L2_pos"]


def test_negative_strategy_can_use_direct_weak_kc_evidence():
    controller = SECSAController(_graph_with_negative_strategy(), FakeEmbedder())

    strategies = controller.plan(
        "neutral problem without the cue",
        ["L1_1"],
        student_context="- Concept: 0/2 correct, accuracy=0.00",
    )
    negative = next(item for item in strategies if item[0] == "L2_neg")

    assert negative[1] >= 0.35


def test_controller_decision_defaults_to_maximum_attraction():
    controller = SECSAController(_graph_with_negative_strategy(), FakeEmbedder())

    chosen_id, chosen_data = controller.decide(
        [
            ("low", 0.1, {"name": "low", "type": "positive"}),
            ("high", 0.3, {"name": "high", "type": "negative"}),
        ]
    )

    assert chosen_id == "high"
    assert chosen_data["name"] == "high"


def test_concept_label_perception_does_not_pad_semantic_neighbors():
    controller = SECSAController(_graph_with_concepts_and_strategies(), FakeEmbedder())

    concepts = controller.perceive_with_concept_labels(
        "Which factors are used in MAC?",
        ["Mandatory Access Control (MAC)"],
        top_k=1,
    )

    assert concepts == [("L1_mac", 1.0, "Mandatory Access Control (MAC)")]


def test_multi_strategy_routing_ignores_generic_helper_concepts():
    controller = SECSAController(_graph_with_concepts_and_strategies(), FakeEmbedder())

    routed = controller.plan_multi_strategy(
        "What operation combines matching rows from two tables?",
        ["L1_join", "L1_dml"],
    )

    assert routed == []


def test_planning_ignores_generic_concepts_when_specific_concepts_exist():
    controller = SECSAController(_graph_with_concepts_and_strategies(), FakeEmbedder())

    strategies = controller.plan(
        "What operation combines matching rows from two tables?",
        ["L1_join", "L1_dml"],
    )

    assert [item[2]["concept_id"] for item in strategies] == ["L1_join"]


def test_negative_trigger_matching_can_ignore_visible_choice_block():
    text = (
        "The blank operation combines matching tuples from two relations.\n\n"
        "Choices:\nA. Select\nB. Join\nC. Union\n\n"
        "Hint: Joins merge matching tuples."
    )

    stripped = SECSAController._choice_free_problem_text(text)

    assert "Union" not in stripped
    assert "combines matching tuples" in stripped
    assert "Hint: Joins merge matching tuples." in stripped


class FakeMapEmbedder:
    def encode_single(self, text):
        lowered = str(text).lower()
        if "mac" in lowered or "mandatory" in lowered:
            return np.array([1.0, 0.0])
        if "sql" in lowered or "join" in lowered:
            return np.array([0.0, 1.0])
        return np.array([0.5, 0.5])


def test_episodic_memory_retrieval_uses_similarity_not_evaluation_score():
    evolution = SECSAEvolution.__new__(SECSAEvolution)
    evolution.embedder = FakeMapEmbedder()
    evolution.episodic_memory = [
        {
            "problem_text": "MAC access decision",
            "concepts": ["Mandatory Access Control (MAC)"],
            "strategy": "Strategy for MAC",
            "is_worked_example": True,
            "score": 1.0,
        },
        {
            "problem_text": "SQL join query",
            "concepts": ["Join"],
            "strategy": "Strategy for Join",
            "is_worked_example": True,
            "score": 0.2,
        },
    ]

    results = evolution.retrieve_similar_episodes(
        "SQL join operation",
        concepts=["Join"],
        min_similarity=0.8,
    )

    assert [item["strategy"] for item in results] == ["Strategy for Join"]
    assert results[0]["score"] == 0.2
    assert results[0]["retrieval_score"] == pytest.approx(1.0)
