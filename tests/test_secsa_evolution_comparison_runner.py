import os
import json

from experiments.run_secsa_evolution_comparison import (
    run_secsa_evolution_comparison,
    write_secsa_evolution_comparison_bundle,
)
from secsa.core.harness import Episode, ProblemContext, StudentProfile


class FakeTrace:
    def __init__(self, answer: str):
        self.final_answer = answer

    def to_dict(self):
        return {
            "final_answer": self.final_answer,
            "selected_strategy": f"choose_{self.final_answer}",
            "execution_steps": [
                {
                    "skill_id": f"L3_{self.final_answer}",
                    "skill_name": f"Select {self.final_answer}",
                    "result": self.final_answer,
                }
            ],
        }


class FakeReasoner:
    def __init__(self, answer: str):
        self.answer = answer

    def reason(self, problem_text: str, problem_id: str):
        return FakeTrace(self.answer)


class FakeEvolution:
    def __init__(self):
        self.n_updates = 0
        self.feedback = []

    def evolve(self, trace, result):
        self.n_updates += 1
        self.feedback.append(result.feedback_signals)
        return {"n_updates": self.n_updates, "problem_id": trace.problem_id}

    def get_evolution_summary(self):
        return {"n_updates": self.n_updates}


def _episodes():
    train = Episode(
        episode_id="s1:q0",
        student_profile=StudentProfile(student_id="s1"),
        problem_context=ProblemContext(
            problem_id="q0",
            problem_text="Training item",
            choices=[{"id": "A", "text": "Alpha"}, {"id": "B", "text": "Beta"}],
        ),
        split="train",
        ground_truth={"true_correct": True, "selected_choice_text": "Alpha"},
    )
    test = Episode(
        episode_id="s1:q1",
        student_profile=StudentProfile(student_id="s1"),
        problem_context=ProblemContext(
            problem_id="q1",
            problem_text="Pick beta.",
            choices=[
                {"id": "A", "text": "Alpha", "is_correct": False},
                {"id": "B", "text": "Beta", "is_correct": True},
            ],
        ),
        split="test",
        ground_truth={"true_correct": True, "selected_choice_text": "Beta"},
    )
    return [train, test]


def test_secsa_evolution_comparison_reports_static_and_evolving_delta():
    evolution = FakeEvolution()

    result = run_secsa_evolution_comparison(
        episodes=_episodes(),
        static_reasoner=FakeReasoner("A"),
        evolving_reasoner=FakeReasoner("B"),
        evolution_engine=evolution,
    )

    summary = result["summary"]

    assert summary["agent"] == "secsa_static_vs_evolving"
    assert summary["n_eval"] == 1
    assert summary["static"]["metrics"]["choice_accuracy"] == 0.0
    assert summary["evolving"]["metrics"]["choice_accuracy"] == 1.0
    assert summary["delta_metrics"]["choice_accuracy"] == 1.0
    assert summary["n_evolution_updates"] == 1
    assert summary["evolution"] == {"n_updates": 1}
    assert result["static_packets"]
    assert result["evolving_packets"]
    assert result["evolution_packets"]


def test_secsa_evolution_comparison_writes_named_run_bundle(tmp_path):
    result = run_secsa_evolution_comparison(
        episodes=_episodes(),
        static_reasoner=FakeReasoner("A"),
        evolving_reasoner=FakeReasoner("B"),
        evolution_engine=FakeEvolution(),
    )
    paths = write_secsa_evolution_comparison_bundle(tmp_path / "comparison", result)

    assert result["summary"]["n_evolution_updates"] == 1
    assert paths["static_packets"].exists()
    assert paths["evolving_packets"].exists()
    assert paths["evolution_packets"].exists()

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["artifact_files"]["static_packets"] == "static_packets.jsonl"


def test_secsa_evolution_comparison_applies_embedding_cache_dir(tmp_path, monkeypatch):
    from secsa_kg_config import KG_CONFIG

    monkeypatch.delenv("SECSA_CACHE_DIR", raising=False)
    monkeypatch.setitem(KG_CONFIG, "cache_dir", "old_cache")
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()

    result = run_secsa_evolution_comparison(
        episodes=_episodes(),
        static_reasoner=FakeReasoner("A"),
        evolving_reasoner=FakeReasoner("B"),
        evolution_engine=FakeEvolution(),
        embedding_cache_dir=cache_dir,
    )

    assert result["summary"]["embedding_cache_dir"] == str(cache_dir)
    assert KG_CONFIG["cache_dir"] == str(cache_dir)
    assert os.environ["SECSA_CACHE_DIR"] == str(cache_dir)


def test_secsa_evolution_comparison_applies_llm_backend_options(monkeypatch):
    from secsa_kg_config import KG_CONFIG

    monkeypatch.delenv("SECSA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SECSA_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret")
    monkeypatch.setitem(KG_CONFIG, "llm_model", "old-model")
    monkeypatch.setitem(KG_CONFIG, "llm_api_key", "")

    result = run_secsa_evolution_comparison(
        episodes=_episodes(),
        static_reasoner=FakeReasoner("A"),
        evolving_reasoner=FakeReasoner("B"),
        evolution_engine=FakeEvolution(),
        llm_provider="deepseek",
        llm_model="deepseek-reasoner",
        llm_temperature="0.1",
        llm_timeout_seconds="45",
        llm_max_retries="2",
    )

    assert result["summary"]["llm"]["provider"] == "deepseek"
    assert result["summary"]["llm"]["model"] == "deepseek-reasoner"
    assert result["summary"]["llm"]["api_key_configured"] is True
    assert "sk-test-secret" not in str(result["summary"]["llm"])
    assert KG_CONFIG["llm_model"] == "deepseek-reasoner"
    assert KG_CONFIG["llm_api_key"] == "sk-test-secret"
    assert KG_CONFIG["llm_temperature"] == 0.1
    assert KG_CONFIG["llm_timeout_seconds"] == 45.0
    assert KG_CONFIG["llm_max_retries"] == 2


def test_secsa_evolution_comparison_enforces_prediction_coverage_gate():
    import pytest

    with pytest.raises(RuntimeError, match="has_choice_prediction"):
        run_secsa_evolution_comparison(
            episodes=_episodes(),
            static_reasoner=FakeReasoner("No matching option"),
            evolving_reasoner=FakeReasoner("No matching option"),
            evolution_engine=FakeEvolution(),
            min_choice_prediction_rate=1.0,
        )
