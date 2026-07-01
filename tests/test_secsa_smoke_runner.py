from experiments.run_secsa_agent_smoke import run_secsa_agent_smoke


class FakeTrace:
    final_answer = "A"

    def to_dict(self):
        return {"final_answer": self.final_answer}


class FakeReasoner:
    def reason(self, problem_text: str, problem_id: str):
        return FakeTrace()


def test_secsa_agent_smoke_runner_uses_harness_packets():
    result = run_secsa_agent_smoke(
        max_episodes=20,
        include_groups=True,
        reasoner=FakeReasoner(),
    )

    assert result["summary"]["agent"] == "secsa_reasoner"
    assert result["summary"]["n_episodes"] == 20
    assert result["summary"]["n_eval"] > 0
    assert result["summary"]["allow_model_download"] is False
    assert "wrong_choice_distribution" in result["summary"]
    assert "by_question" in result["summary"]["groups"]
    assert result["packets"]
    assert result["evolution_packets"] == []


def test_secsa_agent_smoke_runner_can_emit_evolution_packets():
    class FakeEvolution:
        def __init__(self):
            self.n_updates = 0

        def evolve(self, trace, result):
            self.n_updates += 1
            return {"n_updates": self.n_updates, "problem_id": trace.problem_id}

        def get_evolution_summary(self):
            return {"n_updates": self.n_updates}

    evolution = FakeEvolution()

    result = run_secsa_agent_smoke(
        max_episodes=20,
        reasoner=FakeReasoner(),
        evolution_engine=evolution,
        evolve=True,
    )

    assert result["summary"]["mode"] == "evolving"
    assert result["summary"]["n_evolution_updates"] == result["summary"]["n_eval"]
    assert result["summary"]["evolution"] == {"n_updates": result["summary"]["n_eval"]}
    assert result["evolution_packets"]
