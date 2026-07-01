import json

from experiments.run_secsa_ablation_suite import run_secsa_ablation_suite
from secsa.core.harness import Episode, ProblemContext, StudentProfile


class FakeTrace:
    def __init__(self, answer: str, ablation_id: str):
        self.final_answer = answer
        self.ablation_id = ablation_id

    def to_dict(self):
        return {
            "final_answer": self.final_answer,
            "selected_strategy": self.ablation_id,
            "ablation_config": {"from_fake": self.ablation_id},
            "execution_steps": [
                {
                    "skill_id": f"L3_{self.ablation_id}",
                    "skill_name": f"Step {self.ablation_id}",
                    "result": self.final_answer,
                }
            ],
        }


class FakeReasoner:
    def __init__(self, ablation_id: str, mode: str):
        self.ablation_id = ablation_id
        self.mode = mode

    def reason(self, problem_text: str, problem_id: str):
        return FakeTrace("B" if self.mode == "evolving" else "A", self.ablation_id)


class FakeEvolution:
    def __init__(self, ablation_id: str):
        self.ablation_id = ablation_id
        self.n_updates = 0

    def evolve(self, trace, result):
        self.n_updates += 1
        return {"ablation_id": self.ablation_id, "n_updates": self.n_updates}

    def get_evolution_summary(self):
        return {"ablation_id": self.ablation_id, "n_updates": self.n_updates}


def _episodes():
    return [
        Episode(
            episode_id="s1:q0",
            student_profile=StudentProfile(student_id="s1"),
            problem_context=ProblemContext(problem_id="q0", problem_text="train"),
            split="train",
            ground_truth={"true_correct": True},
        ),
        Episode(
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
        ),
    ]


def test_secsa_ablation_suite_runs_selected_variants(tmp_path):
    summary = run_secsa_ablation_suite(
        run_dir=tmp_path / "ablations",
        ablation_ids=["full", "no_negative_strategies"],
        episodes=_episodes(),
        reasoner_factory=lambda ablation_id, mode: FakeReasoner(ablation_id, mode),
        evolution_engine_factory=lambda ablation_id: FakeEvolution(ablation_id),
    )

    assert summary["schema_version"] == "secsa.ablation_suite.v1"
    assert summary["n_ablation_variants"] == 2
    assert summary["n_completed"] == 2
    assert summary["runs"][1]["ablations"] == {"disable_negative_strategies": True}

    manifest = tmp_path / "ablations" / "no_negative_strategies" / "manifest.json"
    assert manifest.exists()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["summary"]["reasoner_ablations"] == {"disable_negative_strategies": True}
