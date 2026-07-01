from experiments.run_majority_baseline import run_majority_baseline


def test_majority_runner_returns_summary_and_packets():
    result = run_majority_baseline(max_episodes=20, include_groups=True)

    assert result["summary"]["baseline"] == "majority_per_question"
    assert result["summary"]["n_episodes"] == 20
    assert result["summary"]["n_train"] > 0
    assert result["summary"]["n_eval"] > 0
    assert "wrong_choice_distribution" in result["summary"]
    assert "by_question" in result["summary"]["groups"]
    assert "by_kc" in result["summary"]["groups"]
    assert result["packets"]


def test_majority_runner_supports_kc_baseline():
    result = run_majority_baseline(max_episodes=20, baseline="kc")

    assert result["summary"]["baseline"] == "majority_per_kc"
    assert result["summary"]["n_eval"] > 0
