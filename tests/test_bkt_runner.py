from experiments.run_bkt_baseline import run_bkt_baseline


def test_bkt_runner_returns_summary_and_packets():
    result = run_bkt_baseline(max_episodes=20, include_groups=True)

    assert result["summary"]["baseline"] == "bkt"
    assert result["summary"]["n_episodes"] == 20
    assert result["summary"]["n_train"] > 0
    assert result["summary"]["n_eval"] > 0
    assert result["summary"]["p_learn"] == 0.12
    assert "wrong_choice_distribution" in result["summary"]
    assert "by_question" in result["summary"]["groups"]
    assert "by_kc" in result["summary"]["groups"]
    assert result["packets"]
