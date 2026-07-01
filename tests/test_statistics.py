from secsa.evaluation.statistics import (
    aggregate_packet_dict_metric,
    bootstrap_ci,
    paired_metric_values,
    paired_permutation_test,
    percentile,
)


def _row(episode_id, truth, pred, probability, correctness):
    return {
        "episode": {"episode_id": episode_id},
        "metrics": {
            "true_correct": truth,
            "predicted_correct": pred,
            "predicted_correct_probability": probability,
            "correctness_accuracy": correctness,
            "choice_accuracy": correctness,
        },
    }


def test_percentile_interpolates_sorted_values():
    assert percentile([0, 10], 0.25) == 2.5
    assert percentile([5], 0.95) == 5


def test_bootstrap_ci_returns_point_and_bounds():
    rows = [
        _row("e1", 1.0, 1.0, 0.9, 1.0),
        _row("e2", 0.0, 0.0, 0.2, 1.0),
        _row("e3", 0.0, 1.0, 0.8, 0.0),
    ]

    ci = bootstrap_ci(rows, "correctness_accuracy", n_resamples=50, random_seed=7)

    assert ci["point"] == 2 / 3
    assert ci["n"] == 3
    assert ci["n_resamples"] == 50
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]
    assert aggregate_packet_dict_metric(rows, "macro_f1") is not None


def test_paired_permutation_test_aligns_by_episode():
    left = [
        _row("e1", 1.0, 1.0, 0.9, 1.0),
        _row("e2", 0.0, 1.0, 0.7, 0.0),
    ]
    right = [
        _row("e1", 1.0, 1.0, 0.9, 1.0),
        _row("e2", 0.0, 0.0, 0.2, 1.0),
    ]

    assert paired_metric_values(left, right, "correctness_accuracy") == [(1.0, 1.0), (0.0, 1.0)]

    stats = paired_permutation_test(
        left,
        right,
        "correctness_accuracy",
        n_permutations=50,
        random_seed=7,
    )

    assert stats["n_pairs"] == 2
    assert stats["difference"] == 0.5
    assert 0.0 <= stats["p_value"] <= 1.0
