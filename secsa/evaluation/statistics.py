"""Statistical helpers for paper tables."""

from __future__ import annotations

import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from secsa.evaluation.metrics import aggregate_binary_classification_metrics, mean_optional


def _metric(row: Dict[str, Any], metric_name: str) -> Any:
    return (row.get("metrics") or {}).get(metric_name)


def _mean_packet_metric(rows: Sequence[Dict[str, Any]], metric_name: str) -> Optional[float]:
    return mean_optional(_metric(row, metric_name) for row in rows)


def aggregate_packet_dict_metric(
    rows: Sequence[Dict[str, Any]],
    metric_name: str,
) -> Optional[float]:
    """Aggregate one metric from serialized EvaluationPacket dictionaries."""

    if metric_name in {
        "macro_f1",
        "auc",
        "brier_score",
        "expected_calibration_error",
        "n_classification",
        "n_probability",
    }:
        return aggregate_binary_classification_metrics(
            [_PacketMetricsProxy(row.get("metrics") or {}) for row in rows]
        ).get(metric_name)
    return _mean_packet_metric(rows, metric_name)


class _PacketMetricsProxy:
    def __init__(self, metrics: Dict[str, Any]) -> None:
        self.metrics = metrics


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    if q <= 0:
        return min(values)
    if q >= 1:
        return max(values)
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_ci(
    rows: Sequence[Dict[str, Any]],
    metric_name: str,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Return percentile bootstrap CI for a metric over packet rows."""

    rows = list(rows)
    point = aggregate_packet_dict_metric(rows, metric_name)
    if not rows or point is None or n_resamples <= 0:
        return {
            "metric": metric_name,
            "point": point,
            "ci_low": None,
            "ci_high": None,
            "n": len(rows),
            "n_resamples": 0,
        }

    rng = random.Random(random_seed)
    estimates = []
    for _ in range(n_resamples):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        estimate = aggregate_packet_dict_metric(sample, metric_name)
        if estimate is not None:
            estimates.append(float(estimate))

    alpha = 1.0 - confidence
    return {
        "metric": metric_name,
        "point": point,
        "ci_low": percentile(estimates, alpha / 2),
        "ci_high": percentile(estimates, 1 - alpha / 2),
        "n": len(rows),
        "n_resamples": len(estimates),
    }


def episode_id(row: Dict[str, Any]) -> str:
    return str(
        (row.get("episode") or {}).get("episode_id")
        or (row.get("run_result") or {}).get("episode_id")
        or ""
    )


def paired_metric_values(
    left_rows: Sequence[Dict[str, Any]],
    right_rows: Sequence[Dict[str, Any]],
    metric_name: str,
) -> List[Tuple[float, float]]:
    left_by_episode = {episode_id(row): row for row in left_rows if episode_id(row)}
    right_by_episode = {episode_id(row): row for row in right_rows if episode_id(row)}
    pairs = []
    for key in sorted(set(left_by_episode) & set(right_by_episode)):
        left_value = _metric(left_by_episode[key], metric_name)
        right_value = _metric(right_by_episode[key], metric_name)
        if left_value is None or right_value is None:
            continue
        try:
            pairs.append((float(left_value), float(right_value)))
        except (TypeError, ValueError):
            continue
    return pairs


def paired_permutation_test(
    left_rows: Sequence[Dict[str, Any]],
    right_rows: Sequence[Dict[str, Any]],
    metric_name: str,
    *,
    n_permutations: int = 1000,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Two-sided paired sign-flip permutation test for per-episode metrics."""

    pairs = paired_metric_values(left_rows, right_rows, metric_name)
    if not pairs:
        return {
            "metric": metric_name,
            "n_pairs": 0,
            "left_mean": None,
            "right_mean": None,
            "difference": None,
            "difference_ci_low": None,
            "difference_ci_high": None,
            "p_value": None,
        }

    differences = [right - left for left, right in pairs]
    observed = sum(differences) / len(differences)
    rng = random.Random(random_seed)
    permuted = []
    for _ in range(max(1, n_permutations)):
        signed = [
            diff if rng.random() < 0.5 else -diff
            for diff in differences
        ]
        permuted.append(sum(signed) / len(signed))
    p_value = (
        sum(1 for value in permuted if abs(value) >= abs(observed))
        + 1
    ) / (len(permuted) + 1)

    boot = []
    for _ in range(max(1, n_permutations)):
        sample = [differences[rng.randrange(len(differences))] for _ in differences]
        boot.append(sum(sample) / len(sample))

    return {
        "metric": metric_name,
        "n_pairs": len(pairs),
        "left_mean": sum(left for left, _ in pairs) / len(pairs),
        "right_mean": sum(right for _, right in pairs) / len(pairs),
        "difference": observed,
        "difference_ci_low": percentile(boot, 0.025),
        "difference_ci_high": percentile(boot, 0.975),
        "p_value": p_value,
    }
