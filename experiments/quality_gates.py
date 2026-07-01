"""Reusable quality gates for experiment runners."""

from __future__ import annotations

from typing import Any


def _metric(summary: dict, name: str) -> float | None:
    value = ((summary.get("metrics") or {}).get(name))
    return float(value) if isinstance(value, (int, float)) else None


def build_prediction_coverage_checks(
    summary: dict,
    *,
    run_label: str,
    min_choice_prediction_rate: float | None = None,
    min_correctness_prediction_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Build optional prediction-coverage checks for a run summary."""

    checks: list[dict[str, Any]] = []
    thresholds = [
        ("has_choice_prediction", min_choice_prediction_rate),
        ("has_correctness_prediction", min_correctness_prediction_rate),
    ]
    for metric_name, threshold in thresholds:
        if threshold is None:
            continue
        threshold_value = float(threshold)
        if threshold_value <= 0.0:
            continue
        value = _metric(summary, metric_name)
        checks.append(
            {
                "run": run_label,
                "metric": metric_name,
                "value": value,
                "threshold": threshold_value,
                "passed": value is not None and value >= threshold_value,
            }
        )
    return checks


def build_match_coverage_check(
    summary: dict,
    *,
    run_label: str,
    min_match_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Build an optional imported-result match coverage check."""

    if min_match_rate is None:
        return []
    threshold = float(min_match_rate)
    if threshold <= 0.0:
        return []
    n_eval = summary.get("n_eval")
    n_matched = summary.get("n_matched")
    value = None
    if isinstance(n_eval, (int, float)) and n_eval > 0 and isinstance(n_matched, (int, float)):
        value = float(n_matched) / float(n_eval)
    return [
        {
            "run": run_label,
            "metric": "match_coverage",
            "value": value,
            "threshold": threshold,
            "passed": value is not None and value >= threshold,
            "n_eval": n_eval,
            "n_matched": n_matched,
        }
    ]


def enforce_quality_checks(checks: list[dict[str, Any]]) -> None:
    failed = [check for check in checks if not check.get("passed")]
    if not failed:
        return
    details = "; ".join(
        (
            f"{check.get('run')}:{check.get('metric')}="
            f"{check.get('value')} < {check.get('threshold')}"
        )
        for check in failed
    )
    raise RuntimeError(f"Experiment quality gate failed: {details}")
