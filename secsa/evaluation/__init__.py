"""Evaluation utilities for SECSA experiments."""

from secsa.evaluation.dbe import DBEResponseEvaluator, evaluate_dbe_response, resolve_choice
from secsa.evaluation.metrics import (
    aggregate_by,
    aggregate_binary_classification_metrics,
    aggregate_metric,
    aggregate_packets,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
    jensen_shannon_divergence,
    mean_optional,
    packet_group_values,
)
from secsa.evaluation.paper_analysis import (
    analyze_evolution_packets,
    analyze_trace_packets,
    select_qualitative_cases,
)
from secsa.evaluation.statistics import (
    aggregate_packet_dict_metric,
    bootstrap_ci,
    paired_metric_values,
    paired_permutation_test,
    percentile,
)

__all__ = [
    "DBEResponseEvaluator",
    "evaluate_dbe_response",
    "resolve_choice",
    "aggregate_metric",
    "aggregate_binary_classification_metrics",
    "aggregate_packets",
    "aggregate_by",
    "aggregate_standard_groups",
    "aggregate_wrong_choice_distribution",
    "jensen_shannon_divergence",
    "mean_optional",
    "packet_group_values",
    "analyze_evolution_packets",
    "analyze_trace_packets",
    "select_qualitative_cases",
    "aggregate_packet_dict_metric",
    "bootstrap_ci",
    "paired_metric_values",
    "paired_permutation_test",
    "percentile",
]
