"""Small deterministic metric helpers for harness evaluation packets."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict, Iterable, List, Optional

from secsa.core.harness import EvaluationPacket


def mean_optional(values: Iterable[Optional[float]]) -> Optional[float]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def aggregate_metric(packets: Iterable[EvaluationPacket], metric_name: str) -> Optional[float]:
    return mean_optional(packet.metrics.get(metric_name) for packet in packets)


def aggregate_packets(packets: Iterable[EvaluationPacket]) -> Dict[str, Any]:
    packet_list = list(packets)
    metric_names = sorted(
        {
            metric_name
            for packet in packet_list
            for metric_name, value in packet.metrics.items()
            if isinstance(value, (int, float)) or value is None
        }
    )
    metrics = {
        metric_name: aggregate_metric(packet_list, metric_name)
        for metric_name in metric_names
    }
    metrics.update(aggregate_binary_classification_metrics(packet_list))
    return {
        "n": len(packet_list),
        "metrics": metrics,
    }


def _binary_label(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return 1 if float(value) >= 0.5 else 0
    except (TypeError, ValueError):
        return None


def _probability(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    if probability < 0.0 or probability > 1.0:
        return None
    return probability


def _f1_for_label(pairs: list[tuple[int, int]], label: int) -> float:
    tp = sum(1 for truth, pred in pairs if truth == label and pred == label)
    fp = sum(1 for truth, pred in pairs if truth != label and pred == label)
    fn = sum(1 for truth, pred in pairs if truth == label and pred != label)
    denominator = (2 * tp) + fp + fn
    if denominator == 0:
        return 0.0
    return (2 * tp) / denominator


def _macro_f1(pairs: list[tuple[int, int]]) -> Optional[float]:
    if not pairs:
        return None
    return (_f1_for_label(pairs, 0) + _f1_for_label(pairs, 1)) / 2


def _binary_auc(scored: list[tuple[int, float]]) -> Optional[float]:
    if not scored:
        return None
    n_pos = sum(1 for truth, _ in scored if truth == 1)
    n_neg = sum(1 for truth, _ in scored if truth == 0)
    if n_pos == 0 or n_neg == 0:
        return None

    ranked = sorted(scored, key=lambda item: item[1])
    rank_sum_pos = 0.0
    index = 0
    while index < len(ranked):
        end = index + 1
        while end < len(ranked) and ranked[end][1] == ranked[index][1]:
            end += 1
        average_rank = (index + 1 + end) / 2
        for tie_index in range(index, end):
            if ranked[tie_index][0] == 1:
                rank_sum_pos += average_rank
        index = end
    return (rank_sum_pos - (n_pos * (n_pos + 1) / 2)) / (n_pos * n_neg)


def _brier_score(scored: list[tuple[int, float]]) -> Optional[float]:
    if not scored:
        return None
    return sum((probability - truth) ** 2 for truth, probability in scored) / len(scored)


def _expected_calibration_error(scored: list[tuple[int, float]], n_bins: int = 10) -> Optional[float]:
    if not scored:
        return None
    total = len(scored)
    ece = 0.0
    scored_with_confidence = [
        (truth, probability, max(probability, 1.0 - probability))
        for truth, probability in scored
    ]
    for bin_index in range(n_bins):
        lo = bin_index / n_bins
        hi = (bin_index + 1) / n_bins
        items = [
            (truth, probability, confidence)
            for truth, probability, confidence in scored_with_confidence
            if (confidence >= lo and (confidence < hi or (bin_index == n_bins - 1 and confidence <= hi)))
        ]
        if not items:
            continue
        confidences = [confidence for _, _, confidence in items]
        accuracies = [
            1.0 if (probability >= 0.5) == bool(truth) else 0.0
            for truth, probability, _ in items
        ]
        ece += (len(items) / total) * abs(
            (sum(accuracies) / len(accuracies))
            - (sum(confidences) / len(confidences))
        )
    return ece


def aggregate_binary_classification_metrics(packets: Iterable[EvaluationPacket]) -> Dict[str, Any]:
    pairs: list[tuple[int, int]] = []
    scored: list[tuple[int, float]] = []
    for packet in packets:
        truth = _binary_label(packet.metrics.get("true_correct"))
        predicted = _binary_label(packet.metrics.get("predicted_correct"))
        probability = _probability(packet.metrics.get("predicted_correct_probability"))
        if truth is not None and predicted is not None:
            pairs.append((truth, predicted))
        if truth is not None and probability is not None:
            scored.append((truth, probability))

    return {
        "n_classification": len(pairs),
        "macro_f1": _macro_f1(pairs),
        "n_probability": len(scored),
        "auc": _binary_auc(scored),
        "brier_score": _brier_score(scored),
        "expected_calibration_error": _expected_calibration_error(scored),
    }


def packet_group_values(packet: EvaluationPacket, dimension: str) -> List[str]:
    normalized = dimension.strip().lower()
    if normalized == "question":
        return [packet.episode.problem_context.problem_id or "unknown"]
    if normalized == "kc":
        labels = packet.episode.problem_context.kc_names or packet.episode.problem_context.kc_ids
        return [str(label) for label in labels] if labels else ["unknown"]
    if normalized == "student":
        return [packet.episode.student_profile.student_id or "unknown"]
    if normalized == "split":
        return [packet.episode.split or "unknown"]
    raise ValueError(f"Unsupported grouping dimension: {dimension}")


def aggregate_by(packets: Iterable[EvaluationPacket], dimension: str) -> Dict[str, Any]:
    grouped: Dict[str, List[EvaluationPacket]] = defaultdict(list)
    for packet in packets:
        for group_value in packet_group_values(packet, dimension):
            grouped[group_value].append(packet)
    return {
        group_value: aggregate_packets(group_packets)
        for group_value, group_packets in sorted(grouped.items())
    }


def _count_values(values: Iterable[str]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for value in values:
        label = str(value or "").strip()
        if label:
            counts[label] += 1
    return dict(sorted(counts.items()))


def _distribution_from_counts(counts: Dict[str, int]) -> Dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {
        key: value / total
        for key, value in counts.items()
    }


def _kl_divergence(left: Dict[str, float], right: Dict[str, float], keys: Iterable[str]) -> float:
    score = 0.0
    for key in keys:
        left_value = left.get(key, 0.0)
        right_value = right.get(key, 0.0)
        if left_value > 0 and right_value > 0:
            score += left_value * math.log2(left_value / right_value)
    return score


def jensen_shannon_divergence(
    left: Dict[str, float],
    right: Dict[str, float],
) -> Optional[float]:
    keys = sorted(set(left) | set(right))
    if not keys or not left or not right:
        return None
    midpoint = {
        key: (left.get(key, 0.0) + right.get(key, 0.0)) / 2
        for key in keys
    }
    return (
        _kl_divergence(left, midpoint, keys)
        + _kl_divergence(right, midpoint, keys)
    ) / 2


def aggregate_wrong_choice_distribution(packets: Iterable[EvaluationPacket]) -> Dict[str, Any]:
    packet_list = list(packets)
    true_wrong_choices = []
    predicted_wrong_choices = []

    for packet in packet_list:
        true_choice = packet.trace_quality.get("true_choice_text", "")
        predicted_choice = packet.trace_quality.get("predicted_choice_text", "")
        true_correct = packet.metrics.get("true_correct")
        predicted_choice_is_correct = packet.metrics.get("predicted_choice_is_correct")

        if true_correct == 0.0 and true_choice:
            true_wrong_choices.append(true_choice)
        if predicted_choice_is_correct == 0.0 and predicted_choice:
            predicted_wrong_choices.append(predicted_choice)

    true_counts = _count_values(true_wrong_choices)
    predicted_counts = _count_values(predicted_wrong_choices)
    true_distribution = _distribution_from_counts(true_counts)
    predicted_distribution = _distribution_from_counts(predicted_counts)

    return {
        "true_wrong": {
            "n": sum(true_counts.values()),
            "counts": true_counts,
            "distribution": true_distribution,
        },
        "predicted_wrong": {
            "n": sum(predicted_counts.values()),
            "counts": predicted_counts,
            "distribution": predicted_distribution,
        },
        "js_divergence": jensen_shannon_divergence(
            predicted_distribution,
            true_distribution,
        ),
    }


def aggregate_standard_groups(packets: Iterable[EvaluationPacket]) -> Dict[str, Any]:
    packet_list = list(packets)
    return {
        "by_question": aggregate_by(packet_list, "question"),
        "by_kc": aggregate_by(packet_list, "kc"),
    }
