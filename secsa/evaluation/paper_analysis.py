"""Paper-facing analysis helpers for SECSA run artifacts."""

from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Any, Dict, Iterable, List, Sequence


def _packet_run_result(packet: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(packet.get("run_result"), dict):
        return packet["run_result"]
    nested = packet.get("evaluation_packet") or {}
    return nested.get("run_result") if isinstance(nested.get("run_result"), dict) else {}


def _packet_episode(packet: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(packet.get("episode"), dict):
        return packet["episode"]
    nested = packet.get("evaluation_packet") or {}
    return nested.get("episode") if isinstance(nested.get("episode"), dict) else {}


def _packet_metrics(packet: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(packet.get("metrics"), dict):
        return packet["metrics"]
    nested = packet.get("evaluation_packet") or {}
    return nested.get("metrics") if isinstance(nested.get("metrics"), dict) else {}


def _packet_trace_quality(packet: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(packet.get("trace_quality"), dict):
        return packet["trace_quality"]
    nested = packet.get("evaluation_packet") or {}
    return nested.get("trace_quality") if isinstance(nested.get("trace_quality"), dict) else {}


def _trace(packet: Dict[str, Any]) -> Dict[str, Any]:
    trace = _packet_run_result(packet).get("trace")
    return trace if isinstance(trace, dict) else {}


def _list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return mean(items) if items else None


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _truth_is_wrong(packet: Dict[str, Any]) -> bool | None:
    value = _packet_metrics(packet).get("true_correct")
    if value is None:
        value = (_packet_episode(packet).get("ground_truth") or {}).get("true_correct")
    parsed = _float_or_none(value)
    if parsed is None:
        return None
    return parsed < 0.5


def _has_choice_prediction(packet: Dict[str, Any]) -> bool:
    metrics = _packet_metrics(packet)
    if metrics.get("has_choice_prediction") is not None:
        return bool(_float_or_none(metrics.get("has_choice_prediction")) or 0.0)
    return bool(str(_packet_run_result(packet).get("predicted_choice") or "").strip())


def _has_correctness_prediction(packet: Dict[str, Any]) -> bool:
    metrics = _packet_metrics(packet)
    if metrics.get("has_correctness_prediction") is not None:
        return bool(_float_or_none(metrics.get("has_correctness_prediction")) or 0.0)
    return _packet_run_result(packet).get("predicted_correct") is not None


def _step_bucket(step: Dict[str, Any]) -> str:
    p_slip = _float_or_none(step.get("p_slip"))
    if p_slip is None:
        return "missing"
    if p_slip < 0.25:
        return "low"
    if p_slip < 0.5:
        return "medium"
    return "high"


def _step_error_type(step: Dict[str, Any]) -> str:
    error_type = str(step.get("error_type") or "").strip()
    if error_type:
        return error_type
    if step.get("generative_error_info"):
        return "generative_error"
    if step.get("slipped"):
        return "slip"
    return ""


def _trace_counts(packet: Dict[str, Any]) -> Dict[str, Any]:
    trace = _trace(packet)
    steps = [step for step in _list(trace.get("execution_steps")) if isinstance(step, dict)]
    error_types = Counter(_step_error_type(step) for step in steps)
    slipped_steps = [step for step in steps if step.get("slipped")]
    working_memory = _dict(trace.get("working_memory"))
    return {
        "steps": steps,
        "n_steps": len(steps),
        "n_slips": len(slipped_steps),
        "n_known_traps": error_types.get("known_trap", 0),
        "n_generative_errors": error_types.get("generative_error", 0),
        "n_strategic_shifts": len(_list(trace.get("strategic_shifts"))),
        "n_backtracks": len(_list(trace.get("backtrack_events"))),
        "n_memory_overloads": len(_list(trace.get("memory_overload_events"))),
        "n_sanity_failures": len(_list(trace.get("sanity_check_failures"))),
        "n_episodic_hints": len(_list(trace.get("episodic_hints"))),
        "n_sub_goals": len(_list(trace.get("sub_goal_routing"))),
        "cognitive_load": _float_or_none(working_memory.get("cognitive_load")),
        "strategy_type": str(trace.get("strategy_type") or ""),
        "selected_strategy": str(trace.get("selected_strategy") or ""),
    }


def analyze_trace_packets(
    packets: Sequence[Dict[str, Any]],
    *,
    artifact_name: str = "packets",
) -> Dict[str, Any]:
    """Summarize trace, error-realism, and prediction coverage metrics."""

    rows = list(packets)
    counts = [_trace_counts(packet) for packet in rows]
    n_packets = len(rows)
    n_with_steps = sum(1 for item in counts if item["n_steps"] > 0)
    total_steps = sum(item["n_steps"] for item in counts)
    total_slips = sum(item["n_slips"] for item in counts)
    total_known_traps = sum(item["n_known_traps"] for item in counts)
    total_generative_errors = sum(item["n_generative_errors"] for item in counts)

    bucket_totals: Counter[str] = Counter()
    bucket_slips: Counter[str] = Counter()
    for item in counts:
        for step in item["steps"]:
            bucket = _step_bucket(step)
            bucket_totals[bucket] += 1
            if step.get("slipped"):
                bucket_slips[bucket] += 1

    wrong_items = [
        item
        for packet, item in zip(rows, counts)
        if _truth_is_wrong(packet) is True
    ]
    correct_items = [
        item
        for packet, item in zip(rows, counts)
        if _truth_is_wrong(packet) is False
    ]

    def packet_has_error(item: Dict[str, Any]) -> bool:
        return bool(item["n_slips"] or item["n_known_traps"] or item["n_generative_errors"])

    return {
        "schema_version": "secsa.paper_trace_analysis.v1",
        "artifact": artifact_name,
        "n_packets": n_packets,
        "n_with_trace_steps": n_with_steps,
        "trace_completion_rate": _rate(n_with_steps, n_packets),
        "choice_prediction_rate": _rate(sum(1 for packet in rows if _has_choice_prediction(packet)), n_packets),
        "correctness_prediction_rate": _rate(
            sum(1 for packet in rows if _has_correctness_prediction(packet)),
            n_packets,
        ),
        "final_answer_rate": _rate(
            sum(1 for packet in rows if str(_packet_run_result(packet).get("final_answer") or "").strip()),
            n_packets,
        ),
        "avg_steps": _mean(float(item["n_steps"]) for item in counts),
        "total_steps": total_steps,
        "slip_rate_per_step": _rate(total_slips, total_steps),
        "known_trap_rate_per_step": _rate(total_known_traps, total_steps),
        "generative_error_rate_per_step": _rate(total_generative_errors, total_steps),
        "strategic_shift_rate": _rate(sum(1 for item in counts if item["n_strategic_shifts"]), n_packets),
        "backtrack_rate": _rate(sum(1 for item in counts if item["n_backtracks"]), n_packets),
        "memory_overload_rate": _rate(sum(1 for item in counts if item["n_memory_overloads"]), n_packets),
        "sanity_failure_rate": _rate(sum(1 for item in counts if item["n_sanity_failures"]), n_packets),
        "episodic_hint_rate": _rate(sum(1 for item in counts if item["n_episodic_hints"]), n_packets),
        "sub_goal_routing_rate": _rate(sum(1 for item in counts if item["n_sub_goals"]), n_packets),
        "composite_strategy_rate": _rate(
            sum(1 for item in counts if item["strategy_type"].lower() == "composite"),
            n_packets,
        ),
        "negative_strategy_rate": _rate(
            sum(1 for item in counts if item["strategy_type"].lower() == "negative"),
            n_packets,
        ),
        "avg_cognitive_load": _mean(
            item["cognitive_load"] for item in counts if item["cognitive_load"] is not None
        ),
        "slip_rate_by_p_slip_bucket": {
            bucket: _rate(bucket_slips[bucket], bucket_totals[bucket])
            for bucket in sorted(bucket_totals)
        },
        "error_realism": {
            "n_true_wrong": len(wrong_items),
            "wrong_with_trace_error_rate": _rate(sum(1 for item in wrong_items if packet_has_error(item)), len(wrong_items)),
            "wrong_with_known_trap_rate": _rate(sum(1 for item in wrong_items if item["n_known_traps"]), len(wrong_items)),
            "wrong_with_generative_error_rate": _rate(
                sum(1 for item in wrong_items if item["n_generative_errors"]),
                len(wrong_items),
            ),
            "wrong_with_strategic_shift_rate": _rate(
                sum(1 for item in wrong_items if item["n_strategic_shifts"]),
                len(wrong_items),
            ),
            "correct_with_trace_error_rate": _rate(
                sum(1 for item in correct_items if packet_has_error(item)),
                len(correct_items),
            ),
        },
    }


def select_qualitative_cases(
    packets: Sequence[Dict[str, Any]],
    *,
    max_cases: int = 10,
    artifact_name: str = "packets",
) -> List[Dict[str, Any]]:
    """Select trace-rich cases for qualitative paper inspection."""

    cases = []
    for packet in packets:
        trace = _trace(packet)
        episode = _packet_episode(packet)
        problem_context = _dict(episode.get("problem_context"))
        student_profile = _dict(episode.get("student_profile"))
        metrics = _packet_metrics(packet)
        trace_quality = _packet_trace_quality(packet)
        counts = _trace_counts(packet)
        score = (
            counts["n_slips"]
            + counts["n_known_traps"]
            + counts["n_generative_errors"]
            + counts["n_strategic_shifts"] * 2
            + counts["n_backtracks"]
            + counts["n_sub_goals"]
        )
        if score <= 0:
            continue
        cases.append(
            {
                "artifact": artifact_name,
                "episode_id": episode.get("episode_id", ""),
                "student_id": student_profile.get("student_id", ""),
                "problem_id": problem_context.get("problem_id", ""),
                "true_correct": metrics.get("true_correct"),
                "predicted_choice": _packet_run_result(packet).get("predicted_choice", ""),
                "true_choice": trace_quality.get("true_choice_id") or trace_quality.get("true_choice_text") or "",
                "selected_concepts": trace.get("selected_concepts") or problem_context.get("kc_names") or [],
                "selected_strategy": trace.get("selected_strategy", ""),
                "strategy_type": trace.get("strategy_type", ""),
                "n_steps": counts["n_steps"],
                "n_slips": counts["n_slips"],
                "n_known_traps": counts["n_known_traps"],
                "n_generative_errors": counts["n_generative_errors"],
                "n_strategic_shifts": counts["n_strategic_shifts"],
                "n_backtracks": counts["n_backtracks"],
                "score": score,
                "final_answer": _packet_run_result(packet).get("final_answer", ""),
            }
        )

    return sorted(cases, key=lambda item: (-item["score"], item["episode_id"]))[:max_cases]


def analyze_evolution_packets(
    evolution_packets: Sequence[Dict[str, Any]],
    *,
    artifact_name: str = "evolution_packets",
) -> Dict[str, Any]:
    """Summarize evolution updates over interaction time."""

    rows = list(evolution_packets)
    timeline = []
    cumulative_model_updates = 0
    cumulative_context_updates = 0
    cumulative_error_consolidations = 0
    cumulative_chunks = 0
    positive_deltas = 0
    negative_deltas = 0

    for index, packet in enumerate(rows, start=1):
        update_summary = _dict(packet.get("update_summary"))
        records = _dict(update_summary.get("evolution_records"))
        model = _dict(records.get("model"))
        context = _dict(records.get("context"))
        tool = _dict(records.get("tool"))
        architecture = _dict(records.get("architecture"))
        model_changes = _list(model.get("changes"))
        context_changes = _list(context.get("changes"))
        tool_changes = _list(tool.get("changes"))
        architecture_changes = _list(architecture.get("changes"))

        for change in model_changes:
            if not isinstance(change, dict):
                continue
            delta = _float_or_none(change.get("delta"))
            if delta is not None and delta > 0:
                positive_deltas += 1
            elif delta is not None and delta < 0:
                negative_deltas += 1

        cumulative_model_updates += len(model_changes)
        cumulative_context_updates += len(context_changes)
        cumulative_error_consolidations += len(tool_changes)
        cumulative_chunks += len(architecture_changes)
        timeline.append(
            {
                "index": index,
                "episode_id": (
                    _packet_episode(_dict(packet.get("evaluation_packet"))).get("episode_id", "")
                ),
                "model_updates": len(model_changes),
                "context_updates": len(context_changes),
                "error_consolidations": len(tool_changes),
                "chunks_created": len(architecture_changes),
                "cumulative_model_updates": cumulative_model_updates,
                "cumulative_context_updates": cumulative_context_updates,
                "cumulative_error_consolidations": cumulative_error_consolidations,
                "cumulative_chunks_created": cumulative_chunks,
            }
        )

    context_actions = Counter()
    for packet in rows:
        records = _dict(_dict(packet.get("update_summary")).get("evolution_records"))
        for change in _list(_dict(records.get("context")).get("changes")):
            if isinstance(change, dict):
                context_actions[str(change.get("action") or "")] += 1

    return {
        "schema_version": "secsa.paper_evolution_analysis.v1",
        "artifact": artifact_name,
        "n_packets": len(rows),
        "total_model_updates": cumulative_model_updates,
        "total_context_updates": cumulative_context_updates,
        "total_error_consolidations": cumulative_error_consolidations,
        "total_chunks_created": cumulative_chunks,
        "positive_mastery_updates": positive_deltas,
        "negative_mastery_updates": negative_deltas,
        "context_actions": dict(sorted(context_actions.items())),
        "timeline": timeline,
    }
