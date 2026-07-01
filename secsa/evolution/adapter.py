"""Bridge harness evaluation packets to SECSA evolution engines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from secsa.core.harness import EvaluationPacket, EvolutionPacket
from secsa.core.traces import normalize_trace_dict


@dataclass(frozen=True)
class HarnessEvolutionTrace:
    """Trace view consumed by the legacy five-dimensional evolution engine."""

    problem_id: str
    problem_text: str
    selected_concepts: List[str] = field(default_factory=list)
    selected_strategy: Optional[str] = None
    strategy_type: str = "positive"
    execution_steps: List[Dict[str, Any]] = field(default_factory=list)
    working_memory: Dict[str, Any] = field(default_factory=dict)
    final_answer: str = ""
    slips_occurred: List[str] = field(default_factory=list)
    generative_errors: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HarnessEvolutionResult:
    """Observed-response feedback view consumed by evolution."""

    is_correct: bool
    score: float
    feedback_signals: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvolutionEngine(Protocol):
    def evolve(
        self,
        trace: HarnessEvolutionTrace,
        result: HarnessEvolutionResult,
    ) -> Dict[str, Any]:
        ...


def _bool_or_none(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value >= 0.5)
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "correct"}:
        return True
    if text in {"0", "false", "f", "no", "n", "incorrect", "wrong"}:
        return False
    return None


def _float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _observed_student_correct(packet: EvaluationPacket) -> bool:
    for value in (
        packet.episode.ground_truth.get("true_correct"),
        packet.episode.ground_truth.get("correct"),
        packet.episode.ground_truth.get("is_correct"),
        packet.metrics.get("true_correct"),
    ):
        parsed = _bool_or_none(value)
        if parsed is not None:
            return parsed
    return False


def _prediction_match(packet: EvaluationPacket) -> Tuple[Optional[float], str]:
    for metric_name in ("choice_accuracy", "correctness_accuracy"):
        score = _float_or_none(packet.metrics.get(metric_name))
        if score is not None:
            return score, metric_name
    return None, ""


def _trace_list(trace: Dict[str, Any], key: str) -> List[Any]:
    value = trace.get(key)
    return value if isinstance(value, list) else []


def _slips_from_steps(steps: List[Dict[str, Any]]) -> List[str]:
    slips = []
    for step in steps:
        if step.get("slipped"):
            slips.append(str(step.get("skill_name") or step.get("skill_id") or "unknown"))
    return slips


def _generative_errors_from_trace(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []

    for error in _trace_list(trace, "generative_errors"):
        errors.append(error if isinstance(error, dict) else {"raw": error})

    for step in _trace_list(trace, "execution_steps"):
        if not isinstance(step, dict):
            continue
        info = step.get("generative_error_info")
        if info:
            errors.append(info if isinstance(info, dict) else {"raw": info})

    return errors


def _dedupe_mastery_updates(raw_updates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for update in raw_updates:
        skill_id = str(update.get("skill_id") or "").strip()
        if not skill_id:
            continue
        entry = grouped.setdefault(
            skill_id,
            {
                "skill_id": skill_id,
                "skill_name": update.get("skill_name", ""),
                "delta_sum": 0.0,
                "count": 0,
            },
        )
        entry["delta_sum"] += float(update.get("delta", 0.0))
        entry["count"] += 1
        if not entry.get("skill_name") and update.get("skill_name"):
            entry["skill_name"] = update["skill_name"]

    deduped = []
    for entry in grouped.values():
        count = max(1, int(entry["count"]))
        deduped.append(
            {
                "skill_id": entry["skill_id"],
                "skill_name": entry.get("skill_name", ""),
                "delta": entry["delta_sum"] / count,
                "count": count,
            }
        )
    return sorted(deduped, key=lambda item: item["skill_id"])


def build_evolution_trace(packet: EvaluationPacket) -> HarnessEvolutionTrace:
    trace = normalize_trace_dict(packet.run_result.trace)
    steps = _trace_list(trace, "execution_steps")
    concepts = _trace_list(trace, "selected_concepts")
    if not concepts:
        concepts = packet.episode.problem_context.kc_names or packet.episode.problem_context.kc_ids

    slips = _trace_list(trace, "slips_occurred") or _slips_from_steps(steps)
    return HarnessEvolutionTrace(
        problem_id=str(trace.get("problem_id") or packet.episode.problem_context.problem_id),
        problem_text=packet.episode.problem_context.problem_text,
        selected_concepts=[str(item) for item in concepts],
        selected_strategy=trace.get("selected_strategy"),
        strategy_type=str(trace.get("strategy_type") or "positive"),
        execution_steps=steps,
        working_memory=trace.get("working_memory") if isinstance(trace.get("working_memory"), dict) else {},
        final_answer=str(packet.run_result.final_answer or trace.get("final_answer") or ""),
        slips_occurred=[str(item) for item in slips],
        generative_errors=_generative_errors_from_trace(trace),
    )


def build_feedback_signals(packet: EvaluationPacket) -> Dict[str, Any]:
    trace = normalize_trace_dict(packet.run_result.trace)
    steps = _trace_list(trace, "execution_steps")
    observed_correct = _observed_student_correct(packet)
    prediction_score, prediction_metric = _prediction_match(packet)
    mastery_delta = 1.0 if observed_correct else -1.0
    raw_mastery_updates = [
        {
            "skill_id": step.get("skill_id"),
            "skill_name": step.get("skill_name", ""),
            "delta": mastery_delta,
        }
        for step in steps
        if isinstance(step, dict) and step.get("skill_id")
    ]
    mastery_updates = _dedupe_mastery_updates(raw_mastery_updates)

    feedback: Dict[str, Any] = {
        "schema_version": "secsa.evolution_feedback.v1",
        "task": "dbe_learner_response_simulation",
        "episode_id": packet.episode.episode_id,
        "student_id": packet.episode.student_profile.student_id,
        "problem_id": packet.episode.problem_context.problem_id,
        "observed_student_correct": observed_correct,
        "prediction_match_score": prediction_score,
        "prediction_match_metric": prediction_metric,
        "predicted_choice": packet.run_result.predicted_choice,
        "true_choice": packet.trace_quality.get("true_choice_id")
        or packet.trace_quality.get("true_choice_text")
        or "",
        "mastery_updates": mastery_updates,
        "mastery_updates_dedup_stats": {
            "before": len(raw_mastery_updates),
            "after": len(mastery_updates),
            "removed": len(raw_mastery_updates) - len(mastery_updates),
        },
    }

    strategy_type = str(trace.get("strategy_type") or "").lower()
    selected_strategy = trace.get("selected_strategy")
    if observed_correct and strategy_type == "negative" and selected_strategy:
        feedback["trigger_adjustment"] = {
            "action": "decrease_weight",
            "strategy": selected_strategy,
            "reason": "observed_student_correct_after_negative_strategy",
        }

    generative_errors = _generative_errors_from_trace(trace)
    if not observed_correct and generative_errors:
        feedback["error_consolidation"] = {
            "error_step_index": _first_generative_error_step_index(steps),
            "errors": generative_errors,
        }

    return feedback


def _first_generative_error_step_index(steps: List[Dict[str, Any]]) -> Optional[int]:
    for index, step in enumerate(steps):
        if isinstance(step, dict) and step.get("generative_error_info"):
            return index
    return None


def build_evolution_result(packet: EvaluationPacket) -> HarnessEvolutionResult:
    observed_correct = _observed_student_correct(packet)
    return HarnessEvolutionResult(
        is_correct=observed_correct,
        score=1.0 if observed_correct else 0.0,
        feedback_signals=build_feedback_signals(packet),
    )


def evolve_evaluation_packet(
    packet: EvaluationPacket,
    evolution_engine: EvolutionEngine,
) -> EvolutionPacket:
    trace = build_evolution_trace(packet)
    result = build_evolution_result(packet)
    update_summary = evolution_engine.evolve(trace, result) or {}
    return EvolutionPacket(
        evaluation_packet=packet,
        feedback_signals=result.feedback_signals,
        update_summary=update_summary,
    )


class HarnessEvolutionAdapter:
    """Stateful adapter around an evolution engine instance."""

    def __init__(self, evolution_engine: EvolutionEngine) -> None:
        self.evolution_engine = evolution_engine

    def evolve(self, packet: EvaluationPacket) -> EvolutionPacket:
        return evolve_evaluation_packet(packet, self.evolution_engine)
