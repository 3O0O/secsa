"""Auditable domain-specific choice-selection rules."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from secsa.actuation.choice_selection import (
    ChoiceSelection,
    _choice_identity,
    _selection,
    normalize_choice_text,
)


def _trace_text(trace: Dict[str, Any], final_answer: str) -> str:
    parts = [
        final_answer,
        str(trace.get("final_answer", "") or ""),
        str(trace.get("selected_strategy", "") or ""),
        str(trace.get("strategy_type", "") or ""),
    ]
    for step in trace.get("execution_steps", []) or []:
        if not isinstance(step, dict):
            continue
        parts.append(str(step.get("result", "") or ""))
        variables = step.get("variables", {}) or {}
        if isinstance(variables, dict):
            parts.extend(str(value) for value in variables.values())
    return "\n".join(part for part in parts if part)


def structural_deletion_choice(
    trace: Dict[str, Any],
    choices: List[Dict[str, Any]],
    final_answer: str,
) -> ChoiceSelection:
    """Map structural-deletion misconceptions to the closest visible command."""

    raw_trace = _trace_text(trace, final_answer)
    normalized_trace = normalize_choice_text(raw_trace)
    structural_markers = (
        "structural deletion",
        "schema",
        "table structure",
        "remaining_structure",
        "remaining structure",
        "relation structure",
        "relation schema",
    )
    if not any(marker in normalized_trace for marker in structural_markers):
        return ChoiceSelection(source="trace")
    if "drop" not in normalized_trace and "structur" not in normalized_trace:
        return ChoiceSelection(source="trace")

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for choice in choices:
        _, choice_text = _choice_identity(choice)
        normalized_choice = normalize_choice_text(choice_text)
        if not normalized_choice:
            continue
        score = 0.0
        if "drop" in normalized_choice:
            score += 2.0
        if "table" in normalized_choice or "schema" in normalized_choice:
            score += 2.0
        if "relation" in normalized_choice:
            score += 0.5
        if "from" in normalized_choice:
            score -= 0.75
        if "delete" in normalized_choice:
            score -= 0.5
        if score > 0:
            scored.append((score, choice))

    if not scored:
        return ChoiceSelection(source="trace")
    scored.sort(key=lambda item: item[0], reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return ChoiceSelection(
            method="ambiguous_structural_deletion",
            evidence=raw_trace[:500],
            source="trace.semantic_structural_deletion",
            confidence=0.0,
        )
    if scored[0][0] < 3.0:
        return ChoiceSelection(source="trace")
    return _selection(
        scored[0][1],
        method="semantic_structural_deletion",
        evidence=raw_trace,
        source="trace.semantic_structural_deletion",
        confidence=0.8,
    )


__all__ = ["structural_deletion_choice"]
