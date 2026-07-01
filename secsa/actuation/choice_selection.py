"""Visible-choice selection policies for harness agent outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class ChoiceSelection:
    """Auditable mapping from free-form agent output to a visible choice."""

    predicted_choice: str = ""
    method: str = "unmatched"
    evidence: str = ""
    source: str = ""
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_choice_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _choice_identity(choice: Dict[str, Any]) -> Tuple[str, str]:
    return str(choice.get("id", "")).strip(), str(choice.get("text", "")).strip()


def _is_answer_like_variable(name: str) -> bool:
    normalized = normalize_choice_text(name)
    if not normalized:
        return False
    answer_markers = (
        "answer",
        "choice",
        "selected",
        "option",
        "command",
        "operation",
        "result",
        "final",
        "response",
        "selection",
    )
    return any(marker in normalized for marker in answer_markers)


def _selection(
    choice: Dict[str, Any],
    *,
    method: str,
    evidence: str,
    source: str,
    confidence: float,
) -> ChoiceSelection:
    choice_id, choice_text = _choice_identity(choice)
    return ChoiceSelection(
        predicted_choice=choice_id or choice_text,
        method=method,
        evidence=str(evidence or "").strip()[:500],
        source=source,
        confidence=confidence,
    )


def _exact_match(answer: str, choices: List[Dict[str, Any]], source: str) -> ChoiceSelection:
    normalized_answer = normalize_choice_text(answer)
    for choice in choices:
        choice_id, choice_text = _choice_identity(choice)
        if choice_id and normalized_answer == normalize_choice_text(choice_id):
            return _selection(
                choice,
                method="exact_label",
                evidence=answer,
                source=source,
                confidence=1.0,
            )
        if choice_text and normalized_answer == normalize_choice_text(choice_text):
            return _selection(
                choice,
                method="exact_text",
                evidence=answer,
                source=source,
                confidence=1.0,
            )
    return ChoiceSelection(source=source)


def _label_reference(answer: str, choices: List[Dict[str, Any]], source: str) -> ChoiceSelection:
    normalized_answer = normalize_choice_text(answer)
    label_patterns = [
        r"^\s*([a-z])\s*[.)、:]",
        r"(?:option|choice|answer|选项|答案|选择)\s*(?:is|为|是|:|：)?\s*([a-z])\b",
    ]
    for pattern in label_patterns:
        label_match = re.search(pattern, normalized_answer)
        if not label_match:
            continue
        candidate_id = label_match.group(1)
        for choice in choices:
            choice_id, _ = _choice_identity(choice)
            if normalize_choice_text(choice_id) == candidate_id:
                return _selection(
                    choice,
                    method="label_reference",
                    evidence=answer,
                    source=source,
                    confidence=0.95,
                )
    return ChoiceSelection(source=source)


def _contains_short_choice(answer: str, normalized_choice: str) -> bool:
    if not normalized_choice:
        return False
    pattern = rf"(?<![\w.]){re.escape(normalized_choice)}(?![\w.])"
    return bool(re.search(pattern, normalize_choice_text(answer)))


def _text_containment(answer: str, choices: List[Dict[str, Any]], source: str) -> ChoiceSelection:
    normalized_answer = normalize_choice_text(answer)
    candidates: List[Tuple[int, Dict[str, Any]]] = []
    for choice in choices:
        _, choice_text = _choice_identity(choice)
        normalized_choice = normalize_choice_text(choice_text)
        if not normalized_choice:
            continue
        if len(normalized_choice) <= 2:
            if _contains_short_choice(answer, normalized_choice):
                candidates.append((len(normalized_choice), choice))
        elif normalized_choice in normalized_answer:
            candidates.append((len(normalized_choice), choice))

    if not candidates:
        return ChoiceSelection(source=source)
    if len(candidates) > 1:
        candidates = sorted(candidates, key=lambda item: item[0], reverse=True)
        longest = candidates[0][0]
        answer_is_much_longer = len(normalized_answer) > max(20, longest * 3)
        if candidates[0][0] == candidates[1][0] or answer_is_much_longer:
            return ChoiceSelection(
                method="ambiguous_text_match",
                evidence=answer[:500],
                source=source,
                confidence=0.0,
            )

    return _selection(
        candidates[0][1],
        method="text_containment",
        evidence=answer,
        source=source,
        confidence=0.75,
    )


def select_choice_from_answer(
    answer: str,
    choices: List[Dict[str, Any]],
    *,
    source: str = "final_answer",
) -> ChoiceSelection:
    """Map free-form text to one visible choice without using hidden labels."""

    if not answer or not choices:
        return ChoiceSelection(source=source)

    for strategy in (_exact_match, _label_reference, _text_containment):
        selection = strategy(answer, choices, source)
        if selection.predicted_choice or selection.method.startswith("ambiguous"):
            return selection
    return ChoiceSelection(source=source)


def _source_priority(source: str) -> int:
    if source == "final_answer":
        return 5
    if source == "trace.final_answer":
        return 4
    variable_match = re.search(r"\.variables\.([^.]+)$", source)
    if not variable_match:
        return 1 if ".result" in source else 0

    variable_name = normalize_choice_text(variable_match.group(1))
    direct_answer_markers = (
        "selected_answer",
        "selected_choice",
        "answer",
        "choice",
        "option",
        "selection",
        "response",
        "final",
    )
    if any(marker in variable_name for marker in direct_answer_markers):
        return 3
    if "command" in variable_name or "operation" in variable_name:
        return 2
    if "result" in variable_name:
        return 1
    return 0


def _iter_trace_candidates(trace: Dict[str, Any], final_answer: str) -> Iterable[Tuple[str, str]]:
    if final_answer:
        yield "final_answer", final_answer
    trace_answer = str(trace.get("final_answer", "") or "")
    if trace_answer and trace_answer != final_answer:
        yield "trace.final_answer", trace_answer

    for index, step in enumerate(reversed(trace.get("execution_steps", []) or [])):
        if not isinstance(step, dict):
            continue
        output = step.get("output")
        if isinstance(output, dict) and output.get("is_aware_of_error") is True:
            continue
        answer_like_variables: List[Tuple[str, str]] = []
        variables = step.get("variables", {}) or {}
        if isinstance(variables, dict):
            for key, value in variables.items():
                item = (f"execution_steps[-{index + 1}].variables.{key}", str(value))
                if _is_answer_like_variable(str(key)):
                    answer_like_variables.append(item)

        yield from answer_like_variables
        result = str(step.get("result", "") or "")
        if result:
            yield f"execution_steps[-{index + 1}].result", result

    working_memory = trace.get("working_memory", {}) or {}
    if isinstance(working_memory, dict):
        variables = working_memory.get("variables", {}) or {}
        if isinstance(variables, dict):
            for key, value in variables.items():
                if _is_answer_like_variable(str(key)):
                    yield f"working_memory.variables.{key}", str(value)


def select_choice_from_trace(
    trace: Dict[str, Any],
    choices: List[Dict[str, Any]],
    *,
    final_answer: str = "",
) -> ChoiceSelection:
    """Select a visible choice from final answer and trace outputs."""

    best_selection = None
    first_ambiguous = None
    best_rank = None
    from secsa.actuation.domain_rules import structural_deletion_choice

    structural_selection = structural_deletion_choice(trace, choices, final_answer)
    for source, candidate in _iter_trace_candidates(trace, final_answer):
        selection = select_choice_from_answer(candidate, choices, source=source)
        if selection.predicted_choice:
            rank = (selection.confidence, _source_priority(selection.source))
            if best_selection is None or rank > best_rank:
                best_selection = selection
                best_rank = rank
            continue
        if selection.method.startswith("ambiguous"):
            first_ambiguous = first_ambiguous or selection
            continue
    if structural_selection.predicted_choice:
        if best_selection is None:
            return structural_selection
        if best_selection.method not in {"exact_label", "label_reference"}:
            return structural_selection
    return best_selection or first_ambiguous or structural_selection or ChoiceSelection(source="trace")


def match_choice_from_answer(answer: str, choices: List[Dict[str, Any]]) -> str:
    """Backward-compatible helper returning only the selected choice id/text."""

    return select_choice_from_answer(answer, choices).predicted_choice
