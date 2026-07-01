"""Deterministic DBE-KT22 response evaluation."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from secsa.core.harness import AgentRunResult, Episode, EvaluationPacket


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def resolve_choice(value: Any, choices: list[Dict[str, Any]]) -> Dict[str, str]:
    """Resolve a predicted/true choice id or text against episode choices."""

    if value is None or str(value).strip() == "":
        return {"id": "", "text": ""}

    raw = str(value).strip()
    normalized = _normalize_text(raw)
    for choice in choices:
        choice_id = str(choice.get("id", "")).strip()
        choice_text = str(choice.get("text", "")).strip()
        if normalized == _normalize_text(choice_id) or normalized == _normalize_text(choice_text):
            return {"id": choice_id, "text": choice_text}

    return {"id": raw, "text": raw}


def _choice_accuracy(predicted: Dict[str, str], truth: Dict[str, str]) -> Optional[float]:
    if not predicted.get("text") or not truth.get("text"):
        return None
    if _normalize_text(predicted["text"]) == _normalize_text(truth["text"]):
        return 1.0
    if predicted.get("id") and truth.get("id") and _normalize_text(predicted["id"]) == _normalize_text(truth["id"]):
        return 1.0
    return 0.0


def _choice_is_correct(choice: Dict[str, str], choices: list[Dict[str, Any]]) -> Optional[float]:
    if not choice.get("text") and not choice.get("id"):
        return None

    labeled_choices = [item for item in choices if "is_correct" in item]
    if not labeled_choices:
        return None

    for item in labeled_choices:
        candidate = resolve_choice(item.get("id") or item.get("text"), choices)
        same_text = _normalize_text(candidate.get("text")) == _normalize_text(choice.get("text"))
        same_id = (
            bool(candidate.get("id"))
            and bool(choice.get("id"))
            and _normalize_text(candidate.get("id")) == _normalize_text(choice.get("id"))
        )
        if same_text or same_id:
            return 1.0 if bool(item.get("is_correct")) else 0.0
    return None


def _as_probability(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    if probability < 0.0 or probability > 1.0:
        return None
    return probability


def _extract_nested_probability(container: Dict[str, Any], keys: tuple[str, ...]) -> Optional[float]:
    for key in keys:
        probability = _as_probability(container.get(key))
        if probability is not None:
            return probability
    return None


def _predicted_correct_probability(run_result: AgentRunResult) -> Optional[float]:
    explicit_keys = (
        "predicted_correct_probability",
        "probability_correct",
        "p_correct",
        "correctness_probability",
    )
    probability = _extract_nested_probability(run_result.metadata or {}, explicit_keys)
    if probability is not None:
        return probability

    trace = run_result.trace or {}
    if isinstance(trace, dict):
        probability = _extract_nested_probability(trace, explicit_keys)
        if probability is not None:
            return probability
        parsed = trace.get("parsed")
        if isinstance(parsed, dict):
            probability = _extract_nested_probability(parsed, explicit_keys)
            if probability is not None:
                return probability

    confidence = _extract_nested_probability(run_result.metadata or {}, ("predicted_correct_confidence", "confidence"))
    if confidence is None and isinstance(trace, dict):
        confidence = _extract_nested_probability(trace, ("predicted_correct_confidence", "confidence"))
        parsed = trace.get("parsed")
        if confidence is None and isinstance(parsed, dict):
            confidence = _extract_nested_probability(parsed, ("predicted_correct_confidence", "confidence"))

    if confidence is None or run_result.predicted_correct is None:
        return None
    return confidence if bool(run_result.predicted_correct) else 1.0 - confidence


def evaluate_dbe_response(episode: Episode, run_result: AgentRunResult) -> EvaluationPacket:
    true_correct = bool(episode.ground_truth.get("true_correct", False))
    choices = episode.problem_context.choices
    truth_choice = resolve_choice(
        episode.ground_truth.get("selected_choice_text")
        or episode.ground_truth.get("selected_choice_id"),
        choices,
    )
    predicted_choice = resolve_choice(run_result.predicted_choice, choices)
    choice_accuracy = _choice_accuracy(predicted_choice, truth_choice)
    predicted_choice_is_correct = _choice_is_correct(predicted_choice, choices)
    true_choice_is_correct = _choice_is_correct(truth_choice, choices)
    predicted_correct = run_result.predicted_correct
    predicted_correct_source = "explicit"
    if predicted_correct is None and predicted_choice_is_correct is not None:
        predicted_correct = bool(predicted_choice_is_correct)
        predicted_correct_source = "predicted_choice_correctness"
    elif predicted_correct is None:
        predicted_correct_source = ""
    correctness_accuracy = (
        None
        if predicted_correct is None
        else 1.0 if bool(predicted_correct) == true_correct else 0.0
    )
    predicted_correct_probability = _predicted_correct_probability(run_result)

    metrics = {
        "correctness_accuracy": correctness_accuracy,
        "choice_accuracy": choice_accuracy,
        "has_correctness_prediction": 1.0 if predicted_correct is not None else 0.0,
        "has_correctness_probability": 1.0 if predicted_correct_probability is not None else 0.0,
        "has_choice_prediction": 1.0 if predicted_choice.get("text") else 0.0,
        "true_correct": 1.0 if true_correct else 0.0,
        "predicted_correct": None if predicted_correct is None else 1.0 if predicted_correct else 0.0,
        "predicted_correct_probability": predicted_correct_probability,
        "true_choice_is_correct": true_choice_is_correct,
        "predicted_choice_is_correct": predicted_choice_is_correct,
    }
    trace_quality = {
        "predicted_choice_id": predicted_choice.get("id", ""),
        "predicted_choice_text": predicted_choice.get("text", ""),
        "predicted_correct_source": predicted_correct_source,
        "true_choice_id": truth_choice.get("id", ""),
        "true_choice_text": truth_choice.get("text", ""),
    }
    return EvaluationPacket(
        episode=episode,
        run_result=run_result,
        metrics=metrics,
        trace_quality=trace_quality,
    )


class DBEResponseEvaluator:
    name = "dbe_response"

    def evaluate(self, episode: Episode, run_result: AgentRunResult) -> EvaluationPacket:
        return evaluate_dbe_response(episode, run_result)
