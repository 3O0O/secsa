"""Generic external prediction import for harness-compatible baselines."""

from __future__ import annotations

from typing import Any

from secsa.core.harness import AgentRunResult


def _as_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "correct", "yes", "1"}:
        return True
    if normalized in {"false", "incorrect", "no", "0"}:
        return False
    return None


def external_record_to_run_result(record: dict, *, baseline_name: str) -> AgentRunResult:
    episode_id = str(record.get("episode_id") or record.get("id") or "").strip()
    predicted_choice = str(
        record.get("predicted_choice")
        or record.get("selected_choice")
        or record.get("choice")
        or ""
    ).strip()
    final_answer = str(record.get("final_answer") or predicted_choice or "").strip()
    metadata = dict(record.get("metadata") or {})
    for key in ("predicted_correct_probability", "confidence"):
        if key in record and key not in metadata:
            metadata[key] = record[key]
    return AgentRunResult(
        episode_id=episode_id,
        agent_name=baseline_name,
        predicted_correct=_as_bool(
            record.get("predicted_correct")
            if "predicted_correct" in record
            else record.get("correct")
        ),
        predicted_choice=predicted_choice,
        final_answer=final_answer,
        trace=dict(record.get("trace") or {}),
        runtime=dict(record.get("runtime") or {"status": "imported"}),
        metadata=metadata,
    )
