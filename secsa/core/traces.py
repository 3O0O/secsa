"""Trace normalization helpers shared by harness adapters."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List


def to_plain_data(value: Any) -> Any:
    """Convert trace values into JSON-friendly Python data."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if is_dataclass(value) and not isinstance(value, type):
        return to_plain_data(asdict(value))

    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return to_plain_data(value.to_dict())
        except Exception:
            return str(value)

    if isinstance(value, dict):
        return {str(key): to_plain_data(item) for key, item in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [to_plain_data(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass

    return str(value)


def normalize_execution_step(step: Any) -> Dict[str, Any]:
    """Normalize a legacy reasoner step into a stable harness step shape."""

    step_data = to_plain_data(step)
    if not isinstance(step_data, dict):
        return {"raw": step_data}

    output = step_data.get("output")
    if isinstance(output, dict):
        if not step_data.get("result"):
            step_data["result"] = (
                output.get("intermediate_result")
                or output.get("result")
                or output.get("text")
                or ""
            )
        if not isinstance(step_data.get("variables"), dict):
            variables = output.get("extracted_variables") or output.get("variables") or {}
            step_data["variables"] = variables if isinstance(variables, dict) else {}

    if not step_data.get("result"):
        step_data["result"] = (
            step_data.get("intermediate_result")
            or step_data.get("step_result")
            or ""
        )

    if not isinstance(step_data.get("variables"), dict):
        variables = step_data.get("extracted_variables") or {}
        step_data["variables"] = variables if isinstance(variables, dict) else {}

    return step_data


def normalize_execution_steps(steps: Iterable[Any] | None) -> List[Dict[str, Any]]:
    return [normalize_execution_step(step) for step in steps or []]


def normalize_trace_dict(trace: Any) -> Dict[str, Any]:
    """Normalize a trace object/dict for artifacts, choice selection, and evolution."""

    trace_data = to_plain_data(trace)
    if not isinstance(trace_data, dict):
        return {}

    trace_data["execution_steps"] = normalize_execution_steps(trace_data.get("execution_steps"))
    return trace_data
