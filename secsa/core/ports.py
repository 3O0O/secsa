"""AgentPort implementations for SECSA core agents."""

from __future__ import annotations

import inspect
from typing import Any, Optional

from secsa.actuation import (
    match_choice_from_answer,
    select_choice_from_answer,
    select_choice_from_trace,
)
from secsa.core.harness import AgentRunConfig, AgentRunResult, Episode
from secsa.core.traces import normalize_trace_dict
from secsa.harness.student_context import format_student_context_for_reasoner


def format_episode_for_reasoner(episode: Episode) -> str:
    """Create a reasoner prompt without leaking hidden choice correctness."""

    problem_text = episode.problem_context.problem_text.strip()
    choices = episode.problem_context.choices
    if not choices or "choices:" in problem_text.lower():
        return problem_text

    choice_lines = []
    for choice in choices:
        choice_id = str(choice.get("id", "")).strip()
        choice_text = str(choice.get("text", "")).strip()
        if choice_id and choice_text:
            choice_lines.append(f"{choice_id}. {choice_text}")
        elif choice_text:
            choice_lines.append(choice_text)

    if not choice_lines:
        return problem_text
    return problem_text + "\n\nChoices:\n" + "\n".join(choice_lines)


def _reasoner_accepts_parameter(reasoner: Any, parameter_name: str) -> bool:
    try:
        signature = inspect.signature(reasoner.reason)
    except (TypeError, ValueError, AttributeError):
        return True
    parameters = signature.parameters.values()
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or parameter.name == parameter_name
        for parameter in parameters
    )


def _visible_choices(choices: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "id": str(choice.get("id", "")).strip(),
            "text": str(choice.get("text", "")).strip(),
        }
        for choice in (choices or [])
    ]


def _calibrate_visible_choice(
    *,
    reasoner: Any,
    episode: Episode,
    problem_text: str,
    student_context: str,
    trace_dict: dict[str, Any],
    initial_choice: str,
) -> tuple[Optional[Any], dict[str, Any]]:
    if not hasattr(reasoner, "calibrate_choice"):
        return None, {}

    raw = reasoner.calibrate_choice(
        problem_text=problem_text,
        choices=_visible_choices(episode.problem_context.choices),
        student_context=student_context,
        trace=trace_dict,
        initial_choice=initial_choice,
    )
    metadata = raw if isinstance(raw, dict) else {"raw": str(raw or "")}
    selected = ""
    if isinstance(raw, dict):
        selected = str(raw.get("selected_choice", "")).strip()
    else:
        selected = str(raw or "").strip()
    if not selected:
        return None, metadata
    selection = select_choice_from_answer(
        selected,
        episode.problem_context.choices,
        source="choice_calibration",
    )
    return selection if selection.predicted_choice else None, metadata


class SECSAAgentPort:
    """Thin harness adapter around `SECSAReasoner`."""

    name = "secsa_reasoner"

    def __init__(
        self,
        *,
        graph_path: Optional[str] = None,
        reasoner: Optional[Any] = None,
        evolution: Optional[Any] = None,
        reasoner_ablations: Optional[dict] = None,
    ) -> None:
        self.graph_path = graph_path
        self._reasoner = reasoner
        self.evolution = evolution
        self.reasoner_ablations = reasoner_ablations or {}

    def _get_reasoner(self) -> Any:
        if self._reasoner is None:
            from secsa.core.reasoner import SECSAReasoner

            kwargs = {}
            if self.graph_path:
                kwargs["graph_path"] = self.graph_path
            if self.evolution is not None:
                kwargs["evolution"] = self.evolution
            if self.reasoner_ablations:
                kwargs["ablations"] = self.reasoner_ablations
            self._reasoner = SECSAReasoner(**kwargs)
        return self._reasoner

    def run_episode(self, episode: Episode, config: AgentRunConfig) -> AgentRunResult:
        problem_text = format_episode_for_reasoner(episode)
        student_context = format_student_context_for_reasoner(episode)
        reasoner = self._get_reasoner()
        use_problem_kc_labels = bool(config.options.get("use_problem_kc_labels", False))
        concept_labels = []
        if use_problem_kc_labels:
            concept_labels = [
                str(label).strip()
                for label in (episode.problem_context.kc_names or [])
                if str(label).strip()
            ]

        try:
            reason_kwargs = {
                "problem_text": problem_text,
                "problem_id": episode.problem_context.problem_id,
            }
            if concept_labels and _reasoner_accepts_parameter(reasoner, "concept_labels"):
                reason_kwargs["concept_labels"] = concept_labels
            if student_context and _reasoner_accepts_parameter(reasoner, "student_context"):
                reason_kwargs["student_context"] = student_context
            trace = reasoner.reason(**reason_kwargs)
        except Exception as exc:
            if config.options.get("raise_on_error"):
                raise
            return AgentRunResult(
                episode_id=episode.episode_id,
                agent_name=config.agent_name or self.name,
                trace={"error": str(exc), "error_type": exc.__class__.__name__},
                runtime={"status": "failed"},
            )

        trace_dict = normalize_trace_dict(trace.to_dict() if hasattr(trace, "to_dict") else trace)
        final_answer = str(getattr(trace, "final_answer", "") or trace_dict.get("final_answer", ""))
        choice_selection = select_choice_from_trace(
            trace_dict,
            episode.problem_context.choices,
            final_answer=final_answer,
        )
        calibration_metadata: dict[str, Any] = {}
        if config.options.get("calibrate_visible_choice", False):
            calibrated_selection, calibration_metadata = _calibrate_visible_choice(
                reasoner=reasoner,
                episode=episode,
                problem_text=problem_text,
                student_context=student_context,
                trace_dict=trace_dict,
                initial_choice=choice_selection.predicted_choice,
            )
            if calibrated_selection is not None:
                if choice_selection.method.startswith("semantic_"):
                    calibration_metadata = dict(calibration_metadata)
                    calibration_metadata["ignored_by_semantic_trace"] = calibrated_selection.to_dict()
                else:
                    choice_selection = calibrated_selection
        return AgentRunResult(
            episode_id=episode.episode_id,
            agent_name=config.agent_name or self.name,
            predicted_correct=None,
            predicted_choice=choice_selection.predicted_choice,
            final_answer=final_answer,
            trace=trace_dict,
            runtime={"status": "completed"},
            metadata={
                "graph_path": self.graph_path or "",
                "reasoner_ablations": self.reasoner_ablations,
                "choice_mapping": choice_selection.method,
                "choice_selection": choice_selection.to_dict(),
                "choice_calibration": calibration_metadata,
                "student_context_used": bool(student_context),
            },
        )
