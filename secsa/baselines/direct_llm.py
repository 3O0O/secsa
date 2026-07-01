"""Direct prompt-only LLM baseline for learner-response simulation."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

from secsa.core.harness import AgentRunConfig, AgentRunResult, Episode
from secsa.core.llm_backends import LLMBackendConfig, OpenAICompatibleLLM
from secsa.core.ports import format_episode_for_reasoner


def _clean_json_text(text: str) -> str:
    text = re.sub(r"```json\s*", "", text or "", flags=re.IGNORECASE)
    text = re.sub(r"```\s*", "", text)
    return text.strip()


def parse_direct_llm_response(text: str) -> Dict[str, Any]:
    cleaned = _clean_json_text(text)
    if not cleaned:
        return {}
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {"final_answer": cleaned}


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


def _as_probability(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    if probability < 0.0 or probability > 1.0:
        return None
    return probability


class DirectLLMBaseline:
    """Prompt-only learner-agent baseline with no cognitive graph."""

    name = "direct_llm"

    def __init__(
        self,
        llm: Any | None = None,
        *,
        llm_config: LLMBackendConfig | None = None,
    ) -> None:
        self.llm = llm
        self.llm_config = llm_config or LLMBackendConfig.from_env()

    def _get_llm(self) -> Any:
        if self.llm is None:
            self.llm = OpenAICompatibleLLM(self.llm_config)
        return self.llm

    def llm_metadata(self) -> dict:
        if hasattr(self.llm, "metadata"):
            metadata = self.llm.metadata()
            if isinstance(metadata, dict):
                return metadata
        return self.llm_config.public_metadata()

    def _call_llm(self, prompt: str) -> str:
        llm = self._get_llm()
        if hasattr(llm, "_call"):
            return str(llm._call(prompt) or "")
        if hasattr(llm, "call"):
            return str(llm.call(prompt) or "")
        raise TypeError("DirectLLMBaseline llm must expose _call(prompt) or call(prompt).")

    def _last_llm_error(self) -> str:
        return str(getattr(self._get_llm(), "last_error", "") or "").strip()

    def build_prompt(self, episode: Episode) -> str:
        history = episode.student_profile.history[-20:]
        return "\n".join(
            [
                "You are simulating one learner's next response.",
                "Use only the visible history and current question. Do not assume hidden ground truth.",
                "Return strict JSON with keys: predicted_correct, predicted_correct_probability, predicted_choice, final_answer, rationale.",
                "",
                f"Student id: {episode.student_profile.student_id}",
                f"Recent history JSON: {json.dumps(history, ensure_ascii=False)}",
                f"KC summary JSON: {json.dumps(episode.student_profile.kc_summary, ensure_ascii=False)}",
                "",
                "Current question:",
                format_episode_for_reasoner(episode),
            ]
        )

    def run_episode(self, episode: Episode, config: AgentRunConfig) -> AgentRunResult:
        prompt = self.build_prompt(episode)
        try:
            raw_response = self._call_llm(prompt)
        except Exception as exc:
            if config.options.get("raise_on_error"):
                raise
            return AgentRunResult(
                episode_id=episode.episode_id,
                agent_name=config.agent_name or self.name,
                trace={"error": str(exc), "error_type": exc.__class__.__name__},
                runtime={"status": "failed"},
            )
        last_error = self._last_llm_error()
        if not raw_response.strip() and last_error:
            if config.options.get("raise_on_error"):
                raise RuntimeError(f"LLM call failed: {last_error}")
            return AgentRunResult(
                episode_id=episode.episode_id,
                agent_name=config.agent_name or self.name,
                trace={"error": last_error, "error_type": "LLMBackendError"},
                runtime={"status": "failed"},
                metadata={"llm": self.llm_metadata()},
            )

        parsed = parse_direct_llm_response(raw_response)
        predicted_choice = str(
            parsed.get("predicted_choice")
            or parsed.get("selected_choice")
            or parsed.get("choice")
            or ""
        ).strip()
        final_answer = str(parsed.get("final_answer") or predicted_choice or raw_response).strip()
        predicted_correct_probability = _as_probability(
            parsed.get("predicted_correct_probability")
            or parsed.get("probability_correct")
            or parsed.get("p_correct")
            or parsed.get("correctness_probability")
        )
        confidence = _as_probability(parsed.get("confidence"))
        return AgentRunResult(
            episode_id=episode.episode_id,
            agent_name=config.agent_name or self.name,
            predicted_correct=_as_bool(parsed.get("predicted_correct")),
            predicted_choice=predicted_choice,
            final_answer=final_answer,
            trace={
                "prompt": prompt,
                "raw_response": raw_response,
                "parsed": parsed,
            },
            runtime={"status": "completed"},
            metadata={
                "predicted_correct_probability": predicted_correct_probability,
                "confidence": confidence,
                "llm": self.llm_metadata(),
            },
        )
