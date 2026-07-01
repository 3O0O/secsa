"""Experiment harness contracts for SECSA learner-response simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol


@dataclass(frozen=True)
class StudentProfile:
    student_id: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    kc_summary: Dict[str, Any] = field(default_factory=dict)
    question_summary: Dict[str, Any] = field(default_factory=dict)
    natural_language_profile: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProblemContext:
    problem_id: str
    problem_text: str
    choices: List[Dict[str, Any]] = field(default_factory=list)
    kc_ids: List[str] = field(default_factory=list)
    kc_names: List[str] = field(default_factory=list)
    difficulty: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    student_profile: StudentProfile
    problem_context: ProblemContext
    split: str
    ground_truth: Dict[str, Any] = field(default_factory=dict)
    random_seed: int = 42
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentRunConfig:
    agent_name: str
    mode: str = "static"
    random_seed: int = 42
    options: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentRunResult:
    episode_id: str
    agent_name: str
    predicted_correct: Optional[bool] = None
    predicted_choice: Optional[str] = None
    final_answer: str = ""
    trace: Dict[str, Any] = field(default_factory=dict)
    runtime: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationPacket:
    episode: Episode
    run_result: AgentRunResult
    metrics: Dict[str, Any] = field(default_factory=dict)
    trace_quality: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode": self.episode.to_dict(),
            "run_result": self.run_result.to_dict(),
            "metrics": self.metrics,
            "trace_quality": self.trace_quality,
        }


@dataclass(frozen=True)
class EvolutionPacket:
    evaluation_packet: EvaluationPacket
    feedback_signals: Dict[str, Any] = field(default_factory=dict)
    update_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluation_packet": self.evaluation_packet.to_dict(),
            "feedback_signals": self.feedback_signals,
            "update_summary": self.update_summary,
        }


class AgentPort(Protocol):
    """Common port for SECSA, Agent4Edu, and deterministic baselines."""

    name: str

    def run_episode(self, episode: Episode, config: AgentRunConfig) -> AgentRunResult:
        ...

