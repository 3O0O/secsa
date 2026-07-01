"""SECSA core package exports."""

from secsa.core.builder_stats import BuilderStats
from secsa.core.builder_types import BuilderProblem, ConceptCluster, GraphBuildResult, StrategyDraft
from secsa.core.config import SECSABuilderConfig
from secsa.core.harness import (
    AgentPort,
    AgentRunConfig,
    AgentRunResult,
    Episode,
    EvaluationPacket,
    EvolutionPacket,
    ProblemContext,
    StudentProfile,
)
from secsa.actuation import (
    ChoiceSelection,
    normalize_choice_text,
    select_choice_from_answer,
    select_choice_from_trace,
)
from secsa.core.ports import SECSAAgentPort, format_episode_for_reasoner, match_choice_from_answer
from secsa.core.state import CognitiveState, estimate_mastery

__all__ = [
    "SECSABuilder",
    "SECSAKnowledgeGraphBuilder",
    "SECSAReasoner",
    "ReasoningTrace",
    "SECSABuilderConfig",
    "BuilderProblem",
    "ConceptCluster",
    "StrategyDraft",
    "GraphBuildResult",
    "BuilderStats",
    "CognitiveState",
    "estimate_mastery",
    "AgentPort",
    "AgentRunConfig",
    "AgentRunResult",
    "Episode",
    "EvaluationPacket",
    "EvolutionPacket",
    "ProblemContext",
    "StudentProfile",
    "ChoiceSelection",
    "normalize_choice_text",
    "select_choice_from_answer",
    "select_choice_from_trace",
    "SECSAAgentPort",
    "format_episode_for_reasoner",
    "match_choice_from_answer",
]


def __getattr__(name: str):
    if name in {"SECSABuilder", "SECSAKnowledgeGraphBuilder"}:
        from secsa.core.builder import SECSABuilder, SECSAKnowledgeGraphBuilder

        exports = {
            "SECSABuilder": SECSABuilder,
            "SECSAKnowledgeGraphBuilder": SECSAKnowledgeGraphBuilder,
        }
        return exports[name]
    if name in {"SECSAReasoner", "ReasoningTrace"}:
        from secsa.core.reasoner import ReasoningTrace, SECSAReasoner

        exports = {
            "SECSAReasoner": SECSAReasoner,
            "ReasoningTrace": ReasoningTrace,
        }
        return exports[name]
    raise AttributeError(f"module 'secsa.core' has no attribute {name!r}")
