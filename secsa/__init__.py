"""Top-level exports for the refactored SECSA builder core."""

from secsa.env import load_project_env


load_project_env()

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
]


def __getattr__(name: str):
    if name in {"BuilderProblem", "BuilderStats", "ConceptCluster", "GraphBuildResult", "StrategyDraft"}:
        from secsa.core.builder_stats import BuilderStats
        from secsa.core.builder_types import BuilderProblem, ConceptCluster, GraphBuildResult, StrategyDraft

        exports = {
            "BuilderProblem": BuilderProblem,
            "BuilderStats": BuilderStats,
            "ConceptCluster": ConceptCluster,
            "GraphBuildResult": GraphBuildResult,
            "StrategyDraft": StrategyDraft,
        }
        return exports[name]

    if name in {"CognitiveState", "estimate_mastery"}:
        from secsa.core.state import CognitiveState, estimate_mastery

        exports = {
            "CognitiveState": CognitiveState,
            "estimate_mastery": estimate_mastery,
        }
        return exports[name]

    if name in {
        "AgentPort",
        "AgentRunConfig",
        "AgentRunResult",
        "Episode",
        "EvaluationPacket",
        "EvolutionPacket",
        "ProblemContext",
        "StudentProfile",
    }:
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

        exports = {
            "AgentPort": AgentPort,
            "AgentRunConfig": AgentRunConfig,
            "AgentRunResult": AgentRunResult,
            "Episode": Episode,
            "EvaluationPacket": EvaluationPacket,
            "EvolutionPacket": EvolutionPacket,
            "ProblemContext": ProblemContext,
            "StudentProfile": StudentProfile,
        }
        return exports[name]

    if name in {"SECSABuilder", "SECSABuilderConfig", "SECSAKnowledgeGraphBuilder"}:
        from secsa.core.builder import SECSABuilder, SECSAKnowledgeGraphBuilder
        from secsa.core.config import SECSABuilderConfig

        exports = {
            "SECSABuilder": SECSABuilder,
            "SECSABuilderConfig": SECSABuilderConfig,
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

    raise AttributeError(f"module 'secsa' has no attribute {name!r}")
