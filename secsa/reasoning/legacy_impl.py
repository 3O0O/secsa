"""Compatibility exports for the pre-split SECSA reasoner implementation.

The implementation now lives in focused modules under ``secsa.reasoning``.
This module remains so older imports such as
``secsa.core._legacy_reasoner_impl`` keep working while downstream callers
move to the split modules.
"""

from secsa.reasoning.actuation import calibrate_choice_with_llm, synthesize_answer
from secsa.reasoning.controller import HybridMatcher, SECSAController
from secsa.reasoning.executor import IRTSlipModel, SECSAExecutor
from secsa.reasoning.reasoner import SECSAReasoner
from secsa.reasoning.state import (
    ReasonerAblationConfig,
    ReasoningTrace,
    StepOutput,
    WorkingMemory,
)

__all__ = [
    "HybridMatcher",
    "IRTSlipModel",
    "ReasonerAblationConfig",
    "ReasoningTrace",
    "SECSAController",
    "SECSAExecutor",
    "SECSAReasoner",
    "StepOutput",
    "WorkingMemory",
    "calibrate_choice_with_llm",
    "synthesize_answer",
]
