"""Typed structures for the SECSA builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import networkx as nx


@dataclass
class BuilderProblem:
    problem_id: str
    text: str
    solution: str = ""
    cohort_accuracy: float = 0.5
    n_attempts: int = 0
    n_correct: int = 0
    wrong_evidence: List[str] = field(default_factory=list)
    concept_labels: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        problem_id: str,
        text: str,
        solution: str = "",
        cohort_accuracy: Optional[float] = None,
        n_attempts: int = 0,
        n_correct: int = 0,
        wrong_evidence: Optional[List[str]] = None,
        concept_labels: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        score: Optional[float] = None,
    ) -> None:
        self.problem_id = problem_id
        self.text = text
        self.solution = solution
        self.metadata = metadata or {}
        self.wrong_evidence = list(wrong_evidence or [])
        self.concept_labels = list(concept_labels or [])

        inferred_attempts = self._coerce_int(
            n_attempts
            or self.metadata.get("labeled_attempts")
            or self.metadata.get("attempts")
            or 0
        )
        inferred_correct = self._coerce_int(
            n_correct
            or self.metadata.get("correct_attempts")
            or 0
        )
        if inferred_attempts > 0:
            inferred_correct = max(0, min(inferred_correct, inferred_attempts))
        elif inferred_correct > 0:
            inferred_attempts = inferred_correct

        resolved_accuracy = cohort_accuracy
        if resolved_accuracy is None and inferred_attempts > 0:
            resolved_accuracy = inferred_correct / inferred_attempts
        if resolved_accuracy is None:
            resolved_accuracy = score if score is not None else 0.5

        self.cohort_accuracy = self._normalize_ratio(resolved_accuracy)
        self.n_attempts = inferred_attempts
        self.n_correct = inferred_correct

    @staticmethod
    def _coerce_int(value: Any) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _normalize_ratio(value: Any) -> float:
        try:
            ratio = float(value)
        except (TypeError, ValueError):
            return 0.5
        return max(0.0, min(1.0, ratio))

    def normalized_cohort_accuracy(self) -> float:
        return self._normalize_ratio(self.cohort_accuracy)

    def normalized_score(self) -> float:
        """Legacy compatibility alias for older score-based call sites."""
        return self.normalized_cohort_accuracy()

    @property
    def score(self) -> float:
        """Legacy compatibility alias for pre-refactor builder callers."""
        return self.cohort_accuracy

    @score.setter
    def score(self, value: float) -> None:
        self.cohort_accuracy = self._normalize_ratio(value)


@dataclass
class ConceptCluster:
    l1_id: str
    name: str
    definition: str
    source: str
    problem_indices: List[int] = field(default_factory=list)
    support_size: int = 0
    cohort_accuracy: float = 0.5


@dataclass
class StrategyDraft:
    l1_id: str
    l1_name: str
    strategy_id: str
    strategy_name: str
    strategy_type: str
    cohort_accuracy: float
    support_size: int
    problem_support_size: int = 0
    support_problem_indices: List[int] = field(default_factory=list)
    wrong_evidence: List[str] = field(default_factory=list)
    wrong_evidence_count: int = 0
    wrong_evidence_concentration: float = 0.0
    trigger: str = ""
    description: str = ""

    @property
    def avg_score(self) -> float:
        """Legacy compatibility alias for older builder internals."""
        return self.cohort_accuracy


@dataclass
class GraphBuildResult:
    graph: nx.DiGraph
    problems: List[BuilderProblem]
    stats: Dict[str, Any]
    dataset_meta: Dict[str, Any]
