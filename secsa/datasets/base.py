"""Dataset-agnostic base schema and adapter contracts for SECSA."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List

if TYPE_CHECKING:
    from secsa.core.builder_types import BuilderProblem


@dataclass
class ReasonerProblem:
    """Dataset-neutral problem statement consumed by the core reasoner."""

    problem_id: str
    problem_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "problem_text": self.problem_text,
            "metadata": self.metadata,
        }


@dataclass
class CanonicalRecord:
    """Dataset-neutral interaction record consumed by the core loop."""

    student_id: str
    exercise_id: str
    interaction_id: str
    elapsed_seconds: float
    true_correct: int
    kc_list: List[str]
    kc_names: List[str]
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "student_id": self.student_id,
            "exercise_id": self.exercise_id,
            "interaction_id": self.interaction_id,
            "elapsed_seconds": self.elapsed_seconds,
            "true_correct": self.true_correct,
            "kc_list": self.kc_list,
            "kc_names": self.kc_names,
        }


@dataclass
class StudentSession:
    """Canonical per-student ordered interaction stream."""

    student_id: str
    records: List[CanonicalRecord] = field(default_factory=list)

    @property
    def n_records(self) -> int:
        return len(self.records)


class DatasetAdapter(ABC):
    """Base adapter: dataset-specific parsing lives here, not in core."""

    name: str = "base"

    def __init__(self) -> None:
        self.load_stats: Dict[str, Any] = {}

    @abstractmethod
    def load(self) -> List[StudentSession]:
        """Load raw dataset files into canonical ordered student sessions."""

    def load_builder_problems(self) -> List["BuilderProblem"]:
        """Optional question-level export for the SECSA builder."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement load_builder_problems()"
        )

    def load_reasoner_problems(self) -> List[ReasonerProblem]:
        """Optional problem export for the core reasoner."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement load_reasoner_problems()"
        )

    def compute_global_prior(self, sessions: List[StudentSession]) -> Dict[str, float]:
        """Optional shared utility for cold-start priors over KC labels."""
        kc_correct: Dict[str, List[int]] = defaultdict(list)
        for session in sessions:
            for rec in session.records:
                for kc in rec.kc_list:
                    kc_correct[kc].append(rec.true_correct)

        prior: Dict[str, float] = {}
        for kc, corrects in kc_correct.items():
            prior[kc] = sum(corrects) / len(corrects) if corrects else 0.5
        return prior
