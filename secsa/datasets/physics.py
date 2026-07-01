"""Legacy physics adapter for the refactored SECSA builder."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from secsa.core.builder_io import load_legacy_json_builder_problems
from secsa.core.builder_types import BuilderProblem
from secsa.datasets.base import DatasetAdapter, ReasonerProblem, StudentSession
from secsa.paths import DEFAULT_LEGACY_PHYSICS_DATA_PATH


def _env(*keys: str, default: Optional[str] = None) -> Optional[str]:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default


@dataclass
class LegacyPhysicsConfig:
    json_path: str = DEFAULT_LEGACY_PHYSICS_DATA_PATH

    @classmethod
    def from_env(cls) -> "LegacyPhysicsConfig":
        return cls(
            json_path=_env(
                "SECSA_PHYSICS_DATA_PATH",
                "SECSA_LEGACY_JSON_PATH",
                default=DEFAULT_LEGACY_PHYSICS_DATA_PATH,
            )
            or DEFAULT_LEGACY_PHYSICS_DATA_PATH
        )


class LegacyPhysicsAdapter(DatasetAdapter):
    """Builder-facing adapter for the legacy physics JSON dataset."""

    name = "physics"
    domain = "physics"

    def __init__(self, config: Optional[LegacyPhysicsConfig] = None) -> None:
        super().__init__()
        self.config = config or LegacyPhysicsConfig.from_env()

    @classmethod
    def from_env(cls) -> "LegacyPhysicsAdapter":
        return cls(LegacyPhysicsConfig.from_env())

    def load(self) -> List[StudentSession]:
        raise NotImplementedError(
            "LegacyPhysicsAdapter only supports builder input export via load_builder_problems()."
        )

    def load_builder_problems(self) -> List[BuilderProblem]:
        problems = load_legacy_json_builder_problems(
            self.config.json_path,
            dataset_name=self.name,
        )
        self.load_stats = {
            "builder_problem_count": len(problems),
            "source_path": self.config.json_path,
        }
        return problems

    def load_reasoner_problems(self) -> List[ReasonerProblem]:
        builder_problems = self.load_builder_problems()
        problems = [
            ReasonerProblem(
                problem_id=problem.problem_id,
                problem_text=problem.text,
                metadata={
                    "dataset": self.name,
                    "knowledge": problem.metadata.get("raw_data", {}).get("know_name", ""),
                    "source_path": self.config.json_path,
                },
            )
            for problem in builder_problems
        ]
        self.load_stats["reasoner_problem_count"] = len(problems)
        return problems


__all__ = [
    "LegacyPhysicsConfig",
    "LegacyPhysicsAdapter",
]
