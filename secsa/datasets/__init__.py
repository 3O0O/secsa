"""Dataset adapter registry for SECSA."""

from __future__ import annotations

from typing import Dict, Type

from secsa.datasets.base import CanonicalRecord, DatasetAdapter, StudentSession
from secsa.datasets.dbe_kt22 import DBEConfig, DBEKT22Adapter, DBEKT22Config
from secsa.datasets.episodes import (
    build_dbe_episodes,
    build_student_profile,
    problem_context_from_builder_problem,
)
from secsa.datasets.physics import LegacyPhysicsAdapter, LegacyPhysicsConfig

DATASET_REGISTRY: Dict[str, Type[DatasetAdapter]] = {
    DBEKT22Adapter.name: DBEKT22Adapter,
    LegacyPhysicsAdapter.name: LegacyPhysicsAdapter,
}


def build_dataset_adapter(dataset_name: str) -> DatasetAdapter:
    normalized = dataset_name.strip().lower()
    if normalized not in DATASET_REGISTRY:
        supported = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unsupported dataset adapter: {dataset_name}. Supported: {supported}")
    adapter_cls = DATASET_REGISTRY[normalized]
    if hasattr(adapter_cls, "from_env"):
        return adapter_cls.from_env()
    return adapter_cls()


__all__ = [
    "CanonicalRecord",
    "StudentSession",
    "DatasetAdapter",
    "DBEConfig",
    "DBEKT22Config",
    "DBEKT22Adapter",
    "build_dbe_episodes",
    "build_student_profile",
    "problem_context_from_builder_problem",
    "LegacyPhysicsConfig",
    "LegacyPhysicsAdapter",
    "DATASET_REGISTRY",
    "build_dataset_adapter",
]
