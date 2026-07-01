"""Configuration objects for the SECSA core builder."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from secsa.paths import DEFAULT_DBE_GRAPH_PATH, DEFAULT_EMBEDDING_CACHE_DIR


def _env(*keys: str, default: Optional[str] = None) -> Optional[str]:
    for key in keys:
        value = os.environ.get(key)
        if value is not None and value != "":
            return value
    return default


def _env_bool(*keys: str, default: bool) -> bool:
    raw = _env(*keys)
    if raw is None:
        return default
    return raw.strip().lower() == "true"


@dataclass
class BuilderRuntimeConfig:
    output_graph_path: str = DEFAULT_DBE_GRAPH_PATH
    cache_dir: str = DEFAULT_EMBEDDING_CACHE_DIR
    random_seed: int = 42
    persist_graph: bool = True


@dataclass
class BuilderL1Config:
    cluster_threshold: float = 0.55
    min_cluster_size: int = 1
    explicit_label_priority: bool = True
    l0_l1_mapping_threshold: float = 0.40


@dataclass
class BuilderL2Config:
    enable_negative_strategies: bool = True
    enable_negative_strategy_bootstrap: bool = False
    negative_strategy_bootstrap_prob: float = 0.0
    low_score_threshold: float = 0.50
    min_negative_support: int = 2
    min_wrong_evidence_count: int = 3
    min_wrong_evidence_concentration: float = 0.60


@dataclass
class BuilderL3Config:
    reuse_threshold: float = 0.88
    trap_dedup_threshold: float = 0.90
    inject_traps: bool = False
    trap_injection_prob: float = 0.0


@dataclass
class BuilderMasteryConfig:
    base_mastery_correct: float = 0.80
    base_mastery_wrong: float = 0.10


@dataclass
class SECSABuilderConfig:
    runtime: BuilderRuntimeConfig = field(default_factory=BuilderRuntimeConfig)
    l1: BuilderL1Config = field(default_factory=BuilderL1Config)
    l2: BuilderL2Config = field(default_factory=BuilderL2Config)
    l3: BuilderL3Config = field(default_factory=BuilderL3Config)
    mastery: BuilderMasteryConfig = field(default_factory=BuilderMasteryConfig)
    domain: str = "generic"
    dataset_name: str = "dbe_kt22"

    @classmethod
    def from_env(cls) -> "SECSABuilderConfig":
        return cls(
            runtime=BuilderRuntimeConfig(
                output_graph_path=_env("SECSA_BUILDER_OUTPUT", default=DEFAULT_DBE_GRAPH_PATH) or DEFAULT_DBE_GRAPH_PATH,
                cache_dir=_env("SECSA_BUILDER_CACHE_DIR", default=DEFAULT_EMBEDDING_CACHE_DIR) or DEFAULT_EMBEDDING_CACHE_DIR,
                random_seed=int(_env("SECSA_BUILDER_RANDOM_SEED", default="42")),
                persist_graph=_env_bool("SECSA_BUILDER_PERSIST_GRAPH", default=True),
            ),
            l1=BuilderL1Config(
                cluster_threshold=float(_env("SECSA_BUILDER_L1_CLUSTER_THRESHOLD", default="0.55")),
                min_cluster_size=int(_env("SECSA_BUILDER_L1_MIN_CLUSTER_SIZE", default="1")),
                explicit_label_priority=_env_bool("SECSA_BUILDER_L1_EXPLICIT_LABEL_PRIORITY", default=True),
                l0_l1_mapping_threshold=float(_env("SECSA_BUILDER_L0_L1_MAPPING_THRESHOLD", default="0.40")),
            ),
            l2=BuilderL2Config(
                enable_negative_strategies=_env_bool("SECSA_BUILDER_ENABLE_NEGATIVE_STRATEGIES", default=True),
                enable_negative_strategy_bootstrap=_env_bool("SECSA_BUILDER_ENABLE_NEGATIVE_BOOTSTRAP", default=False),
                negative_strategy_bootstrap_prob=float(_env("SECSA_BUILDER_NEGATIVE_BOOTSTRAP_PROB", default="0.0")),
                low_score_threshold=float(_env("SECSA_BUILDER_LOW_SCORE_THRESHOLD", default="0.50")),
                min_negative_support=int(_env("SECSA_BUILDER_MIN_NEGATIVE_SUPPORT", default="2")),
                min_wrong_evidence_count=int(_env("SECSA_BUILDER_MIN_WRONG_EVIDENCE_COUNT", default="3")),
                min_wrong_evidence_concentration=float(
                    _env("SECSA_BUILDER_MIN_WRONG_EVIDENCE_CONCENTRATION", default="0.60")
                ),
            ),
            l3=BuilderL3Config(
                reuse_threshold=float(_env("SECSA_BUILDER_L3_REUSE_THRESHOLD", default="0.88")),
                trap_dedup_threshold=float(_env("SECSA_BUILDER_TRAP_DEDUP_THRESHOLD", default="0.90")),
                inject_traps=_env_bool("SECSA_BUILDER_INJECT_TRAPS", default=False),
                trap_injection_prob=float(_env("SECSA_BUILDER_TRAP_INJECTION_PROB", default="0.0")),
            ),
            mastery=BuilderMasteryConfig(
                base_mastery_correct=float(_env("SECSA_BUILDER_BASE_MASTERY_CORRECT", default="0.80")),
                base_mastery_wrong=float(_env("SECSA_BUILDER_BASE_MASTERY_WRONG", default="0.10")),
            ),
            domain=_env("SECSA_BUILDER_DOMAIN", default="generic") or "generic",
            dataset_name=_env("SECSA_BUILDER_DATASET", default="dbe_kt22") or "dbe_kt22",
        )

    @classmethod
    def from_legacy_kg_config(cls, kg_config: Dict[str, Any]) -> "SECSABuilderConfig":
        return cls(
            runtime=BuilderRuntimeConfig(
                output_graph_path=kg_config.get("output_file", DEFAULT_DBE_GRAPH_PATH),
                cache_dir=kg_config.get("cache_dir", DEFAULT_EMBEDDING_CACHE_DIR),
            ),
            l1=BuilderL1Config(
                cluster_threshold=kg_config.get("l1_cluster_threshold", 0.55),
                min_cluster_size=kg_config.get("min_cluster_size", 1),
                l0_l1_mapping_threshold=kg_config.get("l0_l1_mapping_threshold", 0.40),
            ),
            l2=BuilderL2Config(
                low_score_threshold=kg_config.get("low_score_threshold", 0.50),
            ),
            l3=BuilderL3Config(),
            mastery=BuilderMasteryConfig(
                base_mastery_correct=kg_config.get("base_mastery_correct", 0.80),
                base_mastery_wrong=kg_config.get("base_mastery_wrong", 0.10),
            ),
            domain=kg_config.get("domain", "physics"),
            dataset_name=kg_config.get("dataset_name", "legacy_json"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
