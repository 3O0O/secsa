"""Dataset-agnostic SECSA knowledge graph builder."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from sklearn.cluster import AgglomerativeClustering

from secsa.core.builder_io import load_legacy_json_builder_problems, save_graph_payload
from secsa.core.builder_stats import BuilderStats
from secsa.core.builder_types import BuilderProblem, ConceptCluster, GraphBuildResult, StrategyDraft
from secsa.core.config import SECSABuilderConfig
from secsa.core.state import estimate_mastery
from secsa.legacy.kg_modules import KGEmbedder, KGReasoningEngine

logger = logging.getLogger("secsa.core.builder")


class BuilderLLMBackend:
    """Domain-aware prompt wrapper dedicated to builder tasks."""

    def __init__(self, engine: Optional[KGReasoningEngine] = None, domain: str = "generic"):
        self.engine = engine or KGReasoningEngine()
        self.domain = domain

    @staticmethod
    def _clean_json(text: str) -> str:
        text = text or ""
        return text.replace("```json", "").replace("```", "").strip()

    def _call_json(self, prompt: str) -> Dict[str, Any]:
        try:
            raw = self.engine._call(prompt)
            return json.loads(self._clean_json(raw))
        except Exception:
            return {}

    def _call_json_list(self, prompt: str) -> List[Any]:
        try:
            raw = self.engine._call(prompt)
            data = json.loads(self._clean_json(raw))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def generate_concept_name(
        self,
        texts: Sequence[str],
        concept_label: Optional[str] = None,
    ) -> Tuple[str, str]:
        if concept_label:
            prompt = f"""
            Role: Domain Expert for {self.domain}.
            Existing concept label: {concept_label}
            Sample problems: {list(texts[:2])}
            Task: keep the label stable and write a short definition.
            Output JSON: {{"name": "{concept_label}", "definition": "Short definition"}}
            """
            data = self._call_json(prompt)
            return data.get("name", concept_label), data.get(
                "definition", f"Concept related to {concept_label}"
            )

        prompt = f"""
        Role: Domain Expert for {self.domain}.
        Sample problems: {list(texts[:3])}
        Task: identify the core concept shared by these examples.
        Output JSON: {{"name": "Concept", "definition": "Short definition"}}
        """
        data = self._call_json(prompt)
        return data.get("name", "General Concept"), data.get("definition", "")

    def generate_misconception_strategy(
        self,
        concept_name: str,
        wrong_evidence: Sequence[str],
    ) -> Dict[str, Any]:
        prompt = f"""
        Role: Pedagogical Expert for {self.domain}.
        Concept: {concept_name}
        Wrong evidence: {list(wrong_evidence[:3])}
        Task: identify one common misconception strategy.
        Output JSON:
        {{
            "name": "Misconception strategy",
            "trigger": "short trigger keywords",
            "description": "brief explanation"
        }}
        """
        return self._call_json(prompt)

    def explode_strategy_steps(
        self,
        strategy_name: str,
        strategy_type: str = "positive",
        concept_name: str = "",
        wrong_evidence: Optional[Sequence[str]] = None,
    ) -> List[str]:
        prompt = f"""
        Role: Domain Tutor for {self.domain}.
        Concept: {concept_name}
        Strategy name: {strategy_name}
        Strategy type: {strategy_type}
        Wrong evidence: {list((wrong_evidence or [])[:2])}
        Task: decompose the strategy into 3-5 atomic steps.
        Output JSON array: ["Step 1", "Step 2"]
        """
        data = self._call_json_list(prompt)
        if data:
            return [str(item).strip() for item in data if str(item).strip()]
        return ["Analyze problem", "Apply key rule", "Produce answer"]

    def diagnose_failure_point(
        self,
        problem_text: str,
        correct_steps: Sequence[str],
    ) -> Dict[str, Any]:
        prompt = f"""
        Role: Pedagogical Diagnostician for {self.domain}.
        Problem: {problem_text[:600]}
        Correct steps: {list(correct_steps)}
        Task: infer the most likely failed step.
        Output JSON:
        {{
            "failed_step_index": 1,
            "misconception": "short description"
        }}
        """
        return self._call_json(prompt)

    def hallucinate_common_error(self, correct_step_text: str) -> Dict[str, Any]:
        prompt = f"""
        Role: Cognitive Scientist for {self.domain}.
        Skill: {correct_step_text}
        Task: identify one common atomic error or slip.
        Output JSON: {{"misconception": "Description of the error"}}
        """
        return self._call_json(prompt)


@dataclass
class _RegistryRecord:
    node_id: str
    text: str
    embedding: np.ndarray
    source_type: str


class GraphRegistry:
    """Maintains node ids and singleton registries for L3 rules/traps."""

    def __init__(self) -> None:
        self.counters = {"L1": 0, "L2": 0, "L3": 0, "Trap": 0}
        self.rule_registry: List[_RegistryRecord] = []
        self.trap_registry: List[_RegistryRecord] = []

    def next_l1_id(self) -> str:
        node_id = f"L1_{self.counters['L1']}"
        self.counters["L1"] += 1
        return node_id

    def next_l2_id(self) -> str:
        node_id = f"L2_{self.counters['L2']}"
        self.counters["L2"] += 1
        return node_id

    def next_l3_id(self) -> str:
        node_id = f"L3_{self.counters['L3']}"
        self.counters["L3"] += 1
        return node_id

    def next_trap_id(self) -> str:
        node_id = f"L3_ERR_{self.counters['Trap']}"
        self.counters["Trap"] += 1
        return node_id


class SECSABuilder:
    """Constructs a SECSA knowledge graph from dataset-neutral builder problems."""

    def __init__(
        self,
        config: Optional[SECSABuilderConfig] = None,
        embedder: Optional[KGEmbedder] = None,
        llm_backend: Optional[BuilderLLMBackend] = None,
    ):
        self.config = config or SECSABuilderConfig.from_env()
        self.embedder = embedder or KGEmbedder()
        self.llm_backend = llm_backend or BuilderLLMBackend(domain=self.config.domain)
        self.graph = nx.DiGraph()
        self.stats = BuilderStats()
        self.registry = GraphRegistry()
        self._dataset_meta: Dict[str, Any] = {}
        random.seed(self.config.runtime.random_seed)
        np.random.seed(self.config.runtime.random_seed)

    def _reset(self) -> None:
        self.graph = nx.DiGraph()
        self.stats = BuilderStats()
        self.registry = GraphRegistry()
        self._dataset_meta = {}

    def build(
        self,
        problems: Sequence[BuilderProblem],
        dataset_meta: Optional[Dict[str, Any]] = None,
    ) -> GraphBuildResult:
        self._reset()
        self._dataset_meta = dict(dataset_meta or {})
        self._dataset_meta.setdefault("dataset_name", self.config.dataset_name)
        self._dataset_meta.setdefault("domain", self.config.domain)

        validated = self._validate_problems(problems)
        self.stats.input_problems = len(problems)

        self._build_l0(validated)
        l1_clusters = self._build_l1(validated)
        strategy_drafts = self._build_l2(l1_clusters, validated)
        self._build_l3(strategy_drafts, validated)
        self._finalize_graph()

        return GraphBuildResult(
            graph=self.graph,
            problems=validated,
            stats=self.stats.to_dict(),
            dataset_meta=self._dataset_meta,
        )

    def build_and_save(
        self,
        problems: Sequence[BuilderProblem],
        dataset_meta: Optional[Dict[str, Any]] = None,
    ) -> GraphBuildResult:
        result = self.build(problems, dataset_meta=dataset_meta)
        if self.config.runtime.persist_graph:
            self.save_graph()
        return result

    def build_from_legacy_json(
        self,
        filepath: str,
        dataset_name: str = "legacy_json",
    ) -> GraphBuildResult:
        problems = load_legacy_json_builder_problems(filepath, dataset_name=dataset_name)
        return self.build_and_save(
            problems,
            dataset_meta={
                "dataset_name": dataset_name,
                "source_path": filepath,
                "domain": self.config.domain,
            },
        )

    def build_from_adapter(self, adapter: Any) -> GraphBuildResult:
        if not hasattr(adapter, "load_builder_problems"):
            raise TypeError("Adapter must implement load_builder_problems() for SECSABuilder")
        adapter_domain = getattr(adapter, "domain", None)
        if adapter_domain and self.config.domain == "generic":
            self.config.domain = adapter_domain
        problems = adapter.load_builder_problems()
        return self.build_and_save(
            problems,
            dataset_meta={
                "dataset_name": getattr(adapter, "name", self.config.dataset_name),
                "adapter": adapter.__class__.__name__,
                "adapter_stats": getattr(adapter, "load_stats", {}),
                "domain": adapter_domain or self.config.domain,
            },
        )

    def save_graph(self) -> str:
        path = save_graph_payload(
            graph=self.graph,
            output_path=self.config.runtime.output_graph_path,
            builder_stats=self.stats.to_dict(),
            build_config=self.config.to_dict(),
            dataset_meta=self._dataset_meta,
        )
        logger.info("Knowledge graph saved to %s", path)
        return str(path)

    def _validate_problems(self, problems: Sequence[BuilderProblem]) -> List[BuilderProblem]:
        validated: List[BuilderProblem] = []
        seen = set()
        for problem in problems:
            if not isinstance(problem, BuilderProblem):
                self.stats.skipped_input_problems += 1
                self.stats.warn("Skipped non-BuilderProblem input")
                continue
            if not problem.problem_id or not problem.text.strip():
                self.stats.skipped_input_problems += 1
                self.stats.warn(f"Skipped invalid problem with id={problem.problem_id!r}")
                continue
            if problem.problem_id in seen:
                self.stats.skipped_input_problems += 1
                self.stats.warn(f"Duplicate problem_id skipped: {problem.problem_id}")
                continue
            problem.cohort_accuracy = problem.normalized_cohort_accuracy()
            if problem.n_attempts > 0:
                problem.n_correct = max(0, min(problem.n_correct, problem.n_attempts))
            problem.concept_labels = [
                str(label).strip()
                for label in problem.concept_labels
                if str(label).strip()
            ]
            problem.wrong_evidence = [
                str(item).strip()
                for item in problem.wrong_evidence
                if str(item).strip()
            ]
            seen.add(problem.problem_id)
            validated.append(problem)
        return validated

    def _get_stat_params(
        self,
        cohort_accuracy: float,
        support_size: int,
        *,
        prior_focus: str = "neutral",
    ) -> Dict[str, Any]:
        attrs = estimate_mastery(
            cohort_accuracy,
            support_size,
            prior_focus=prior_focus,
        ).to_node_attrs()
        attrs["last_built_at"] = datetime.now().isoformat()
        return attrs

    def _problem_support_size(self, problem: BuilderProblem) -> int:
        return max(1, problem.n_attempts)

    def _cluster_support_size(
        self,
        problems: Sequence[BuilderProblem],
        indices: Sequence[int],
    ) -> int:
        return max(1, sum(self._problem_support_size(problems[idx]) for idx in indices))

    def _build_l0(self, problems: Sequence[BuilderProblem]) -> None:
        for problem in problems:
            self.graph.add_node(
                problem.problem_id,
                layer="L0",
                problem_id=problem.problem_id,
                text=problem.text,
                solution=problem.solution,
                n_attempts=problem.n_attempts,
                n_correct=problem.n_correct,
                wrong_evidence_count=len(problem.wrong_evidence),
                concept_labels=problem.concept_labels,
                raw_metadata=problem.metadata,
                dataset=self._dataset_meta.get("dataset_name", self.config.dataset_name),
                source_type="dataset_problem",
                **self._get_stat_params(
                    problem.cohort_accuracy,
                    self._problem_support_size(problem),
                    prior_focus="positive",
                ),
            )
        self.stats.n_l0 = len(problems)

    def _build_l1(self, problems: Sequence[BuilderProblem]) -> List[ConceptCluster]:
        clusters: List[ConceptCluster] = []
        explicit_groups: Dict[str, List[int]] = defaultdict(list)
        unlabeled_indices: List[int] = []

        for idx, problem in enumerate(problems):
            if self.config.l1.explicit_label_priority and problem.concept_labels:
                for label in problem.concept_labels:
                    explicit_groups[label].append(idx)
            else:
                unlabeled_indices.append(idx)

        for label, indices in explicit_groups.items():
            name, definition = self.llm_backend.generate_concept_name(
                [problems[i].text for i in indices],
                concept_label=label,
            )
            l1_id = self.registry.next_l1_id()
            cohort_accuracy = float(
                np.mean([problems[i].cohort_accuracy for i in indices])
            ) if indices else 0.5
            support_size = self._cluster_support_size(problems, indices)
            self.graph.add_node(
                l1_id,
                layer="L1",
                name=name,
                definition=definition,
                source="explicit_label",
                problem_support_size=len(indices),
                dataset_distribution={
                    self._dataset_meta.get("dataset_name", self.config.dataset_name): len(indices)
                },
                source_type="explicit_label",
                **self._get_stat_params(
                    cohort_accuracy,
                    support_size,
                    prior_focus="neutral",
                ),
            )
            for idx in indices:
                self.graph.add_edge(
                    problems[idx].problem_id,
                    l1_id,
                    relation="INVOLVES",
                    weight=1.0,
                    source="explicit_label",
                )
            clusters.append(
                ConceptCluster(
                    l1_id=l1_id,
                    name=name,
                    definition=definition,
                    source="explicit_label",
                    problem_indices=indices,
                    support_size=support_size,
                    cohort_accuracy=cohort_accuracy,
                )
            )

        if unlabeled_indices:
            unlabeled = [problems[i] for i in unlabeled_indices]
            texts = [problem.text for problem in unlabeled]
            embeddings = self.embedder.encode(texts)
            clustering = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=self.config.l1.cluster_threshold,
            )
            labels = clustering.fit_predict(embeddings)
            for label in np.unique(labels):
                local_indices = np.where(labels == label)[0].tolist()
                if len(local_indices) < self.config.l1.min_cluster_size:
                    continue

                problem_indices = [unlabeled_indices[i] for i in local_indices]
                cluster_texts = [problems[i].text for i in problem_indices]
                name, definition = self.llm_backend.generate_concept_name(cluster_texts)
                l1_id = self.registry.next_l1_id()
                cohort_accuracy = float(
                    np.mean([problems[i].cohort_accuracy for i in problem_indices])
                )
                support_size = self._cluster_support_size(problems, problem_indices)
                self.graph.add_node(
                    l1_id,
                    layer="L1",
                    name=name,
                    definition=definition,
                    source="clustered",
                    problem_support_size=len(problem_indices),
                    dataset_distribution={
                        self._dataset_meta.get("dataset_name", self.config.dataset_name): len(problem_indices)
                    },
                    source_type="clustered",
                    **self._get_stat_params(
                        cohort_accuracy,
                        support_size,
                        prior_focus="neutral",
                    ),
                )

                l1_emb = self.embedder.encode_single(f"{name} {definition}")
                for local_idx, problem_idx in zip(local_indices, problem_indices):
                    similarity = float(np.dot(embeddings[local_idx], l1_emb))
                    if similarity >= self.config.l1.l0_l1_mapping_threshold:
                        self.graph.add_edge(
                            problems[problem_idx].problem_id,
                            l1_id,
                            relation="INVOLVES",
                            weight=similarity,
                            source="clustered",
                        )
                clusters.append(
                    ConceptCluster(
                        l1_id=l1_id,
                        name=name,
                        definition=definition,
                        source="clustered",
                        problem_indices=problem_indices,
                        support_size=support_size,
                        cohort_accuracy=cohort_accuracy,
                    )
                )

        self.stats.n_l1 = len(clusters)
        return clusters

    def _should_generate_negative_strategy(
        self,
        problem_support_size: int,
        cohort_accuracy: float,
        wrong_evidence_count: int,
        wrong_evidence_concentration: float,
    ) -> bool:
        if not self.config.l2.enable_negative_strategies:
            return False
        return (
            problem_support_size >= self.config.l2.min_negative_support
            and cohort_accuracy <= self.config.l2.low_score_threshold
            and wrong_evidence_count >= self.config.l2.min_wrong_evidence_count
            and wrong_evidence_concentration >= self.config.l2.min_wrong_evidence_concentration
        )

    def _summarize_wrong_evidence(
        self,
        problems: Sequence[BuilderProblem],
        indices: Sequence[int],
    ) -> Tuple[List[str], int, float]:
        evidence_counter: Counter[str] = Counter()
        cross_problem_counter: Counter[str] = Counter()
        for idx in indices:
            cleaned = [
                str(item).strip()
                for item in problems[idx].wrong_evidence
                if str(item).strip()
            ]
            evidence_counter.update(cleaned)
            cross_problem_counter.update(set(cleaned))

        wrong_evidence = [item for item, _ in evidence_counter.most_common()]
        wrong_evidence_count = int(sum(evidence_counter.values()))
        wrong_evidence_concentration = (
            max(cross_problem_counter.values()) / max(1, len(indices))
            if cross_problem_counter
            else 0.0
        )
        return wrong_evidence, wrong_evidence_count, float(wrong_evidence_concentration)

    def _build_l2(
        self,
        l1_clusters: Sequence[ConceptCluster],
        problems: Sequence[BuilderProblem],
    ) -> List[StrategyDraft]:
        drafts: List[StrategyDraft] = []
        for cluster in l1_clusters:
            cohort_accuracy = cluster.cohort_accuracy
            support_size = cluster.support_size or self._cluster_support_size(
                problems,
                cluster.problem_indices,
            )
            problem_support_size = len(cluster.problem_indices)
            wrong_evidence, wrong_evidence_count, wrong_evidence_concentration = (
                self._summarize_wrong_evidence(problems, cluster.problem_indices)
            )

            pos_id = self.registry.next_l2_id()
            pos_name = f"Canonical approach for {cluster.name}"
            self.graph.add_node(
                pos_id,
                layer="L2",
                name=pos_name,
                strategy_type="positive",
                source_l1=cluster.l1_id,
                problem_support_size=problem_support_size,
                evidence_count=wrong_evidence_count,
                source_type="canonical_strategy",
                **self._get_stat_params(
                    cohort_accuracy,
                    support_size,
                    prior_focus="positive",
                ),
            )
            self.graph.add_edge(cluster.l1_id, pos_id, relation="ENABLES_STRATEGY")
            drafts.append(
                StrategyDraft(
                    l1_id=cluster.l1_id,
                    l1_name=cluster.name,
                    strategy_id=pos_id,
                    strategy_name=pos_name,
                    strategy_type="positive",
                    cohort_accuracy=cohort_accuracy,
                    support_size=support_size,
                    problem_support_size=problem_support_size,
                    support_problem_indices=list(cluster.problem_indices),
                    wrong_evidence=wrong_evidence,
                    wrong_evidence_count=wrong_evidence_count,
                    wrong_evidence_concentration=wrong_evidence_concentration,
                )
            )
            self.stats.n_l2_positive += 1

            if not self._should_generate_negative_strategy(
                problem_support_size=problem_support_size,
                cohort_accuracy=cohort_accuracy,
                wrong_evidence_count=wrong_evidence_count,
                wrong_evidence_concentration=wrong_evidence_concentration,
            ):
                continue

            neg_info = self.llm_backend.generate_misconception_strategy(
                cluster.name,
                wrong_evidence,
            )
            if not neg_info:
                continue

            neg_id = self.registry.next_l2_id()
            neg_name = neg_info.get("name", f"Misconception for {cluster.name}")
            trigger = neg_info.get("trigger", "")
            description = neg_info.get("description", "")
            self.graph.add_node(
                neg_id,
                layer="L2",
                name=neg_name,
                strategy_type="negative",
                trigger=trigger,
                description=description,
                source_l1=cluster.l1_id,
                problem_support_size=problem_support_size,
                evidence_count=wrong_evidence_count,
                wrong_evidence_concentration=round(wrong_evidence_concentration, 6),
                source_type="evidence_generalization",
                **self._get_stat_params(
                    cohort_accuracy,
                    support_size,
                    prior_focus="negative",
                ),
            )
            self.graph.add_edge(cluster.l1_id, neg_id, relation="HAS_MISCONCEPTION")
            drafts.append(
                StrategyDraft(
                    l1_id=cluster.l1_id,
                    l1_name=cluster.name,
                    strategy_id=neg_id,
                    strategy_name=neg_name,
                    strategy_type="negative",
                    cohort_accuracy=cohort_accuracy,
                    support_size=support_size,
                    problem_support_size=problem_support_size,
                    support_problem_indices=list(cluster.problem_indices),
                    wrong_evidence=wrong_evidence,
                    wrong_evidence_count=wrong_evidence_count,
                    wrong_evidence_concentration=wrong_evidence_concentration,
                    trigger=trigger,
                    description=description,
                )
            )
            self.stats.n_l2_negative += 1
        return drafts

    def _match_registry(
        self,
        registry: List[_RegistryRecord],
        embedding: np.ndarray,
        threshold: float,
        *,
        source_type: Optional[str] = None,
    ) -> Tuple[Optional[_RegistryRecord], float]:
        best_match = None
        best_similarity = -1.0
        for record in registry:
            if source_type is not None and record.source_type != source_type:
                continue
            similarity = float(np.dot(record.embedding, embedding))
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = record
        if best_match is not None and best_similarity >= threshold:
            return best_match, best_similarity
        return None, best_similarity

    def _ensure_l3_node(
        self,
        step_text: str,
        strategy_type: str,
        *,
        source_type: str,
        cohort_accuracy: float,
        support_size: int,
        evidence_count: int,
    ) -> Tuple[str, float, bool]:
        embedding = self.embedder.encode_single(step_text)
        match, similarity = self._match_registry(
            self.registry.rule_registry,
            embedding,
            self.config.l3.reuse_threshold,
            source_type=source_type,
        )
        if match is not None:
            node = self.graph.nodes[match.node_id]
            previous_support = int(node.get("support_size", 0))
            added_support = max(0, int(support_size))
            combined_support = previous_support + added_support
            if combined_support > 0:
                weighted_accuracy = (
                    float(node.get("cohort_accuracy", 0.5)) * previous_support
                    + max(0.0, min(1.0, float(cohort_accuracy))) * added_support
                ) / combined_support
                node["cohort_accuracy"] = round(weighted_accuracy, 6)
            node["support_size"] = combined_support
            node["evidence_count"] = int(node.get("evidence_count", 0)) + max(0, int(evidence_count))
            node.update(
                self._get_stat_params(
                    node.get("cohort_accuracy", 0.5),
                    combined_support,
                    prior_focus="negative" if strategy_type == "negative" else "positive",
                )
            )
            self.stats.n_reused_l3 += 1
            return match.node_id, max(0.0, 1.0 - similarity), True

        node_id = self.registry.next_l3_id()
        rule_type = "negative" if strategy_type == "negative" else "positive"
        self.graph.add_node(
            node_id,
            layer="L3",
            name=step_text,
            canonical_text=step_text,
            rule_type=rule_type,
            source_type=source_type,
            evidence_count=max(0, int(evidence_count)),
            origin_strategy_count=0,
            origin_strategies=[],
            **self._get_stat_params(
                cohort_accuracy,
                support_size,
                prior_focus="negative" if strategy_type == "negative" else "positive",
            ),
        )
        self.registry.rule_registry.append(
            _RegistryRecord(
                node_id=node_id,
                text=step_text,
                embedding=embedding,
                source_type=source_type,
            )
        )
        self.stats.n_new_l3 += 1
        if rule_type == "negative":
            self.stats.n_l3_negative += 1
        else:
            self.stats.n_l3_positive += 1
        return node_id, 0.0, False

    def _append_origin_strategy(self, l3_id: str, strategy_id: str) -> None:
        origins = self.graph.nodes[l3_id].setdefault("origin_strategies", [])
        if strategy_id not in origins:
            origins.append(strategy_id)
        self.graph.nodes[l3_id]["origin_strategy_count"] = len(origins)
        self.graph.nodes[l3_id]["last_built_at"] = datetime.now().isoformat()

    def _ensure_trap(
        self,
        parent_l3_id: str,
        trap_text: str,
        *,
        source_type: str,
        cohort_accuracy: float,
        support_size: int,
        evidence_count: int,
    ) -> str:
        embedding = self.embedder.encode_single(trap_text)
        match, _ = self._match_registry(
            self.registry.trap_registry,
            embedding,
            self.config.l3.trap_dedup_threshold,
            source_type=source_type,
        )
        if match is not None:
            trap_id = match.node_id
            node = self.graph.nodes[trap_id]
            previous_support = int(node.get("support_size", 0))
            added_support = max(0, int(support_size))
            combined_support = previous_support + added_support
            if combined_support > 0:
                weighted_accuracy = (
                    float(node.get("cohort_accuracy", 0.5)) * previous_support
                    + max(0.0, min(1.0, float(cohort_accuracy))) * added_support
                ) / combined_support
                node["cohort_accuracy"] = round(weighted_accuracy, 6)
            node["support_size"] = combined_support
            node["evidence_count"] = int(node.get("evidence_count", 0)) + max(0, int(evidence_count))
            node.update(
                self._get_stat_params(
                    node.get("cohort_accuracy", 0.5),
                    combined_support,
                    prior_focus="negative",
                )
            )
            self.stats.n_reused_traps += 1
        else:
            trap_id = self.registry.next_trap_id()
            self.graph.add_node(
                trap_id,
                layer="L3",
                name=trap_text,
                canonical_text=trap_text,
                rule_type="negative",
                source_type=source_type,
                evidence_count=max(0, int(evidence_count)),
                origin_strategy_count=0,
                **self._get_stat_params(
                    cohort_accuracy,
                    support_size,
                    prior_focus="negative",
                ),
            )
            self.registry.trap_registry.append(
                _RegistryRecord(
                    node_id=trap_id,
                    text=trap_text,
                    embedding=embedding,
                    source_type=source_type,
                )
            )
            self.stats.n_new_traps += 1
            self.stats.n_traps += 1

        if not self.graph.has_edge(parent_l3_id, trap_id):
            self.graph.add_edge(parent_l3_id, trap_id, relation="CONFLICTS_WITH")
        return trap_id

    def _inject_potential_trap(
        self,
        parent_l3_id: str,
        step_text: str,
        *,
        cohort_accuracy: float,
        support_size: int,
    ) -> None:
        if not self.config.l3.inject_traps:
            return
        if random.random() >= self.config.l3.trap_injection_prob:
            return
        trap_info = self.llm_backend.hallucinate_common_error(step_text)
        trap_text = trap_info.get("misconception")
        if trap_text:
            self._ensure_trap(
                parent_l3_id,
                trap_text,
                source_type="synthetic_injection",
                cohort_accuracy=cohort_accuracy,
                support_size=support_size,
                evidence_count=0,
            )

    def _process_evidence_feedback(
        self,
        draft: StrategyDraft,
        l3_sequence: Sequence[str],
        problems: Sequence[BuilderProblem],
    ) -> None:
        if draft.strategy_type != "positive" or not l3_sequence:
            return

        for idx in draft.support_problem_indices:
            problem = problems[idx]
            if problem.cohort_accuracy >= self.config.l2.low_score_threshold:
                continue
            diagnosis = self.llm_backend.diagnose_failure_point(
                problem.text,
                [self.graph.nodes[node_id]["name"] for node_id in l3_sequence],
            )
            failed_index = int(diagnosis.get("failed_step_index", 0) or 0) - 1
            misconception = diagnosis.get("misconception", "").strip()
            if failed_index < 0 or failed_index >= len(l3_sequence) or not misconception:
                continue
            trap_id = self._ensure_trap(
                l3_sequence[failed_index],
                misconception,
                source_type="evidence_diagnosis",
                cohort_accuracy=problem.cohort_accuracy,
                support_size=self._problem_support_size(problem),
                evidence_count=max(1, len(problem.wrong_evidence)),
            )
            if not self.graph.has_edge(problem.problem_id, trap_id):
                self.graph.add_edge(problem.problem_id, trap_id, relation="EVIDENCED_BY")
                self.stats.n_evidence_links += 1

    def _build_l3(
        self,
        strategy_drafts: Sequence[StrategyDraft],
        problems: Sequence[BuilderProblem],
    ) -> None:
        for draft in strategy_drafts:
            steps = self.llm_backend.explode_strategy_steps(
                strategy_name=draft.strategy_name,
                strategy_type=draft.strategy_type,
                concept_name=draft.l1_name,
                wrong_evidence=draft.wrong_evidence,
            )
            current_sequence: List[str] = []

            for index, step_text in enumerate(steps, 1):
                if not step_text.strip():
                    continue
                l3_id, friction, is_reused = self._ensure_l3_node(
                    step_text.strip(),
                    draft.strategy_type,
                    source_type=(
                        "llm_decomposition"
                        if draft.strategy_type == "positive"
                        else "evidence_diagnosis"
                    ),
                    cohort_accuracy=draft.cohort_accuracy,
                    support_size=draft.support_size,
                    evidence_count=draft.wrong_evidence_count if draft.strategy_type == "negative" else 0,
                )
                self._append_origin_strategy(l3_id, draft.strategy_id)
                self.graph.add_edge(
                    draft.strategy_id,
                    l3_id,
                    relation="USES_SKILL",
                    sequence_index=index,
                    friction=float(friction),
                )
                current_sequence.append(l3_id)
                if not is_reused and draft.strategy_type == "positive":
                    self._inject_potential_trap(
                        l3_id,
                        step_text.strip(),
                        cohort_accuracy=draft.cohort_accuracy,
                        support_size=draft.support_size,
                    )

            for current, nxt in zip(current_sequence, current_sequence[1:]):
                if not self.graph.has_edge(current, nxt):
                    self.graph.add_edge(current, nxt, relation="NEXT_STEP_SUGGESTED")
                    self.stats.n_context_links += 1

            self._process_evidence_feedback(draft, current_sequence, problems)

    def _finalize_graph(self) -> None:
        self.graph.graph["builder_stats"] = self.stats.to_dict()
        self.graph.graph["build_config"] = self.config.to_dict()
        self.graph.graph["dataset_meta"] = self._dataset_meta


class SECSAKnowledgeGraphBuilder(SECSABuilder):
    """Compatibility name for the refactored builder."""

    pass


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m secsa.core.builder",
        description="Run the refactored SECSA builder with a dataset adapter.",
    )
    parser.add_argument(
        "--dataset",
        default="dbe_kt22",
        help="Dataset adapter name. Use --list-datasets to see supported values.",
    )
    parser.add_argument(
        "--output",
        help="Override output graph path for this run.",
    )
    parser.add_argument(
        "--domain",
        help="Override builder domain hint for this run.",
    )
    parser.add_argument(
        "--legacy-json",
        help="Load a legacy JSON file directly instead of using a registered adapter.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only load and preview builder inputs without building the graph.",
    )
    parser.add_argument(
        "--preview-problems",
        type=int,
        default=3,
        help="How many builder problems to preview when inspecting inputs.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Build the graph but do not persist the JSON output file.",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print the registered dataset adapters and exit.",
    )
    return parser


def _summarize_problem(problem: BuilderProblem) -> Dict[str, Any]:
    return {
        "problem_id": problem.problem_id,
        "cohort_accuracy": round(problem.cohort_accuracy, 4),
        "n_attempts": problem.n_attempts,
        "n_correct": problem.n_correct,
        "concept_labels": problem.concept_labels[:5],
        "wrong_evidence": problem.wrong_evidence[:3],
        "text_preview": problem.text[:160],
        "solution_preview": problem.solution[:120],
    }


def _load_problem_source(
    dataset_name: str,
    legacy_json_path: Optional[str] = None,
) -> Tuple[List[BuilderProblem], Dict[str, Any], Optional[Dict[str, Any]], Optional[str]]:
    from secsa.datasets import build_dataset_adapter

    if legacy_json_path:
        problems = load_legacy_json_builder_problems(
            legacy_json_path,
            dataset_name=dataset_name,
        )
        return (
            problems,
            {
                "dataset_name": dataset_name,
                "source_path": legacy_json_path,
                "adapter": "legacy_json_direct",
            },
            {"builder_problem_count": len(problems), "source_path": legacy_json_path},
            None,
        )

    adapter = build_dataset_adapter(dataset_name)
    problems = adapter.load_builder_problems()
    return (
        problems,
        {
            "dataset_name": getattr(adapter, "name", dataset_name),
            "adapter": adapter.__class__.__name__,
            "domain": getattr(adapter, "domain", None),
        },
        getattr(adapter, "load_stats", {}),
        getattr(adapter, "domain", None),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    from secsa.datasets import DATASET_REGISTRY

    if args.list_datasets:
        for dataset_name in sorted(DATASET_REGISTRY):
            adapter_cls = DATASET_REGISTRY[dataset_name]
            domain = getattr(adapter_cls, "domain", "generic")
            print(f"{dataset_name}\tdomain={domain}\tadapter={adapter_cls.__name__}")
        return 0

    config = SECSABuilderConfig.from_env()
    config.dataset_name = args.dataset
    if args.output:
        config.runtime.output_graph_path = args.output
    if args.no_save:
        config.runtime.persist_graph = False

    problems, dataset_meta, source_stats, source_domain = _load_problem_source(
        dataset_name=args.dataset,
        legacy_json_path=args.legacy_json,
    )

    if args.domain:
        config.domain = args.domain
    elif source_domain and config.domain == "generic":
        config.domain = source_domain

    if args.inspect_only:
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "domain": config.domain,
                    "problem_count": len(problems),
                    "source_stats": source_stats or {},
                    "preview": [
                        _summarize_problem(problem)
                        for problem in problems[: max(0, args.preview_problems)]
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    builder = SECSABuilder(config=config)
    result = builder.build_and_save(problems, dataset_meta=dataset_meta)
    print(
        json.dumps(
            {
                "dataset": result.dataset_meta.get("dataset_name", args.dataset),
                "domain": config.domain,
                "output_path": config.runtime.output_graph_path if config.runtime.persist_graph else None,
                "nodes": result.graph.number_of_nodes(),
                "edges": result.graph.number_of_edges(),
                "builder_stats": result.stats,
                "source_stats": source_stats or {},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
