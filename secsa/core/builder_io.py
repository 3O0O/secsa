"""I/O helpers for the SECSA builder."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np

from secsa.core.builder_types import BuilderProblem


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def load_legacy_json_builder_problems(
    filepath: str,
    dataset_name: str = "legacy_json",
) -> List[BuilderProblem]:
    with open(filepath, "r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    problems: Dict[str, BuilderProblem] = {}
    for user_log in raw_data:
        for log in user_log.get("logs", []):
            problem_id = f"q_{log['exer_id']}"
            problems[problem_id] = BuilderProblem(
                problem_id=problem_id,
                text=_strip_html(log.get("exer_content", "")),
                solution=_strip_html(log.get("exer_analysis", "")) or _strip_html(log.get("exer_answer", "")),
                score=float(log.get("score", 0) or 0),
                wrong_evidence=["Student answered incorrectly"] if float(log.get("score", 0) or 0) <= 0 else [],
                concept_labels=[str(log.get("know_name", "")).strip()] if str(log.get("know_name", "")).strip() else [],
                metadata={
                    "dataset": dataset_name,
                    "raw_data": log,
                    "answer": _strip_html(log.get("exer_answer", "")),
                },
            )
    return list(problems.values())


def save_graph_payload(
    graph: nx.DiGraph,
    output_path: str,
    builder_stats: Optional[Dict[str, Any]] = None,
    build_config: Optional[Dict[str, Any]] = None,
    dataset_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = nx.node_link_data(graph)
    payload["builder_stats"] = builder_stats or {}
    payload["build_config"] = build_config or {}
    payload["dataset_meta"] = dataset_meta or {}

    def convert(value: Any):
        if isinstance(value, np.float32):
            return float(value)
        if isinstance(value, np.float64):
            return float(value)
        if isinstance(value, np.int64):
            return int(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Unsupported type: {type(value)!r}")

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=convert)
    return path
