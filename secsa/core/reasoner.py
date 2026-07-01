"""Dataset-agnostic SECSA reasoner entrypoint and CLI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from secsa.reasoning import ReasoningTrace, SECSAReasoner as _MigratedSECSAReasoner
from secsa.datasets import DATASET_REGISTRY, build_dataset_adapter
from secsa.datasets.base import ReasonerProblem
from secsa.paths import DEFAULT_DBE_GRAPH_PATH


def _env(*keys: str, default: Optional[str] = None) -> Optional[str]:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default


class SECSAReasoner(_MigratedSECSAReasoner):
    """Core-facing reasoner built on the split reasoning stack."""

    pass


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m secsa.core.reasoner",
        description="Run the refactored SECSA reasoner with a dataset adapter.",
    )
    parser.add_argument(
        "--dataset",
        default="dbe_kt22",
        help="Dataset adapter name. Use --list-datasets to see supported values.",
    )
    parser.add_argument(
        "--graph",
        default=_env("SECSA_REASONER_GRAPH_PATH", default=DEFAULT_DBE_GRAPH_PATH),
        help="Knowledge graph JSON path.",
    )
    parser.add_argument(
        "--problem-id",
        help="Problem id to reason on, e.g. q_183.",
    )
    parser.add_argument(
        "--problem-index",
        type=int,
        default=0,
        help="Zero-based problem index used when --problem-id is omitted.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only preview dataset problems without running the reasoner.",
    )
    parser.add_argument(
        "--preview-problems",
        type=int,
        default=3,
        help="How many problems to preview in inspect mode.",
    )
    parser.add_argument(
        "--trace-output",
        help="Optional path to save the full reasoning trace JSON.",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print registered dataset adapters and exit.",
    )
    return parser


def _load_reasoner_source(dataset_name: str) -> tuple[List[ReasonerProblem], Dict[str, Any], Optional[str]]:
    adapter = build_dataset_adapter(dataset_name)
    problems = adapter.load_reasoner_problems()
    return problems, getattr(adapter, "load_stats", {}), getattr(adapter, "domain", None)


def _preview_problem(problem: ReasonerProblem) -> Dict[str, Any]:
    return {
        "problem_id": problem.problem_id,
        "problem_text_preview": problem.problem_text[:240],
        "metadata": problem.metadata,
    }


def _select_problem(
    problems: Sequence[ReasonerProblem],
    problem_id: Optional[str],
    problem_index: int,
) -> ReasonerProblem:
    if not problems:
        raise ValueError("No reasoner problems were loaded from the selected dataset adapter.")

    if problem_id:
        for problem in problems:
            if problem.problem_id == problem_id:
                return problem
        raise ValueError(f"Problem id not found: {problem_id}")

    if problem_index < 0 or problem_index >= len(problems):
        raise ValueError(
            f"Problem index out of range: {problem_index}. Loaded {len(problems)} problems."
        )
    return problems[problem_index]


def _trace_summary(trace: ReasoningTrace) -> Dict[str, Any]:
    return {
        "problem_id": trace.problem_id,
        "selected_concepts": trace.selected_concepts,
        "selected_strategy": trace.selected_strategy,
        "strategy_type": trace.strategy_type,
        "final_answer": trace.final_answer,
        "final_answer_source": trace.final_answer_source,
        "final_answer_reason": trace.final_answer_reason,
        "n_execution_steps": len(trace.execution_steps),
        "slips_occurred": trace.slips_occurred,
        "strategic_shifts": trace.strategic_shifts,
        "backtrack_events": trace.backtrack_events,
        "memory_overload_events": trace.memory_overload_events,
        "episodic_hints": trace.episodic_hints,
        "sub_goal_routing": trace.sub_goal_routing,
        "sanity_check_failures": trace.sanity_check_failures,
        "execution_step_preview": trace.execution_steps[:5],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_datasets:
        for dataset_name in sorted(DATASET_REGISTRY):
            adapter_cls = DATASET_REGISTRY[dataset_name]
            domain = getattr(adapter_cls, "domain", "generic")
            print(f"{dataset_name}\tdomain={domain}\tadapter={adapter_cls.__name__}")
        return 0

    problems, source_stats, domain = _load_reasoner_source(args.dataset)
    if args.inspect_only:
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "domain": domain or "generic",
                    "problem_count": len(problems),
                    "source_stats": source_stats,
                    "preview": [
                        _preview_problem(problem)
                        for problem in problems[: max(0, args.preview_problems)]
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    selected_problem = _select_problem(
        problems=problems,
        problem_id=args.problem_id,
        problem_index=args.problem_index,
    )

    reasoner = SECSAReasoner(graph_path=args.graph)
    trace = reasoner.reason(
        problem_text=selected_problem.problem_text,
        problem_id=selected_problem.problem_id,
    )

    if args.trace_output:
        output_path = Path(args.trace_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(trace.to_dict(), handle, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "domain": domain or "generic",
                "graph_path": args.graph,
                "graph_stats": reasoner.get_graph_stats(),
                "source_stats": source_stats,
                "selected_problem": _preview_problem(selected_problem),
                "trace_summary": _trace_summary(trace),
                "trace_output": args.trace_output,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
