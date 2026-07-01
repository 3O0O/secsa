"""Run SECSA static-vs-evolving ablation variants on the same DBE episodes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.run_secsa_evolution_comparison import (
    run_secsa_evolution_comparison,
    write_secsa_evolution_comparison_bundle,
)
from secsa.core.artifacts import write_json, write_jsonl
from secsa.core.harness import Episode


DEFAULT_ABLATIONS = [
    ("full", {}),
    ("no_episodic_memory", {"disable_episodic_memory": True}),
    ("no_negative_strategies", {"disable_negative_strategies": True}),
    ("no_working_memory_decay", {"disable_working_memory_decay": True}),
    ("no_trigger_hybrid_matching", {"disable_trigger_hybrid_matching": True}),
]


def _select_ablation_specs(selected: Sequence[str] | None = None) -> list[tuple[str, dict]]:
    selected_set = set(selected or [])
    specs = [
        (name, dict(config))
        for name, config in DEFAULT_ABLATIONS
        if not selected_set or name in selected_set
    ]
    missing = sorted(selected_set - {name for name, _ in DEFAULT_ABLATIONS})
    if missing:
        raise ValueError(f"Unknown ablation id(s): {', '.join(missing)}")
    return specs


def run_secsa_ablation_suite(
    *,
    max_episodes: int | None = 20,
    min_history: int = 0,
    eval_split: str = "test",
    graph_path: str | None = None,
    include_groups: bool = False,
    run_dir: str | Path | None = None,
    raise_on_error: bool = False,
    allow_model_download: bool = False,
    embedding_cache_dir: str | Path | None = None,
    random_seed: int = 42,
    ablation_ids: Sequence[str] | None = None,
    episodes: Sequence[Episode] | None = None,
    reasoner_factory: Callable[[str, str], Any] | None = None,
    evolution_engine_factory: Callable[[str], Any] | None = None,
) -> dict:
    output_dir = Path(run_dir or "artifacts/runs/secsa_ablation_suite")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_records = []

    for ablation_id, ablation_config in _select_ablation_specs(ablation_ids):
        variant_dir = output_dir / ablation_id
        static_reasoner = reasoner_factory(ablation_id, "static") if reasoner_factory else None
        evolving_reasoner = reasoner_factory(ablation_id, "evolving") if reasoner_factory else None
        evolution_engine = evolution_engine_factory(ablation_id) if evolution_engine_factory else None
        record = {
            "id": ablation_id,
            "ablations": ablation_config,
            "status": "ready",
            "reason": "",
            "run_dir": str(variant_dir),
        }
        run_records.append(record)
        try:
            result = run_secsa_evolution_comparison(
                max_episodes=max_episodes,
                min_history=min_history,
                eval_split=eval_split,
                graph_path=graph_path,
                include_groups=include_groups,
                static_reasoner=static_reasoner,
                evolving_reasoner=evolving_reasoner,
                evolution_engine=evolution_engine,
                run_dir=variant_dir,
                raise_on_error=raise_on_error,
                allow_model_download=allow_model_download,
                embedding_cache_dir=embedding_cache_dir,
                random_seed=random_seed,
                reasoner_ablations=ablation_config,
                episodes=episodes,
            )
            write_secsa_evolution_comparison_bundle(
                variant_dir,
                result,
                config={
                    "type": "secsa_ablation_variant",
                    "ablation_id": ablation_id,
                    "reasoner_ablations": ablation_config,
                    "max_episodes": max_episodes,
                    "min_history": min_history,
                    "eval_split": eval_split,
                    "graph_path": graph_path or "",
                    "include_groups": include_groups,
                    "allow_model_download": allow_model_download,
                    "embedding_cache_dir": str(embedding_cache_dir or ""),
                    "random_seed": random_seed,
                },
            )
            record["status"] = "completed"
            record["summary"] = result["summary"]
            record["manifest"] = str(variant_dir / "manifest.json")
        except Exception as exc:
            record["status"] = "failed"
            record["reason"] = str(exc)
            record["error_type"] = exc.__class__.__name__

    summary = {
        "schema_version": "secsa.ablation_suite.v1",
        "dataset": "dbe_kt22",
        "agent": "secsa_ablation_suite",
        "n_ablation_variants": len(run_records),
        "n_completed": sum(1 for record in run_records if record["status"] == "completed"),
        "n_failed": sum(1 for record in run_records if record["status"] == "failed"),
        "max_episodes": max_episodes,
        "min_history": min_history,
        "eval_split": eval_split,
        "graph_path": graph_path or "",
        "allow_model_download": allow_model_download,
        "embedding_cache_dir": str(embedding_cache_dir or ""),
        "random_seed": random_seed,
        "runs": run_records,
    }
    write_json(output_dir / "ablation_summary.json", summary)
    write_jsonl(output_dir / "ablation_runs.jsonl", run_records)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-episodes", type=int, default=20)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--graph", default="")
    parser.add_argument("--include-groups", action="store_true")
    parser.add_argument("--raise-on-error", action="store_true")
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--embedding-cache-dir", default="")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--ablation-id", action="append", default=[])
    parser.add_argument("--run-dir", default="artifacts/runs/secsa_ablation_suite")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_secsa_ablation_suite(
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
        graph_path=args.graph or None,
        include_groups=args.include_groups,
        run_dir=args.run_dir,
        raise_on_error=args.raise_on_error,
        allow_model_download=args.allow_model_download,
        embedding_cache_dir=args.embedding_cache_dir or None,
        random_seed=args.random_seed,
        ablation_ids=args.ablation_id or None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["n_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
