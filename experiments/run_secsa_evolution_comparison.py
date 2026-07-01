"""Compare static and evolving SECSA on the same DBE-KT22 episodes."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.common import select_train_eval
from experiments.llm_options import configure_legacy_llm_backend
from experiments.quality_gates import (
    build_prediction_coverage_checks,
    enforce_quality_checks,
)
from secsa.core.artifacts import write_json, write_jsonl, write_named_artifact_bundle
from secsa.core.harness import AgentRunConfig, Episode, EvaluationPacket, EvolutionPacket
from secsa.core.ports import SECSAAgentPort
from secsa.datasets import build_dbe_episodes
from secsa.evaluation.dbe import DBEResponseEvaluator
from secsa.evaluation.metrics import (
    aggregate_packets,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
)
from secsa.evolution import HarnessEvolutionAdapter
from secsa.paths import DEFAULT_DBE_GRAPH_PATH


def _seed_all(random_seed: int) -> None:
    random.seed(random_seed)
    try:
        import numpy as np

        np.random.seed(random_seed)
    except Exception:
        pass


def _set_offline_model_env(allow_model_download: bool) -> None:
    if not allow_model_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _configure_embedding_cache_dir(embedding_cache_dir: str | Path | None) -> str:
    if not embedding_cache_dir:
        return ""
    cache_dir = str(Path(embedding_cache_dir).expanduser())
    os.environ["SECSA_CACHE_DIR"] = cache_dir
    try:
        from secsa.legacy.kg_config import KG_CONFIG

        KG_CONFIG["cache_dir"] = cache_dir
    except Exception:
        pass
    return cache_dir


def _prepare_evolution_graph_path(
    *,
    graph_path: str | None,
    run_dir: str | Path | None,
    evolution_graph_output: str | Path | None,
    isolate_evolution_graph: bool,
) -> str | None:
    if not isolate_evolution_graph:
        return str(evolution_graph_output or graph_path or "") or None

    source = Path(graph_path or DEFAULT_DBE_GRAPH_PATH)
    if evolution_graph_output:
        target = Path(evolution_graph_output)
    elif run_dir:
        target = Path(run_dir) / "evolving_graph.json"
    else:
        target = Path(tempfile.mkdtemp(prefix="secsa_evolution_graph_")) / "evolving_graph.json"

    target.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        shutil.copy2(source, target)
    return str(target)


def _build_real_evolution_engine(
    *,
    graph_path: str | None,
    run_dir: str | Path | None,
    evolution_graph_output: str | Path | None,
    isolate_evolution_graph: bool,
) -> tuple[Any, str | None]:
    evolution_graph_path = _prepare_evolution_graph_path(
        graph_path=graph_path,
        run_dir=run_dir,
        evolution_graph_output=evolution_graph_output,
        isolate_evolution_graph=isolate_evolution_graph,
    )
    from secsa.legacy.evolution_engine import SECSAEvolution

    return SECSAEvolution(graph_path=evolution_graph_path), evolution_graph_path


def _run_agent(
    *,
    episodes: Sequence[Episode],
    agent: SECSAAgentPort,
    config: AgentRunConfig,
    evaluator: DBEResponseEvaluator,
    evolution_adapter: HarnessEvolutionAdapter | None = None,
) -> tuple[List[EvaluationPacket], List[EvolutionPacket]]:
    packets: List[EvaluationPacket] = []
    evolution_packets: List[EvolutionPacket] = []
    for episode in episodes:
        packet = evaluator.evaluate(episode, agent.run_episode(episode, config))
        packets.append(packet)
        if evolution_adapter:
            evolution_packets.append(evolution_adapter.evolve(packet))
    return packets, evolution_packets


def _summarize_packets(
    packets: Sequence[EvaluationPacket],
    *,
    include_groups: bool,
) -> dict:
    summary = aggregate_packets(packets)
    summary["wrong_choice_distribution"] = aggregate_wrong_choice_distribution(packets)
    if include_groups:
        summary["groups"] = aggregate_standard_groups(packets)
    return summary


def _metric_deltas(static_summary: dict, evolving_summary: dict) -> dict:
    static_metrics = static_summary.get("metrics", {})
    evolving_metrics = evolving_summary.get("metrics", {})
    deltas = {}
    for metric_name in sorted(set(static_metrics) | set(evolving_metrics)):
        static_value = static_metrics.get(metric_name)
        evolving_value = evolving_metrics.get(metric_name)
        if isinstance(static_value, (int, float)) and isinstance(evolving_value, (int, float)):
            deltas[metric_name] = evolving_value - static_value
    return deltas


def run_secsa_evolution_comparison(
    *,
    max_episodes: int | None = 20,
    min_history: int = 0,
    eval_split: str = "test",
    graph_path: str | None = None,
    include_groups: bool = False,
    static_reasoner: Any | None = None,
    evolving_reasoner: Any | None = None,
    evolution_engine: Any | None = None,
    run_dir: str | Path | None = None,
    evolution_graph_output: str | Path | None = None,
    isolate_evolution_graph: bool = True,
    raise_on_error: bool = False,
    allow_model_download: bool = False,
    embedding_cache_dir: str | Path | None = None,
    random_seed: int = 42,
    reasoner_ablations: dict | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key_envs: str | list[str] | None = None,
    llm_temperature: float | str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_thinking: str | None = None,
    llm_timeout_seconds: float | str | None = None,
    llm_max_retries: int | str | None = None,
    min_choice_prediction_rate: float | None = None,
    min_correctness_prediction_rate: float | None = None,
    episodes: Sequence[Episode] | None = None,
) -> dict:
    configured_embedding_cache_dir = _configure_embedding_cache_dir(embedding_cache_dir)
    llm_metadata = configure_legacy_llm_backend(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_envs=llm_api_key_envs,
        llm_temperature=llm_temperature,
        llm_reasoning_effort=llm_reasoning_effort,
        llm_thinking=llm_thinking,
        llm_timeout_seconds=llm_timeout_seconds,
        llm_max_retries=llm_max_retries,
    )
    _set_offline_model_env(allow_model_download)

    all_episodes = list(
        episodes
        if episodes is not None
        else build_dbe_episodes(max_episodes=max_episodes, min_history=min_history)
    )
    _, eval_episodes = select_train_eval(all_episodes, eval_split=eval_split)
    evaluator = DBEResponseEvaluator()

    if evolution_engine is None:
        evolution_engine, evolution_graph_path = _build_real_evolution_engine(
            graph_path=graph_path,
            run_dir=run_dir,
            evolution_graph_output=evolution_graph_output,
            isolate_evolution_graph=isolate_evolution_graph,
        )
    else:
        evolution_graph_path = str(evolution_graph_output or "")

    static_config = AgentRunConfig(
        agent_name="secsa_static",
        mode="static",
        random_seed=random_seed,
        options={
            "raise_on_error": raise_on_error,
            "use_problem_kc_labels": True,
            "calibrate_visible_choice": True,
        },
    )
    evolving_config = AgentRunConfig(
        agent_name="secsa_evolving",
        mode="evolving",
        random_seed=random_seed,
        options={
            "raise_on_error": raise_on_error,
            "use_problem_kc_labels": True,
            "calibrate_visible_choice": True,
        },
    )

    _seed_all(random_seed)
    static_agent = SECSAAgentPort(
        graph_path=graph_path,
        reasoner=static_reasoner,
        reasoner_ablations=reasoner_ablations,
    )
    static_packets, _ = _run_agent(
        episodes=eval_episodes,
        agent=static_agent,
        config=static_config,
        evaluator=evaluator,
    )

    _seed_all(random_seed)
    evolving_agent = SECSAAgentPort(
        graph_path=evolution_graph_path or graph_path,
        reasoner=evolving_reasoner,
        evolution=evolution_engine,
        reasoner_ablations=reasoner_ablations,
    )
    evolution_adapter = HarnessEvolutionAdapter(evolution_engine)
    evolving_packets, evolution_packets = _run_agent(
        episodes=eval_episodes,
        agent=evolving_agent,
        config=evolving_config,
        evaluator=evaluator,
        evolution_adapter=evolution_adapter,
    )

    static_summary = _summarize_packets(static_packets, include_groups=include_groups)
    evolving_summary = _summarize_packets(evolving_packets, include_groups=include_groups)
    quality_gates = []
    quality_gates.extend(
        build_prediction_coverage_checks(
            static_summary,
            run_label="secsa_static",
            min_choice_prediction_rate=min_choice_prediction_rate,
            min_correctness_prediction_rate=min_correctness_prediction_rate,
        )
    )
    quality_gates.extend(
        build_prediction_coverage_checks(
            evolving_summary,
            run_label="secsa_evolving",
            min_choice_prediction_rate=min_choice_prediction_rate,
            min_correctness_prediction_rate=min_correctness_prediction_rate,
        )
    )
    if quality_gates:
        static_summary["quality_gates"] = [
            check for check in quality_gates if check.get("run") == "secsa_static"
        ]
        evolving_summary["quality_gates"] = [
            check for check in quality_gates if check.get("run") == "secsa_evolving"
        ]
        enforce_quality_checks(quality_gates)
    summary = {
        "dataset": "dbe_kt22",
        "agent": "secsa_static_vs_evolving",
        "n_episodes": len(all_episodes),
        "n_eval": len(eval_episodes),
        "eval_split": eval_split,
        "graph_path": graph_path or "",
        "evolution_graph_path": evolution_graph_path or "",
        "isolate_evolution_graph": isolate_evolution_graph,
        "allow_model_download": allow_model_download,
        "embedding_cache_dir": configured_embedding_cache_dir,
        "llm": llm_metadata,
        "random_seed": random_seed,
        "reasoner_ablations": reasoner_ablations or {},
        "static": static_summary,
        "evolving": evolving_summary,
        "delta_metrics": _metric_deltas(static_summary, evolving_summary),
        "n_evolution_updates": len(evolution_packets),
    }
    static_js = static_summary.get("wrong_choice_distribution", {}).get("js_divergence")
    evolving_js = evolving_summary.get("wrong_choice_distribution", {}).get("js_divergence")
    if isinstance(static_js, (int, float)) and isinstance(evolving_js, (int, float)):
        summary["delta_wrong_choice_js_divergence"] = evolving_js - static_js
    if hasattr(evolution_engine, "get_evolution_summary"):
        summary["evolution"] = evolution_engine.get_evolution_summary()

    return {
        "summary": summary,
        "static_packets": [packet.to_dict() for packet in static_packets],
        "evolving_packets": [packet.to_dict() for packet in evolving_packets],
        "evolution_packets": [packet.to_dict() for packet in evolution_packets],
    }


def write_secsa_evolution_comparison_bundle(
    run_dir: str | Path,
    result: dict,
    *,
    config: dict | None = None,
    write_packets: bool = True,
) -> dict:
    jsonl_artifacts = {}
    if write_packets:
        jsonl_artifacts = {
            "static_packets": result["static_packets"],
            "evolving_packets": result["evolving_packets"],
            "evolution_packets": result["evolution_packets"],
        }
    return write_named_artifact_bundle(
        Path(run_dir),
        summary=result["summary"],
        jsonl_artifacts=jsonl_artifacts,
        config=config,
    )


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
    parser.add_argument("--llm-provider", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-api-key-envs", default="")
    parser.add_argument("--llm-temperature", default="")
    parser.add_argument("--llm-reasoning-effort", default="")
    parser.add_argument("--llm-thinking", choices=("", "enabled", "disabled"), default="")
    parser.add_argument("--llm-timeout-seconds", default="")
    parser.add_argument("--llm-max-retries", default="")
    parser.add_argument("--min-choice-prediction-rate", type=float, default=0.0)
    parser.add_argument("--min-correctness-prediction-rate", type=float, default=0.0)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--no-isolate-evolution-graph", action="store_true")
    parser.add_argument("--evolution-graph-output", default="")
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--static-packets-output", default="")
    parser.add_argument("--evolving-packets-output", default="")
    parser.add_argument("--evolution-packets-output", default="")
    parser.add_argument("--run-dir", default="")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    try:
        result = run_secsa_evolution_comparison(
            max_episodes=args.max_episodes,
            min_history=args.min_history,
            eval_split=args.eval_split,
            graph_path=args.graph or None,
            include_groups=args.include_groups,
            run_dir=args.run_dir or None,
            evolution_graph_output=args.evolution_graph_output or None,
            isolate_evolution_graph=not args.no_isolate_evolution_graph,
            raise_on_error=args.raise_on_error,
            allow_model_download=args.allow_model_download,
            embedding_cache_dir=args.embedding_cache_dir or None,
            llm_provider=args.llm_provider or None,
            llm_model=args.llm_model or None,
            llm_base_url=args.llm_base_url or None,
            llm_api_key_envs=args.llm_api_key_envs or None,
            llm_temperature=args.llm_temperature or None,
            llm_reasoning_effort=args.llm_reasoning_effort or None,
            llm_thinking=args.llm_thinking or None,
            llm_timeout_seconds=args.llm_timeout_seconds or None,
            llm_max_retries=args.llm_max_retries or None,
            min_choice_prediction_rate=args.min_choice_prediction_rate,
            min_correctness_prediction_rate=args.min_correctness_prediction_rate,
            random_seed=args.random_seed,
        )
    except Exception as exc:
        if exc.__class__.__name__ == "EmbeddingModelUnavailable":
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        raise

    if args.summary_output:
        write_json(Path(args.summary_output), result["summary"])
    if args.static_packets_output:
        write_jsonl(Path(args.static_packets_output), result["static_packets"])
    if args.evolving_packets_output:
        write_jsonl(Path(args.evolving_packets_output), result["evolving_packets"])
    if args.evolution_packets_output:
        write_jsonl(Path(args.evolution_packets_output), result["evolution_packets"])

    if args.run_dir:
        write_secsa_evolution_comparison_bundle(
            Path(args.run_dir),
            result,
            config=vars(args),
        )

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
