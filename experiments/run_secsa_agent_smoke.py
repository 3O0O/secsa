"""Run a small SECSA AgentPort smoke evaluation on DBE-KT22 episodes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, List

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.common import select_train_eval
from experiments.llm_options import configure_legacy_llm_backend
from secsa.core.artifacts import write_json, write_jsonl, write_run_bundle
from secsa.core.harness import AgentRunConfig, EvaluationPacket, EvolutionPacket
from secsa.core.ports import SECSAAgentPort
from secsa.datasets import build_dbe_episodes
from secsa.evaluation.dbe import DBEResponseEvaluator
from secsa.evaluation.metrics import (
    aggregate_packets,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
)
from secsa.evolution import HarnessEvolutionAdapter


def run_secsa_agent_smoke(
    *,
    max_episodes: int | None = 20,
    min_history: int = 0,
    eval_split: str = "test",
    graph_path: str | None = None,
    include_groups: bool = False,
    reasoner: Any | None = None,
    evolution_engine: Any | None = None,
    evolve: bool = False,
    raise_on_error: bool = False,
    allow_model_download: bool = False,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key_envs: str | list[str] | None = None,
    llm_temperature: float | str | None = None,
) -> dict:
    if not allow_model_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    llm_metadata = configure_legacy_llm_backend(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_envs=llm_api_key_envs,
        llm_temperature=llm_temperature,
    )

    episodes = build_dbe_episodes(max_episodes=max_episodes, min_history=min_history)
    _, eval_episodes = select_train_eval(episodes, eval_split=eval_split)
    agent = SECSAAgentPort(
        graph_path=graph_path,
        reasoner=reasoner,
        evolution=evolution_engine if evolve else None,
    )
    evaluator = DBEResponseEvaluator()
    evolution_adapter = HarnessEvolutionAdapter(evolution_engine) if evolve and evolution_engine else None
    config = AgentRunConfig(
        agent_name=agent.name,
        mode="evolving" if evolve else "static",
        options={"raise_on_error": raise_on_error},
    )

    packets: List[EvaluationPacket] = []
    evolution_packets: List[EvolutionPacket] = []
    for episode in eval_episodes:
        packet = evaluator.evaluate(episode, agent.run_episode(episode, config))
        packets.append(packet)
        if evolution_adapter:
            evolution_packets.append(evolution_adapter.evolve(packet))

    summary = aggregate_packets(packets)
    summary["wrong_choice_distribution"] = aggregate_wrong_choice_distribution(packets)
    if include_groups:
        summary["groups"] = aggregate_standard_groups(packets)
    summary.update(
        {
            "dataset": "dbe_kt22",
            "agent": agent.name,
            "n_episodes": len(episodes),
            "n_eval": len(eval_episodes),
            "eval_split": eval_split,
            "graph_path": graph_path or "",
            "allow_model_download": allow_model_download,
            "llm": llm_metadata,
            "mode": config.mode,
            "n_evolution_updates": len(evolution_packets),
        }
    )
    if evolution_engine and hasattr(evolution_engine, "get_evolution_summary"):
        summary["evolution"] = evolution_engine.get_evolution_summary()
    return {
        "summary": summary,
        "packets": [packet.to_dict() for packet in packets],
        "evolution_packets": [packet.to_dict() for packet in evolution_packets],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-episodes", type=int, default=20)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--graph", default="")
    parser.add_argument("--include-groups", action="store_true")
    parser.add_argument("--raise-on-error", action="store_true")
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--llm-provider", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-api-key-envs", default="")
    parser.add_argument("--llm-temperature", default="")
    parser.add_argument("--evolve", action="store_true")
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--packets-output", default="")
    parser.add_argument("--evolution-packets-output", default="")
    parser.add_argument("--run-dir", default="")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    evolution_engine = None
    if args.evolve:
        if not args.allow_model_download:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from secsa.legacy.evolution_engine import SECSAEvolution

        evolution_engine = SECSAEvolution(graph_path=args.graph or None)

    result = run_secsa_agent_smoke(
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
        graph_path=args.graph or None,
        include_groups=args.include_groups,
        evolution_engine=evolution_engine,
        evolve=args.evolve,
        raise_on_error=args.raise_on_error,
        allow_model_download=args.allow_model_download,
        llm_provider=args.llm_provider or None,
        llm_model=args.llm_model or None,
        llm_base_url=args.llm_base_url or None,
        llm_api_key_envs=args.llm_api_key_envs or None,
        llm_temperature=args.llm_temperature or None,
    )

    if args.summary_output:
        write_json(Path(args.summary_output), result["summary"])

    if args.packets_output:
        write_jsonl(Path(args.packets_output), result["packets"])

    if args.evolution_packets_output:
        write_jsonl(Path(args.evolution_packets_output), result["evolution_packets"])

    if args.run_dir:
        extra_jsonl = (
            {"evolution_packets": result["evolution_packets"]}
            if result["evolution_packets"]
            else None
        )
        write_run_bundle(
            Path(args.run_dir),
            summary=result["summary"],
            packets=result["packets"],
            config=vars(args),
            extra_jsonl=extra_jsonl,
        )

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
