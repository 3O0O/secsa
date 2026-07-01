"""Run the DBE-KT22 direct-LLM baseline through the SECSA harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.common import select_train_eval
from experiments.quality_gates import (
    build_prediction_coverage_checks,
    enforce_quality_checks,
)
from secsa.baselines import DirectLLMBaseline
from secsa.core.artifacts import write_json, write_jsonl, write_run_bundle
from secsa.core.harness import AgentRunConfig, EvaluationPacket
from secsa.core.llm_backends import LLMBackendConfig
from secsa.datasets import build_dbe_episodes
from secsa.evaluation.dbe import DBEResponseEvaluator
from secsa.evaluation.metrics import (
    aggregate_packets,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
)


def run_direct_llm_baseline(
    *,
    max_episodes: int | None = 100,
    min_history: int = 0,
    eval_split: str = "test",
    include_groups: bool = False,
    llm: Any | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key_envs: str | list[str] | None = None,
    llm_temperature: float | str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_thinking: str | None = None,
    llm_timeout_seconds: float | str | None = None,
    llm_max_retries: int | str | None = None,
    raise_on_error: bool = False,
    min_choice_prediction_rate: float | None = None,
    min_correctness_prediction_rate: float | None = None,
) -> dict:
    episodes = build_dbe_episodes(max_episodes=max_episodes, min_history=min_history)
    _, eval_episodes = select_train_eval(episodes, eval_split=eval_split)
    llm_config = LLMBackendConfig.from_env(
        provider=llm_provider,
        model=llm_model,
        base_url=llm_base_url,
        api_key_envs=llm_api_key_envs,
        temperature=llm_temperature,
        reasoning_effort=llm_reasoning_effort,
        thinking=llm_thinking,
        timeout_seconds=llm_timeout_seconds,
        max_retries=llm_max_retries,
    )
    baseline = DirectLLMBaseline(llm=llm, llm_config=llm_config)
    evaluator = DBEResponseEvaluator()
    config = AgentRunConfig(
        agent_name=baseline.name,
        options={"raise_on_error": raise_on_error},
    )

    packets: List[EvaluationPacket] = [
        evaluator.evaluate(episode, baseline.run_episode(episode, config))
        for episode in eval_episodes
    ]
    summary = aggregate_packets(packets)
    summary["wrong_choice_distribution"] = aggregate_wrong_choice_distribution(packets)
    if include_groups:
        summary["groups"] = aggregate_standard_groups(packets)
    quality_gates = build_prediction_coverage_checks(
        summary,
        run_label=baseline.name,
        min_choice_prediction_rate=min_choice_prediction_rate,
        min_correctness_prediction_rate=min_correctness_prediction_rate,
    )
    if quality_gates:
        summary["quality_gates"] = quality_gates
        enforce_quality_checks(quality_gates)
    summary.update(
        {
            "dataset": "dbe_kt22",
            "baseline": baseline.name,
            "n_episodes": len(episodes),
            "n_eval": len(eval_episodes),
            "eval_split": eval_split,
            "llm": baseline.llm_metadata(),
        }
    )
    return {
        "summary": summary,
        "packets": [packet.to_dict() for packet in packets],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-episodes", type=int, default=100)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--include-groups", action="store_true")
    parser.add_argument("--raise-on-error", action="store_true")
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
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--packets-output", default="")
    parser.add_argument("--run-dir", default="")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    result = run_direct_llm_baseline(
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
        include_groups=args.include_groups,
        raise_on_error=args.raise_on_error,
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
    )

    if args.summary_output:
        write_json(Path(args.summary_output), result["summary"])

    if args.packets_output:
        write_jsonl(Path(args.packets_output), result["packets"])

    if args.run_dir:
        write_run_bundle(
            Path(args.run_dir),
            summary=result["summary"],
            packets=result["packets"],
            config=vars(args),
        )

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
