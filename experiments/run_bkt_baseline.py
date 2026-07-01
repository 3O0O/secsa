"""Run the DBE-KT22 Bayesian Knowledge Tracing baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.common import select_train_eval
from secsa.baselines import BKTBaseline
from secsa.core.artifacts import write_json, write_jsonl, write_run_bundle
from secsa.core.harness import AgentRunConfig, EvaluationPacket
from secsa.datasets import build_dbe_episodes
from secsa.evaluation.dbe import DBEResponseEvaluator
from secsa.evaluation.metrics import (
    aggregate_packets,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
)


def run_bkt_baseline(
    *,
    max_episodes: int | None = None,
    min_history: int = 0,
    eval_split: str = "test",
    include_groups: bool = False,
    prior_weight: float = 3.0,
    p_learn: float = 0.12,
    p_guess: float = 0.2,
    p_slip: float = 0.1,
) -> dict:
    episodes = build_dbe_episodes(max_episodes=max_episodes, min_history=min_history)
    train, eval_episodes = select_train_eval(episodes, eval_split=eval_split)
    baseline = BKTBaseline.fit(
        train,
        prior_weight=prior_weight,
        p_learn=p_learn,
        p_guess=p_guess,
        p_slip=p_slip,
    )
    evaluator = DBEResponseEvaluator()
    config = AgentRunConfig(agent_name=baseline.name)

    packets: List[EvaluationPacket] = [
        evaluator.evaluate(episode, baseline.run_episode(episode, config))
        for episode in eval_episodes
    ]
    summary = aggregate_packets(packets)
    summary["wrong_choice_distribution"] = aggregate_wrong_choice_distribution(packets)
    if include_groups:
        summary["groups"] = aggregate_standard_groups(packets)
    summary.update(
        {
            "dataset": "dbe_kt22",
            "baseline": baseline.name,
            "n_episodes": len(episodes),
            "n_train": len(train),
            "n_eval": len(eval_episodes),
            "eval_split": eval_split,
            "prior_weight": prior_weight,
            "p_learn": p_learn,
            "p_guess": p_guess,
            "p_slip": p_slip,
        }
    )
    return {
        "summary": summary,
        "packets": [packet.to_dict() for packet in packets],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-episodes", type=int, default=1000)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--include-groups", action="store_true")
    parser.add_argument("--prior-weight", type=float, default=3.0)
    parser.add_argument("--p-learn", type=float, default=0.12)
    parser.add_argument("--p-guess", type=float, default=0.2)
    parser.add_argument("--p-slip", type=float, default=0.1)
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--packets-output", default="")
    parser.add_argument("--run-dir", default="")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    result = run_bkt_baseline(
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
        include_groups=args.include_groups,
        prior_weight=args.prior_weight,
        p_learn=args.p_learn,
        p_guess=args.p_guess,
        p_slip=args.p_slip,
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
