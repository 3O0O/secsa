"""Import Agent4Edu outputs and evaluate them with the SECSA harness."""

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
from secsa.baselines.agent4edu import import_agent4edu_results
from secsa.core.artifacts import write_json, write_jsonl, write_run_bundle
from secsa.actuation import select_choice_from_answer
from secsa.core.harness import EvaluationPacket
from secsa.datasets import build_dbe_episodes
from secsa.evaluation.dbe import DBEResponseEvaluator
from secsa.evaluation.metrics import (
    aggregate_packets,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
)


def evaluate_agent4edu_results(
    *,
    results_path: str | Path,
    max_episodes: int | None = 1000,
    min_history: int = 0,
    eval_split: str = "test",
    include_groups: bool = False,
) -> dict:
    episodes = build_dbe_episodes(max_episodes=max_episodes, min_history=min_history)
    _, eval_episodes = select_train_eval(episodes, eval_split=eval_split)
    episode_by_id = {episode.episode_id: episode for episode in eval_episodes}
    results = import_agent4edu_results(results_path)
    evaluator = DBEResponseEvaluator()

    packets: List[EvaluationPacket] = []
    unmatched = []
    for result in results:
        episode = episode_by_id.get(result.episode_id)
        if episode is None:
            unmatched.append(result.episode_id)
            continue
        selection = select_choice_from_answer(
            result.predicted_choice or result.final_answer,
            episode.problem_context.choices,
            source="agent4edu_import",
        )
        if selection.predicted_choice:
            result.predicted_choice = selection.predicted_choice
            result.metadata["choice_selection"] = selection.to_dict()
        packets.append(evaluator.evaluate(episode, result))

    summary = aggregate_packets(packets)
    summary["wrong_choice_distribution"] = aggregate_wrong_choice_distribution(packets)
    if include_groups:
        summary["groups"] = aggregate_standard_groups(packets)
    summary.update(
        {
            "dataset": "dbe_kt22",
            "baseline": "agent4edu",
            "n_episodes": len(episodes),
            "n_eval": len(eval_episodes),
            "n_imported_results": len(results),
            "n_matched": len(packets),
            "n_unmatched": len(unmatched),
            "unmatched_episode_ids": unmatched[:20],
            "eval_split": eval_split,
            "results_path": str(results_path),
        }
    )
    return {
        "summary": summary,
        "packets": [packet.to_dict() for packet in packets],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-path", required=True)
    parser.add_argument("--max-episodes", type=int, default=1000)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--include-groups", action="store_true")
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--packets-output", default="")
    parser.add_argument("--run-dir", default="")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    result = evaluate_agent4edu_results(
        results_path=args.results_path,
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
        include_groups=args.include_groups,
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
