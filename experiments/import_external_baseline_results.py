"""Import harness-compatible external baseline predictions and evaluate them."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.common import select_train_eval
from secsa.baselines.external import external_record_to_run_result
from secsa.core.artifacts import write_json, write_jsonl, write_run_bundle
from secsa.core.harness import Episode, EvaluationPacket
from secsa.datasets import build_dbe_episodes
from secsa.evaluation.dbe import DBEResponseEvaluator
from secsa.evaluation.metrics import (
    aggregate_packets,
    aggregate_standard_groups,
    aggregate_wrong_choice_distribution,
)


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _prediction_map(rows: Iterable[dict]) -> dict[str, dict]:
    predictions = {}
    for row in rows:
        episode_id = str(row.get("episode_id") or row.get("id") or "").strip()
        if episode_id:
            predictions[episode_id] = row
    return predictions


def import_external_baseline_results(
    *,
    predictions_path: str | Path,
    baseline_name: str,
    max_episodes: int | None = None,
    min_history: int = 0,
    eval_split: str = "test",
    include_groups: bool = False,
    episodes: Sequence[Episode] | None = None,
) -> dict:
    all_episodes = list(
        episodes
        if episodes is not None
        else build_dbe_episodes(max_episodes=max_episodes, min_history=min_history)
    )
    _, eval_episodes = select_train_eval(all_episodes, eval_split=eval_split)
    predictions = _prediction_map(_read_jsonl(predictions_path))
    evaluator = DBEResponseEvaluator()
    packets: List[EvaluationPacket] = []

    for episode in eval_episodes:
        record = predictions.get(episode.episode_id)
        if not record:
            continue
        result = external_record_to_run_result(record, baseline_name=baseline_name)
        packets.append(evaluator.evaluate(episode, result))

    summary = aggregate_packets(packets)
    summary["wrong_choice_distribution"] = aggregate_wrong_choice_distribution(packets)
    if include_groups:
        summary["groups"] = aggregate_standard_groups(packets)
    summary.update(
        {
            "dataset": "dbe_kt22",
            "baseline": baseline_name,
            "n_episodes": len(all_episodes),
            "n_eval": len(eval_episodes),
            "n_matched": len(packets),
            "eval_split": eval_split,
            "predictions_path": str(predictions_path),
        }
    )
    return {
        "summary": summary,
        "packets": [packet.to_dict() for packet in packets],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--baseline-name", required=True)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--include-groups", action="store_true")
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--packets-output", default="")
    parser.add_argument("--run-dir", default="")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    result = import_external_baseline_results(
        predictions_path=args.predictions,
        baseline_name=args.baseline_name,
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
