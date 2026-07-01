"""Export generic harness episodes built from DBE-KT22 for Agent4Edu runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.common import select_train_eval
from secsa.baselines.agent4edu import export_agent4edu_dataset
from secsa.datasets import build_dbe_episodes


def export_agent4edu_dbe(
    *,
    output_dir: str | Path,
    max_episodes: int | None = 1000,
    min_history: int = 0,
    eval_split: str = "test",
) -> dict:
    episodes = build_dbe_episodes(max_episodes=max_episodes, min_history=min_history)
    train, eval_episodes = select_train_eval(episodes, eval_split=eval_split)
    paths = export_agent4edu_dataset(train, eval_episodes, output_dir)
    return {
        "dataset": "dbe_kt22",
        "baseline": "agent4edu",
        "n_episodes": len(episodes),
        "n_train": len(train),
        "n_eval": len(eval_episodes),
        "eval_split": eval_split,
        "output_dir": str(Path(output_dir)),
        "artifact_files": {
            key: str(path)
            for key, path in paths.items()
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-episodes", type=int, default=1000)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    summary = export_agent4edu_dbe(
        output_dir=args.output_dir,
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
