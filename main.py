"""Project-level launcher for the SECSA DBE-KT22 paper line.

The canonical implementation lives under ``secsa/`` and ``experiments/``.
This root entrypoint intentionally stays thin so it does not become a second,
outdated workflow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MAIN_CONFIG = PROJECT_ROOT / "configs" / "experiments" / "dbe_paper_main.json"
DEFAULT_PLAN_OUTPUT = Path("/private/tmp/secsa_paper_suite_plan")


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _project_overview() -> dict:
    return {
        "project": "SECSA",
        "paper_line": "Graph-Grounded Self-Evolving Cognitive Student Agent for Learner Response Simulation",
        "main_dataset": "DBE-KT22",
        "primary_baseline": "Agent4Edu",
        "roadmap": _relative(PROJECT_ROOT / "ROADMAP.md"),
        "paper_outline": _relative(PROJECT_ROOT / "docs" / "PAPER_OUTLINE.md"),
        "environment": _relative(PROJECT_ROOT / "docs" / "ENVIRONMENT.md"),
        "common_commands": [
            "python3 -m secsa.core.builder --dataset dbe_kt22 --inspect-only --preview-problems 1",
            "python3 -m secsa.core.reasoner --dataset dbe_kt22 --inspect-only --preview-problems 1",
            "python3 experiments/run_paper_suite.py --config configs/experiments/dbe_paper_main.json --dry-run",
            "python3 experiments/audit_paper_readiness.py",
            "python3 -m pytest tests",
        ],
        "external_blockers_for_full_paper_run": [
            "LLM credentials such as SECSA_LLM_API_KEY, SECSA_DEEPSEEK_API_KEY, or DEEPSEEK_API_KEY",
            "AGENT4EDU_ROOT pointing to an official Agent4Edu checkout",
            "AGENT4EDU_LLM_PROVIDER set to a real official-run provider",
            "SECSA_CACHE_DIR pointing to a local embedding model cache",
        ],
    }


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _run_plan(args: argparse.Namespace) -> int:
    from experiments.run_paper_suite import run_paper_suite

    summary = run_paper_suite(
        config_path=args.config,
        output_dir=args.output_dir,
        run_ids=args.run_id or None,
        dry_run=True,
        fail_fast=False,
        option_overrides=_llm_option_overrides(args),
    )
    _print_json(summary)
    return 0


def _llm_option_overrides(args: argparse.Namespace) -> dict:
    return {
        "llm_provider": getattr(args, "llm_provider", ""),
        "llm_model": getattr(args, "llm_model", ""),
        "llm_base_url": getattr(args, "llm_base_url", ""),
        "llm_api_key_envs": getattr(args, "llm_api_key_envs", ""),
        "llm_temperature": getattr(args, "llm_temperature", ""),
        "llm_reasoning_effort": getattr(args, "llm_reasoning_effort", ""),
        "llm_thinking": getattr(args, "llm_thinking", ""),
    }


def _run_inspect(args: argparse.Namespace) -> int:
    argv = [
        "--dataset",
        args.dataset,
        "--inspect-only",
        "--preview-problems",
        str(args.preview_problems),
    ]
    if args.target == "builder":
        from secsa.core.builder import main as builder_main

        return int(builder_main(argv))

    from secsa.core.reasoner import main as reasoner_main

    return int(reasoner_main(argv))


def _run_audit(args: argparse.Namespace) -> int:
    from experiments.audit_paper_readiness import audit_paper_readiness

    report = audit_paper_readiness(
        suite_summary_path=args.suite_summary,
        ablation_summary_path=args.ablation_summary,
        min_prediction_rate=args.min_prediction_rate,
        min_eval_episodes=args.min_eval_episodes,
    )
    _print_json(report)
    return 0 if report.get("ready") else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Thin SECSA project launcher. Use ROADMAP.md for the authoritative workflow.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("overview", help="Print the current DBE-KT22 paper-line overview.")

    plan = subparsers.add_parser(
        "plan",
        help="Dry-run a paper suite and show which runs are ready or blocked.",
    )
    plan.add_argument("--config", default=str(DEFAULT_MAIN_CONFIG))
    plan.add_argument("--output-dir", default=str(DEFAULT_PLAN_OUTPUT))
    plan.add_argument("--run-id", action="append", default=[])
    plan.add_argument("--llm-provider", default="")
    plan.add_argument("--llm-model", default="")
    plan.add_argument("--llm-base-url", default="")
    plan.add_argument("--llm-api-key-envs", default="")
    plan.add_argument("--llm-temperature", default="")
    plan.add_argument("--llm-reasoning-effort", default="")
    plan.add_argument("--llm-thinking", choices=("", "enabled", "disabled"), default="")
    plan.set_defaults(func=_run_plan)

    inspect = subparsers.add_parser(
        "inspect",
        help="Preview DBE builder or reasoner inputs without running LLM reasoning.",
    )
    inspect.add_argument("--target", choices=("builder", "reasoner"), default="builder")
    inspect.add_argument("--dataset", default="dbe_kt22")
    inspect.add_argument("--preview-problems", type=int, default=1)
    inspect.set_defaults(func=_run_inspect)

    audit = subparsers.add_parser(
        "audit",
        help="Run the strict paper-readiness audit on existing artifacts.",
    )
    audit.add_argument(
        "--suite-summary",
        default="artifacts/runs/dbe_paper_main/suite_summary.json",
    )
    audit.add_argument(
        "--ablation-summary",
        default="artifacts/runs/secsa_ablation_suite/ablation_summary.json",
    )
    audit.add_argument("--min-prediction-rate", type=float, default=0.95)
    audit.add_argument("--min-eval-episodes", type=int, default=100)
    audit.set_defaults(func=_run_audit)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None) or args.command == "overview":
        _print_json(_project_overview())
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
