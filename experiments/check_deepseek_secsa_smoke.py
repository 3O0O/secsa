"""Check whether DeepSeek-backed SECSA can run a small DBE smoke."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.run_secsa_evolution_comparison import (
    run_secsa_evolution_comparison,
    write_secsa_evolution_comparison_bundle,
)
from secsa.core.artifacts import write_json
from secsa.core.llm_backends import LLMBackendConfig, OpenAICompatibleLLM


DEFAULT_DEEPSEEK_KEY_ENVS = (
    "SECSA_LLM_API_KEY",
    "SECSA_DEEPSEEK_API_KEY",
    "DEEPSEEK_API_KEY",
)


def _default_cache_dir() -> str:
    configured = os.environ.get("SECSA_CACHE_DIR", "").strip()
    if configured:
        return configured
    candidate = Path.home() / ".cache" / "huggingface" / "hub"
    return str(candidate) if candidate.exists() else ""


def _metric(summary: dict, split: str, name: str) -> float | None:
    value = ((summary.get(split) or {}).get("metrics") or {}).get(name)
    return float(value) if isinstance(value, (int, float)) else None


def _passes_threshold(value: float | None, threshold: float) -> bool:
    return value is not None and value >= threshold


def check_prerequisites(
    *,
    graph_path: str | Path,
    embedding_cache_dir: str | Path,
    llm_model: str | None = None,
    llm_temperature: float | str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_thinking: str | None = None,
    llm_timeout_seconds: float | str | None = None,
    llm_max_retries: int | str | None = None,
) -> dict:
    llm_config = LLMBackendConfig.from_env(
        provider="deepseek",
        model=llm_model,
        api_key_envs=DEFAULT_DEEPSEEK_KEY_ENVS,
        temperature=llm_temperature,
        reasoning_effort=llm_reasoning_effort,
        thinking=llm_thinking,
        timeout_seconds=llm_timeout_seconds,
        max_retries=llm_max_retries,
    )
    graph = Path(graph_path)
    cache = Path(embedding_cache_dir) if str(embedding_cache_dir).strip() else Path("")
    return {
        "llm": llm_config.public_metadata(),
        "graph_path": str(graph),
        "graph_exists": graph.exists(),
        "embedding_cache_dir": str(cache) if str(embedding_cache_dir).strip() else "",
        "embedding_cache_exists": bool(str(embedding_cache_dir).strip()) and cache.exists(),
    }


def check_llm_connectivity(
    *,
    llm_model: str | None = None,
    llm_temperature: float | str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_thinking: str | None = None,
    llm_timeout_seconds: float | str | None = None,
    llm_max_retries: int | str | None = None,
    backend: object | None = None,
) -> dict:
    llm_config = LLMBackendConfig.from_env(
        provider="deepseek",
        model=llm_model,
        api_key_envs=DEFAULT_DEEPSEEK_KEY_ENVS,
        temperature=llm_temperature,
        reasoning_effort=llm_reasoning_effort,
        thinking=llm_thinking,
        timeout_seconds=llm_timeout_seconds,
        max_retries=llm_max_retries,
    )
    llm = backend or OpenAICompatibleLLM(llm_config)
    text = ""
    try:
        if hasattr(llm, "call"):
            text = str(llm.call('Return exactly this JSON: {"ok": true}') or "")
        elif hasattr(llm, "_call"):
            text = str(llm._call('Return exactly this JSON: {"ok": true}') or "")
    except Exception as exc:
        return {
            "attempted": True,
            "passed": False,
            "response_chars": 0,
            "error": f"{exc.__class__.__name__}: {exc}",
        }
    return {
        "attempted": True,
        "passed": bool(text.strip()),
        "response_chars": len(text),
        "error": getattr(llm, "last_error", ""),
    }


def build_smoke_report(
    *,
    summary: dict,
    prerequisites: dict,
    min_choice_prediction_rate: float,
    min_correctness_prediction_rate: float,
    min_choice_accuracy: float,
) -> dict:
    checks = []
    for split in ("static", "evolving"):
        checks.extend(
            [
                {
                    "name": f"{split}_choice_prediction_rate",
                    "value": _metric(summary, split, "has_choice_prediction"),
                    "threshold": min_choice_prediction_rate,
                },
                {
                    "name": f"{split}_correctness_prediction_rate",
                    "value": _metric(summary, split, "has_correctness_prediction"),
                    "threshold": min_correctness_prediction_rate,
                },
                {
                    "name": f"{split}_choice_accuracy",
                    "value": _metric(summary, split, "choice_accuracy"),
                    "threshold": min_choice_accuracy,
                },
            ]
        )
    for check in checks:
        check["passed"] = _passes_threshold(check["value"], check["threshold"])
    return {
        "schema_version": "secsa.deepseek_secsa_smoke_check.v1",
        "passed": all(check["passed"] for check in checks),
        "prerequisites": prerequisites,
        "summary": summary,
        "checks": checks,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-episodes", type=int, default=10)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--graph", default="artifacts/graphs/dbe_builder_graph.json")
    parser.add_argument("--embedding-cache-dir", default=_default_cache_dir())
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-temperature", default="")
    parser.add_argument("--llm-reasoning-effort", default="")
    parser.add_argument("--llm-thinking", choices=("", "enabled", "disabled"), default="")
    parser.add_argument("--llm-timeout-seconds", default="")
    parser.add_argument("--llm-max-retries", default="")
    parser.add_argument("--run-dir", default="artifacts/runs/deepseek_secsa_smoke")
    parser.add_argument("--report-output", default="")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--skip-llm-preflight", action="store_true")
    parser.add_argument("--min-choice-prediction-rate", type=float, default=0.95)
    parser.add_argument("--min-correctness-prediction-rate", type=float, default=0.95)
    parser.add_argument("--min-choice-accuracy", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prerequisites = check_prerequisites(
        graph_path=args.graph,
        embedding_cache_dir=args.embedding_cache_dir,
        llm_model=args.llm_model or None,
        llm_temperature=args.llm_temperature or None,
        llm_reasoning_effort=args.llm_reasoning_effort or None,
        llm_thinking=args.llm_thinking or None,
        llm_timeout_seconds=args.llm_timeout_seconds or None,
        llm_max_retries=args.llm_max_retries or None,
    )
    missing = [
        name
        for name, ok in (
            ("llm_api_key", prerequisites["llm"]["api_key_configured"]),
            ("graph_path", prerequisites["graph_exists"]),
            ("embedding_cache_dir", prerequisites["embedding_cache_exists"]),
        )
        if not ok
    ]
    if args.check_only or missing:
        report = {
            "schema_version": "secsa.deepseek_secsa_prerequisites.v1",
            "passed": not missing,
            "missing": missing,
            "prerequisites": prerequisites,
        }
        if args.report_output:
            write_json(args.report_output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if not missing else 2

    preflight = {"attempted": False, "passed": True, "response_chars": 0, "error": ""}
    if not args.skip_llm_preflight:
        preflight = check_llm_connectivity(
            llm_model=args.llm_model or None,
            llm_temperature=args.llm_temperature or None,
            llm_reasoning_effort=args.llm_reasoning_effort or None,
            llm_thinking=args.llm_thinking or None,
            llm_timeout_seconds=args.llm_timeout_seconds or None,
            llm_max_retries=args.llm_max_retries or None,
        )
        if not preflight["passed"]:
            report = {
                "schema_version": "secsa.deepseek_secsa_preflight.v1",
                "passed": False,
                "missing": ["llm_api_connectivity"],
                "prerequisites": prerequisites,
                "llm_preflight": preflight,
            }
            if args.report_output:
                write_json(args.report_output, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 2

    result = run_secsa_evolution_comparison(
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
        graph_path=args.graph,
        embedding_cache_dir=args.embedding_cache_dir,
        llm_provider="deepseek",
        llm_model=args.llm_model or None,
        llm_api_key_envs=list(DEFAULT_DEEPSEEK_KEY_ENVS),
        llm_temperature=args.llm_temperature or None,
        llm_reasoning_effort=args.llm_reasoning_effort or None,
        llm_thinking=args.llm_thinking or None,
        llm_timeout_seconds=args.llm_timeout_seconds or None,
        llm_max_retries=args.llm_max_retries or None,
        run_dir=args.run_dir,
    )
    if args.run_dir:
        write_secsa_evolution_comparison_bundle(
            args.run_dir,
            result,
            config=vars(args),
        )
    report = build_smoke_report(
        summary=result["summary"],
        prerequisites=prerequisites,
        min_choice_prediction_rate=args.min_choice_prediction_rate,
        min_correctness_prediction_rate=args.min_correctness_prediction_rate,
        min_choice_accuracy=args.min_choice_accuracy,
    )
    report["llm_preflight"] = preflight
    if args.report_output:
        write_json(args.report_output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
