"""Audit whether SECSA paper artifacts are ready for paper-level reporting."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from secsa.core.artifacts import write_json
from secsa.core.llm_backends import default_api_key_envs


REQUIRED_MAIN_RUNS = [
    "majority_question",
    "majority_kc",
    "irt_rasch",
    "bkt",
    "direct_llm",
    "agent4edu_official",
    "secsa_static_vs_evolving",
]

REQUIRED_ABLATIONS = [
    "full",
    "no_episodic_memory",
    "no_negative_strategies",
    "no_working_memory_decay",
    "no_trigger_hybrid_matching",
]

MAIN_TABLE_FILES = [
    "paper_tables.json",
    "main_comparison.csv",
    "paper_tables.md",
    "paired_significance.csv",
]

ANALYSIS_FILES = [
    "paper_analyses.json",
    "trace_analysis.csv",
    "qualitative_cases.jsonl",
    "evolution_analysis.csv",
    "evolution_timeline.csv",
]

ABLATION_TABLE_FILES = [
    "ablation_tables.json",
    "ablation_comparison.csv",
    "ablation_tables.md",
]


def _read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _check(name: str, passed: bool, reason: str = "", *, critical: bool = True) -> dict:
    return {
        "name": name,
        "status": "passed" if passed else "failed",
        "critical": critical,
        "reason": reason,
    }


def _path_exists(path: str | Path | None) -> bool:
    return bool(path) and Path(str(path)).exists()


def _agent4edu_entrypoint_exists(root: str | Path | None) -> bool:
    return bool(root) and (Path(str(root)) / "Code" / "main.py").exists()


def _llm_api_key_envs(env: Mapping[str, str]) -> tuple[str, ...]:
    provider = str(env.get("SECSA_LLM_PROVIDER") or "deepseek").strip().lower()
    return default_api_key_envs(provider)


def _metric(summary: dict, metric_name: str) -> Any:
    return (summary.get("metrics") or {}).get(metric_name)


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _effective_eval_n(summary: dict) -> int | None:
    n_matched = _as_int(summary.get("n_matched"))
    if n_matched is not None:
        return n_matched
    n_packets = _as_int(summary.get("n"))
    if n_packets is not None:
        return n_packets
    return _as_int(summary.get("n_eval"))


def _coverage_ok(summary: dict, min_prediction_rate: float) -> bool:
    choice = _metric(summary, "has_choice_prediction")
    correctness = _metric(summary, "has_correctness_prediction")
    try:
        return float(choice) >= min_prediction_rate and float(correctness) >= min_prediction_rate
    except (TypeError, ValueError):
        return False


def _run_records_by_id(suite_summary: dict) -> dict[str, dict]:
    return {
        str(record.get("id", "")): record
        for record in suite_summary.get("runs", [])
        if record.get("id")
    }


def _summary_for_run(record: dict) -> dict:
    return record.get("summary") if isinstance(record.get("summary"), dict) else {}


def _audit_main_suite(
    *,
    suite_summary_path: Path,
    min_prediction_rate: float,
    min_eval_episodes: int,
) -> tuple[list[dict], dict]:
    checks = []
    if not suite_summary_path.exists():
        checks.append(_check("main_suite_summary_exists", False, f"missing:{suite_summary_path}"))
        return checks, {}

    suite_summary = _read_json(suite_summary_path)
    checks.append(
        _check(
            "main_suite_schema",
            suite_summary.get("schema_version") == "secsa.paper_suite_result.v1",
            f"schema={suite_summary.get('schema_version')!r}",
        )
    )
    records = _run_records_by_id(suite_summary)
    for run_id in REQUIRED_MAIN_RUNS:
        record = records.get(run_id)
        checks.append(
            _check(
                f"main_run_completed:{run_id}",
                bool(record and record.get("status") == "completed"),
                (record or {}).get("reason", "missing"),
            )
        )

    failed = [record.get("id") for record in suite_summary.get("runs", []) if record.get("status") == "failed"]
    checks.append(_check("main_suite_no_failed_runs", not failed, ",".join(str(item) for item in failed)))

    completed_counts = {}
    for run_id in REQUIRED_MAIN_RUNS:
        record = records.get(run_id) or {}
        if record.get("status") != "completed":
            continue
        summary = _summary_for_run(record)
        if run_id == "secsa_static_vs_evolving":
            split_counts = []
            for split in ("static", "evolving"):
                split_n = _effective_eval_n(summary.get(split) or {})
                split_counts.append(split_n)
                checks.append(
                    _check(
                        f"main_run_min_eval:secsa_{split}",
                        split_n is not None and split_n >= min_eval_episodes,
                        f"n={split_n}, min_eval_episodes={min_eval_episodes}",
                    )
                )
            completed_counts[run_id] = min(
                count for count in split_counts if count is not None
            ) if all(count is not None for count in split_counts) else None
            continue

        effective_n = _effective_eval_n(summary)
        completed_counts[run_id] = effective_n
        checks.append(
            _check(
                f"main_run_min_eval:{run_id}",
                effective_n is not None and effective_n >= min_eval_episodes,
                f"n={effective_n}, min_eval_episodes={min_eval_episodes}",
            )
        )

    comparable_counts = {
        run_id: count
        for run_id, count in completed_counts.items()
        if count is not None
    }
    if len(comparable_counts) >= 2:
        unique_counts = sorted(set(comparable_counts.values()))
        checks.append(
            _check(
                "main_suite_eval_count_parity",
                len(unique_counts) == 1,
                json.dumps(comparable_counts, ensure_ascii=False, sort_keys=True),
            )
        )

    for run_id in ("direct_llm", "agent4edu_official"):
        record = records.get(run_id) or {}
        if record.get("status") == "completed":
            checks.append(
                _check(
                    f"prediction_coverage:{run_id}",
                    _coverage_ok(_summary_for_run(record), min_prediction_rate),
                    f"min_prediction_rate={min_prediction_rate}",
                )
            )

    agent4edu = records.get("agent4edu_official") or {}
    agent4edu_summary = _summary_for_run(agent4edu)
    if agent4edu.get("status") == "completed":
        n_eval = _as_int(agent4edu_summary.get("n_eval"))
        n_matched = _as_int(agent4edu_summary.get("n_matched"))
        match_rate = (n_matched / n_eval) if n_eval and n_matched is not None else None
        checks.append(
            _check(
                "agent4edu_match_coverage",
                match_rate is not None and match_rate >= min_prediction_rate,
                f"n_matched={n_matched}, n_eval={n_eval}, min_prediction_rate={min_prediction_rate}",
            )
        )
        llm_provider = str(agent4edu_summary.get("llm_provider", "")).strip().lower()
        checks.append(
            _check(
                "agent4edu_non_mock_provider",
                bool(llm_provider) and llm_provider != "mock",
                f"llm_provider={llm_provider or '<missing>'}",
            )
        )

    secsa = records.get("secsa_static_vs_evolving") or {}
    secsa_summary = _summary_for_run(secsa)
    if secsa.get("status") == "completed":
        for split in ("static", "evolving"):
            checks.append(
                _check(
                    f"prediction_coverage:secsa_{split}",
                    _coverage_ok(secsa_summary.get(split) or {}, min_prediction_rate),
                    f"min_prediction_rate={min_prediction_rate}",
                )
            )

    return checks, suite_summary


def _audit_required_files(directory: Path, filenames: Sequence[str], prefix: str) -> list[dict]:
    checks = []
    for filename in filenames:
        path = directory / filename
        checks.append(
            _check(
                f"{prefix}:{filename}",
                path.exists(),
                "" if path.exists() else f"missing:{path}",
            )
        )
    return checks


def _audit_ablation_summary(
    ablation_summary_path: Path,
    *,
    min_prediction_rate: float,
    min_eval_episodes: int,
) -> tuple[list[dict], dict]:
    checks = []
    if not ablation_summary_path.exists():
        checks.append(_check("ablation_summary_exists", False, f"missing:{ablation_summary_path}"))
        return checks, {}

    ablation_summary = _read_json(ablation_summary_path)
    checks.append(
        _check(
            "ablation_summary_schema",
            ablation_summary.get("schema_version") == "secsa.ablation_suite.v1",
            f"schema={ablation_summary.get('schema_version')!r}",
        )
    )
    records = {
        str(record.get("id", "")): record
        for record in ablation_summary.get("runs", [])
        if record.get("id")
    }
    for ablation_id in REQUIRED_ABLATIONS:
        record = records.get(ablation_id)
        checks.append(
            _check(
                f"ablation_completed:{ablation_id}",
                bool(record and record.get("status") == "completed"),
                (record or {}).get("reason", "missing"),
            )
        )
        if not record or record.get("status") != "completed":
            continue
        record_summary = record.get("summary") if isinstance(record.get("summary"), dict) else {}
        for split in ("static", "evolving"):
            split_summary = record_summary.get(split) if isinstance(record_summary.get(split), dict) else {}
            split_n = _effective_eval_n(split_summary)
            checks.append(
                _check(
                    f"ablation_min_eval:{ablation_id}:{split}",
                    split_n is not None and split_n >= min_eval_episodes,
                    f"n={split_n}, min_eval_episodes={min_eval_episodes}",
                )
            )
            checks.append(
                _check(
                    f"prediction_coverage:ablation:{ablation_id}:{split}",
                    _coverage_ok(split_summary, min_prediction_rate),
                    f"min_prediction_rate={min_prediction_rate}",
                )
            )
    return checks, ablation_summary


def audit_paper_readiness(
    *,
    suite_summary_path: str | Path = "artifacts/runs/dbe_paper_main/suite_summary.json",
    paper_tables_dir: str | Path | None = None,
    paper_analyses_dir: str | Path | None = None,
    ablation_summary_path: str | Path = "artifacts/runs/secsa_ablation_suite/ablation_summary.json",
    ablation_tables_dir: str | Path | None = None,
    min_prediction_rate: float = 0.95,
    min_eval_episodes: int = 100,
    env: Mapping[str, str] | None = None,
) -> dict:
    env = os.environ if env is None else env
    suite_path = Path(suite_summary_path)
    suite_dir = suite_path.parent
    tables_dir = Path(paper_tables_dir or suite_dir / "tables")
    analyses_dir = Path(paper_analyses_dir or suite_dir / "analyses")
    ablation_path = Path(ablation_summary_path)
    ablation_dir = ablation_path.parent
    ablation_tables = Path(ablation_tables_dir or ablation_dir / "tables")

    checks = []
    llm_key_envs = _llm_api_key_envs(env)
    checks.append(
        _check(
            "llm_credentials_configured",
            any(env.get(key) for key in llm_key_envs),
            "missing_any:" + "|".join(llm_key_envs),
        )
    )
    checks.append(
        _check(
            "agent4edu_root_exists",
            _path_exists(env.get("AGENT4EDU_ROOT")),
            "missing_or_not_found:AGENT4EDU_ROOT",
        )
    )
    checks.append(
        _check(
            "agent4edu_entrypoint_exists",
            _agent4edu_entrypoint_exists(env.get("AGENT4EDU_ROOT")),
            "missing_or_not_found:AGENT4EDU_ROOT/Code/main.py",
        )
    )
    checks.append(
        _check(
            "agent4edu_llm_provider_configured",
            bool(env.get("AGENT4EDU_LLM_PROVIDER")),
            "missing:AGENT4EDU_LLM_PROVIDER",
        )
    )
    agent4edu_python = env.get("AGENT4EDU_PYTHON")
    checks.append(
        _check(
            "agent4edu_python_configured",
            bool(agent4edu_python) and bool(shutil.which(str(agent4edu_python)) or Path(str(agent4edu_python)).exists()),
            "missing_or_not_found:AGENT4EDU_PYTHON",
        )
    )
    checks.append(
        _check(
            "embedding_cache_dir_exists",
            _path_exists(env.get("SECSA_CACHE_DIR")),
            "missing_or_not_found:SECSA_CACHE_DIR",
        )
    )

    main_checks, suite_summary = _audit_main_suite(
        suite_summary_path=suite_path,
        min_prediction_rate=min_prediction_rate,
        min_eval_episodes=min_eval_episodes,
    )
    checks.extend(main_checks)
    checks.extend(_audit_required_files(tables_dir, MAIN_TABLE_FILES, "main_table_file"))
    checks.extend(_audit_required_files(analyses_dir, ANALYSIS_FILES, "analysis_file"))

    ablation_checks, ablation_summary = _audit_ablation_summary(
        ablation_path,
        min_prediction_rate=min_prediction_rate,
        min_eval_episodes=min_eval_episodes,
    )
    checks.extend(ablation_checks)
    checks.extend(_audit_required_files(ablation_tables, ABLATION_TABLE_FILES, "ablation_table_file"))

    critical_failures = [check for check in checks if check["critical"] and check["status"] != "passed"]
    return {
        "schema_version": "secsa.paper_readiness_audit.v1",
        "ready": not critical_failures,
        "min_prediction_rate": min_prediction_rate,
        "min_eval_episodes": min_eval_episodes,
        "suite_summary_path": str(suite_path),
        "ablation_summary_path": str(ablation_path),
        "n_checks": len(checks),
        "n_failed": len([check for check in checks if check["status"] != "passed"]),
        "critical_failures": critical_failures,
        "checks": checks,
        "suite": suite_summary.get("suite", ""),
        "ablation_agent": ablation_summary.get("agent", ""),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-summary", default="artifacts/runs/dbe_paper_main/suite_summary.json")
    parser.add_argument("--paper-tables-dir", default="")
    parser.add_argument("--paper-analyses-dir", default="")
    parser.add_argument("--ablation-summary", default="artifacts/runs/secsa_ablation_suite/ablation_summary.json")
    parser.add_argument("--ablation-tables-dir", default="")
    parser.add_argument("--min-prediction-rate", type=float, default=0.95)
    parser.add_argument("--min-eval-episodes", type=int, default=100)
    parser.add_argument("--output", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    audit = audit_paper_readiness(
        suite_summary_path=args.suite_summary,
        paper_tables_dir=args.paper_tables_dir or None,
        paper_analyses_dir=args.paper_analyses_dir or None,
        ablation_summary_path=args.ablation_summary,
        ablation_tables_dir=args.ablation_tables_dir or None,
        min_prediction_rate=args.min_prediction_rate,
        min_eval_episodes=args.min_eval_episodes,
    )
    if args.output:
        write_json(args.output, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
