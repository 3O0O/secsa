"""Run reproducible paper experiment suites from JSON presets."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.run_agent4edu_official import run_agent4edu_official
from experiments.run_bkt_baseline import run_bkt_baseline
from experiments.run_direct_llm_baseline import run_direct_llm_baseline
from experiments.import_external_baseline_results import import_external_baseline_results
from experiments.run_irt_baseline import run_irt_baseline
from experiments.run_majority_baseline import run_majority_baseline
from experiments.run_secsa_evolution_comparison import (
    run_secsa_evolution_comparison,
    write_secsa_evolution_comparison_bundle,
)
from secsa.core.artifacts import write_json, write_run_bundle
from secsa.core.llm_backends import default_api_key_envs, normalize_env_names


SUPPORTED_RUN_TYPES = {
    "agent4edu_official",
    "bkt",
    "direct_llm",
    "external_predictions",
    "irt_rasch",
    "majority_kc",
    "majority_question",
    "secsa_evolution_comparison",
}

LLM_RUN_TYPES = {"agent4edu_official", "direct_llm", "secsa_evolution_comparison"}
LLM_OPTION_KEYS = {
    "llm_api_key_envs",
    "llm_base_url",
    "llm_model",
    "llm_provider",
    "llm_reasoning_effort",
    "llm_temperature",
    "llm_thinking",
    "llm_timeout_seconds",
    "llm_max_retries",
}


def load_paper_suite_config(path: str | Path) -> dict:
    config_path = Path(path)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    if config.get("schema_version") != "secsa.paper_suite.v1":
        raise ValueError(f"Unsupported paper suite schema: {config.get('schema_version')!r}")
    if not isinstance(config.get("runs"), list):
        raise ValueError("Paper suite config must contain a 'runs' list.")

    seen_ids = set()
    for run in config["runs"]:
        run_id = str(run.get("id", "")).strip()
        run_type = str(run.get("type", "")).strip()
        if not run_id:
            raise ValueError("Every suite run must define a non-empty 'id'.")
        if run_id in seen_ids:
            raise ValueError(f"Duplicate suite run id: {run_id}")
        if run_type not in SUPPORTED_RUN_TYPES:
            raise ValueError(f"Unsupported run type for {run_id}: {run_type}")
        seen_ids.add(run_id)
    return config


def _resolve_env_placeholders(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        return os.environ.get(value[1:], "")
    if isinstance(value, dict):
        return {key: _resolve_env_placeholders(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env_placeholders(item) for item in value]
    return value


def _merge_options(defaults: dict, run: dict, option_overrides: dict | None = None) -> dict:
    options = dict(defaults)
    options.update(run.get("options", {}) or {})
    options.update(_run_option_overrides(run.get("type", ""), option_overrides or {}))
    return _resolve_env_placeholders(options)


def _run_option_overrides(run_type: str, option_overrides: dict) -> dict:
    overrides = {key: value for key, value in option_overrides.items() if value not in {None, ""}}
    if run_type in LLM_RUN_TYPES:
        return {key: value for key, value in overrides.items() if key in LLM_OPTION_KEYS}
    return {}


def _selected(run: dict, run_ids: set[str] | None) -> bool:
    return run_ids is None or run.get("id") in run_ids


def _missing_required_env(run: dict) -> list[str]:
    return [
        key
        for key in run.get("required_env", []) or []
        if not os.environ.get(str(key))
    ]


def _normalize_env_any_groups(raw_groups: Any) -> list[list[str]]:
    if not raw_groups:
        return []
    if isinstance(raw_groups, str):
        return [[raw_groups]]
    if not isinstance(raw_groups, list):
        raise ValueError("Suite field 'required_env_any' must be a list.")

    if all(isinstance(item, str) for item in raw_groups):
        return [[str(item) for item in raw_groups]]

    groups = []
    for group in raw_groups:
        if isinstance(group, str):
            groups.append([group])
        elif isinstance(group, list):
            groups.append([str(key) for key in group])
        else:
            raise ValueError("Each 'required_env_any' entry must be a string or list of strings.")
    return groups


def _missing_required_env_any(run: dict) -> list[str]:
    missing = []
    for group in _normalize_env_any_groups(run.get("required_env_any", [])):
        if group and not any(os.environ.get(key) for key in group):
            missing.append("|".join(group))
    return missing


def _missing_llm_credentials(run: dict, options: dict) -> list[str]:
    if run.get("type") not in LLM_RUN_TYPES:
        return []
    if str(options.get("llm_provider") or "").strip().lower() == "mock":
        return []
    explicit_envs = normalize_env_names(options.get("llm_api_key_envs"))
    if explicit_envs:
        env_group = list(explicit_envs)
    elif run.get("required_env_any"):
        return _missing_required_env_any(run)
    else:
        env_group = list(default_api_key_envs(str(options.get("llm_provider") or "deepseek")))
    if env_group and not any(os.environ.get(key) for key in env_group):
        return ["|".join(env_group)]
    return []


def _missing_required_options(run: dict, options: dict) -> list[str]:
    missing = []
    for key in run.get("required_options", []) or []:
        value = options.get(str(key))
        if value is None or str(value).strip() == "":
            missing.append(str(key))
    return missing


def _missing_required_paths(run: dict, options: dict) -> list[str]:
    missing = []
    for item in run.get("required_paths", []) or []:
        key_or_path = str(item)
        value = options.get(key_or_path, key_or_path)
        if value is None or str(value).strip() == "" or not Path(str(value)).exists():
            missing.append(key_or_path)
    return missing


def _run_status_before_execution(
    *,
    run: dict,
    options: dict,
    run_ids: set[str] | None,
) -> tuple[str, str]:
    if not _selected(run, run_ids):
        return "skipped", "not_selected"
    if run.get("enabled", True) is False:
        return "skipped", "disabled"

    missing_env = _missing_required_env(run)
    if missing_env:
        return "skipped", "missing_env:" + ",".join(missing_env)

    missing_env_any = _missing_required_env_any(run)
    if missing_env_any:
        return "skipped", "missing_env_any:" + ",".join(missing_env_any)

    missing_options = _missing_required_options(run, options)
    if missing_options:
        return "skipped", "missing_options:" + ",".join(missing_options)

    missing_paths = _missing_required_paths(run, options)
    if missing_paths:
        return "skipped", "missing_paths:" + ",".join(missing_paths)

    missing_llm = _missing_llm_credentials(run, options)
    if missing_llm:
        return "skipped", "missing_env_any:" + ",".join(missing_llm)

    return "ready", ""


def build_suite_plan(
    config: dict,
    run_ids: Sequence[str] | None = None,
    option_overrides: dict | None = None,
) -> list[dict]:
    selected_ids = set(run_ids) if run_ids else None
    defaults = config.get("defaults", {}) or {}
    plan = []
    for run in config["runs"]:
        options = _merge_options(defaults, run, option_overrides)
        status, reason = _run_status_before_execution(
            run=run,
            options=options,
            run_ids=selected_ids,
        )
        plan.append(
            {
                "id": run["id"],
                "type": run["type"],
                "status": "planned" if status == "ready" else status,
                "reason": reason,
                "options": options,
            }
        )
    return plan


def _filter_options(options: dict, allowed: Iterable[str]) -> dict:
    allowed_set = set(allowed)
    return {key: value for key, value in options.items() if key in allowed_set}


def _save_packets(options: dict) -> bool:
    return bool(options.get("save_packets", True))


def _run_majority(run_type: str, options: dict, run_dir: Path) -> dict:
    baseline = "kc" if run_type == "majority_kc" else "question"
    call_options = _filter_options(
        options,
        {"max_episodes", "min_history", "eval_split", "include_groups"},
    )
    result = run_majority_baseline(baseline=baseline, **call_options)
    write_run_bundle(
        run_dir,
        summary=result["summary"],
        packets=result["packets"],
        config={"type": run_type, **call_options},
        write_packets=_save_packets(options),
    )
    return result


def _run_direct_llm(options: dict, run_dir: Path) -> dict:
    call_options = _filter_options(
        options,
        {
            "max_episodes",
            "min_history",
            "eval_split",
            "include_groups",
            "llm_api_key_envs",
            "llm_base_url",
            "llm_model",
            "llm_provider",
            "llm_reasoning_effort",
            "llm_temperature",
            "llm_thinking",
            "llm_timeout_seconds",
            "llm_max_retries",
            "min_choice_prediction_rate",
            "min_correctness_prediction_rate",
            "raise_on_error",
        },
    )
    result = run_direct_llm_baseline(**call_options)
    write_run_bundle(
        run_dir,
        summary=result["summary"],
        packets=result["packets"],
        config={"type": "direct_llm", **call_options},
        write_packets=_save_packets(options),
    )
    return result


def _run_irt(options: dict, run_dir: Path) -> dict:
    call_options = _filter_options(
        options,
        {
            "max_episodes",
            "min_history",
            "eval_split",
            "include_groups",
            "prior_weight",
        },
    )
    result = run_irt_baseline(**call_options)
    write_run_bundle(
        run_dir,
        summary=result["summary"],
        packets=result["packets"],
        config={"type": "irt_rasch", **call_options},
        write_packets=_save_packets(options),
    )
    return result


def _run_bkt(options: dict, run_dir: Path) -> dict:
    call_options = _filter_options(
        options,
        {
            "eval_split",
            "include_groups",
            "max_episodes",
            "min_history",
            "p_guess",
            "p_learn",
            "p_slip",
            "prior_weight",
        },
    )
    result = run_bkt_baseline(**call_options)
    write_run_bundle(
        run_dir,
        summary=result["summary"],
        packets=result["packets"],
        config={"type": "bkt", **call_options},
        write_packets=_save_packets(options),
    )
    return result


def _run_secsa_comparison(options: dict, run_dir: Path) -> dict:
    call_options = _filter_options(
        options,
        {
            "allow_model_download",
            "eval_split",
            "evolution_graph_output",
            "embedding_cache_dir",
            "graph_path",
            "include_groups",
            "isolate_evolution_graph",
            "llm_api_key_envs",
            "llm_base_url",
            "llm_model",
            "llm_provider",
            "llm_reasoning_effort",
            "llm_temperature",
            "llm_thinking",
            "llm_timeout_seconds",
            "llm_max_retries",
            "max_episodes",
            "min_choice_prediction_rate",
            "min_correctness_prediction_rate",
            "min_history",
            "raise_on_error",
            "random_seed",
            "reasoner_ablations",
        },
    )
    result = run_secsa_evolution_comparison(run_dir=run_dir, **call_options)
    write_secsa_evolution_comparison_bundle(
        run_dir,
        result,
        config={"type": "secsa_evolution_comparison", **call_options},
        write_packets=_save_packets(options),
    )
    return result


def _run_agent4edu(options: dict, run_dir: Path) -> dict:
    call_options = _filter_options(
        options,
        {
            "agent4edu_root",
            "eval_split",
            "include_groups",
            "llm_api_key_envs",
            "llm_base_url",
            "llm_model",
            "llm_provider",
            "llm_reasoning_effort",
            "llm_temperature",
            "llm_thinking",
            "llm_timeout_seconds",
            "llm_max_retries",
            "max_episodes",
            "max_steps",
            "min_choice_prediction_rate",
            "min_correctness_prediction_rate",
            "min_history",
            "min_match_rate",
            "python_executable",
            "save_packets",
            "student_batch_size",
            "students",
        },
    )
    call_options.setdefault("export_dir", run_dir / "export")
    call_options.setdefault("result_dir", run_dir / "official_results")
    return run_agent4edu_official(run_dir=run_dir, **call_options)


def _run_external_predictions(options: dict, run_dir: Path) -> dict:
    call_options = _filter_options(
        options,
        {
            "baseline_name",
            "eval_split",
            "include_groups",
            "max_episodes",
            "min_history",
            "predictions_path",
        },
    )
    result = import_external_baseline_results(**call_options)
    write_run_bundle(
        run_dir,
        summary=result["summary"],
        packets=result["packets"],
        config={"type": "external_predictions", **call_options},
        write_packets=_save_packets(options),
    )
    return result


def _execute_run(run_type: str, options: dict, run_dir: Path) -> dict:
    if run_type in {"majority_question", "majority_kc"}:
        return _run_majority(run_type, options, run_dir)
    if run_type == "direct_llm":
        return _run_direct_llm(options, run_dir)
    if run_type == "irt_rasch":
        return _run_irt(options, run_dir)
    if run_type == "bkt":
        return _run_bkt(options, run_dir)
    if run_type == "secsa_evolution_comparison":
        return _run_secsa_comparison(options, run_dir)
    if run_type == "agent4edu_official":
        return _run_agent4edu(options, run_dir)
    if run_type == "external_predictions":
        return _run_external_predictions(options, run_dir)
    raise ValueError(f"Unsupported run type: {run_type}")


def _load_existing_run_records(
    summary_path: Path,
    suite_name: str,
    *,
    config_runs: Sequence[dict],
    suite_output_dir: Path,
) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not summary_path.exists():
        summary = {}
    else:
        try:
            with open(summary_path, "r", encoding="utf-8") as handle:
                summary = json.load(handle)
        except (OSError, json.JSONDecodeError):
            summary = {}
    if (
        summary.get("schema_version") == "secsa.paper_suite_result.v1"
        and summary.get("suite") == suite_name
    ):
        records.update(
            {
                str(record.get("id", "")): record
                for record in summary.get("runs", [])
                if record.get("id") and record.get("status") != "planned"
            }
        )

    for run in config_runs:
        run_id = str(run.get("id", ""))
        if records.get(run_id, {}).get("status") == "completed":
            continue
        manifest_path = suite_output_dir / run_id / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("schema_version") != "secsa.run_manifest.v1":
            continue
        records[run_id] = {
            "id": run_id,
            "type": run.get("type", ""),
            "status": "completed",
            "reason": "",
            "run_dir": str(suite_output_dir / run_id),
            "options": (manifest.get("config") or {}),
            "summary": manifest.get("summary", {}),
            "manifest": str(manifest_path),
        }
    return records


def run_paper_suite(
    *,
    config_path: str | Path,
    output_dir: str | Path | None = None,
    run_ids: Sequence[str] | None = None,
    dry_run: bool = False,
    fail_fast: bool = False,
    merge_existing: bool = True,
    option_overrides: dict | None = None,
) -> dict:
    config = load_paper_suite_config(config_path)
    suite_name = config.get("name") or Path(config_path).stem
    suite_output_dir = Path(output_dir or config.get("output_dir") or f"artifacts/runs/{suite_name}")
    suite_output_dir.mkdir(parents=True, exist_ok=True)

    selected_ids = set(run_ids) if run_ids else None
    defaults = config.get("defaults", {}) or {}
    existing_records = (
        _load_existing_run_records(
            suite_output_dir / "suite_summary.json",
            suite_name,
            config_runs=config["runs"],
            suite_output_dir=suite_output_dir,
        )
        if merge_existing and selected_ids is not None and not dry_run else {}
    )
    run_records = []

    for run in config["runs"]:
        options = _merge_options(defaults, run, option_overrides)
        status, reason = _run_status_before_execution(
            run=run,
            options=options,
            run_ids=selected_ids,
        )
        existing_record = existing_records.get(run["id"])
        if status == "skipped" and reason == "not_selected" and existing_record:
            preserved = dict(existing_record)
            preserved["preserved_from_existing"] = True
            run_records.append(preserved)
            continue

        record: Dict[str, Any] = {
            "id": run["id"],
            "type": run["type"],
            "status": "planned" if dry_run and status == "ready" else status,
            "reason": reason,
            "run_dir": str(suite_output_dir / run["id"]),
            "options": options,
        }
        run_records.append(record)

        if dry_run or status != "ready":
            continue

        try:
            result = _execute_run(run["type"], options, suite_output_dir / run["id"])
            record["status"] = "completed"
            record["summary"] = result.get("summary", {})
            record["manifest"] = str(suite_output_dir / run["id"] / "manifest.json")
        except Exception as exc:
            record["status"] = "failed"
            record["reason"] = str(exc)
            record["error_type"] = exc.__class__.__name__
            record["traceback"] = traceback.format_exc(limit=12)
            if fail_fast:
                break

    summary = {
        "schema_version": "secsa.paper_suite_result.v1",
        "suite": suite_name,
        "config_path": str(config_path),
        "output_dir": str(suite_output_dir),
        "dry_run": dry_run,
        "merge_existing": bool(existing_records),
        "n_runs": len(run_records),
        "n_completed": sum(1 for record in run_records if record["status"] == "completed"),
        "n_failed": sum(1 for record in run_records if record["status"] == "failed"),
        "n_skipped": sum(1 for record in run_records if record["status"] == "skipped"),
        "n_planned": sum(1 for record in run_records if record["status"] == "planned"),
        "runs": run_records,
    }
    summary_filename = "suite_plan.json" if dry_run else "suite_summary.json"
    write_json(suite_output_dir / summary_filename, summary)
    return summary


def _compact_metrics(summary: dict) -> dict:
    metrics = summary.get("metrics") or {}
    return {
        key: metrics.get(key)
        for key in (
            "correctness_accuracy",
            "choice_accuracy",
            "macro_f1",
            "auc",
            "brier_score",
            "expected_calibration_error",
            "has_choice_prediction",
            "has_correctness_prediction",
        )
        if key in metrics
    }


def _compact_run_record(record: dict) -> dict:
    compact = {
        "id": record.get("id", ""),
        "type": record.get("type", ""),
        "status": record.get("status", ""),
        "reason": record.get("reason", ""),
        "run_dir": record.get("run_dir", ""),
    }
    if record.get("manifest"):
        compact["manifest"] = record["manifest"]
    summary = record.get("summary") if isinstance(record.get("summary"), dict) else {}
    if not summary:
        return compact

    if record.get("type") == "secsa_evolution_comparison":
        compact["n_eval"] = summary.get("n_eval")
        for split in ("static", "evolving"):
            split_summary = summary.get(split) or {}
            compact[split] = {
                "n": split_summary.get("n"),
                "metrics": _compact_metrics(split_summary),
            }
        compact["delta_metrics"] = summary.get("delta_metrics", {})
        return compact

    compact.update(
        {
            "method": summary.get("baseline") or summary.get("agent", ""),
            "n_eval": summary.get("n_eval", summary.get("n")),
            "n_episodes": summary.get("n_episodes", ""),
            "metrics": _compact_metrics(summary),
        }
    )
    return compact


def compact_suite_summary(summary: dict) -> dict:
    return {
        "schema_version": summary.get("schema_version"),
        "suite": summary.get("suite"),
        "config_path": summary.get("config_path"),
        "output_dir": summary.get("output_dir"),
        "dry_run": summary.get("dry_run"),
        "merge_existing": summary.get("merge_existing"),
        "n_runs": summary.get("n_runs"),
        "n_completed": summary.get("n_completed"),
        "n_failed": summary.get("n_failed"),
        "n_skipped": summary.get("n_skipped"),
        "n_planned": summary.get("n_planned"),
        "runs": [_compact_run_record(record) for record in summary.get("runs", [])],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/dbe_paper_smoke.json")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--run-id", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--no-merge-existing", action="store_true")
    parser.add_argument("--print-full-summary", action="store_true")
    parser.add_argument("--llm-provider", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-api-key-envs", default="")
    parser.add_argument("--llm-temperature", default="")
    parser.add_argument("--llm-reasoning-effort", default="")
    parser.add_argument("--llm-thinking", choices=("", "enabled", "disabled"), default="")
    parser.add_argument("--llm-timeout-seconds", default="")
    parser.add_argument("--llm-max-retries", default="")
    return parser


def _llm_option_overrides_from_args(args: argparse.Namespace) -> dict:
    return {
        "llm_provider": args.llm_provider,
        "llm_model": args.llm_model,
        "llm_base_url": args.llm_base_url,
        "llm_api_key_envs": args.llm_api_key_envs,
        "llm_temperature": args.llm_temperature,
        "llm_reasoning_effort": args.llm_reasoning_effort,
        "llm_thinking": args.llm_thinking,
        "llm_timeout_seconds": args.llm_timeout_seconds,
        "llm_max_retries": args.llm_max_retries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_paper_suite(
        config_path=args.config,
        output_dir=args.output_dir or None,
        run_ids=args.run_id or None,
        dry_run=args.dry_run,
        fail_fast=args.fail_fast,
        merge_existing=not args.no_merge_existing,
        option_overrides=_llm_option_overrides_from_args(args),
    )
    payload = summary if args.print_full_summary else compact_suite_summary(summary)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if summary["n_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
