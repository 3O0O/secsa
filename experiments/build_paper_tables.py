"""Build paper-table drafts from SECSA suite summaries and run manifests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from secsa.core.artifacts import write_json
from secsa.evaluation.statistics import bootstrap_ci, paired_permutation_test


MAIN_TABLE_FIELDS = [
    "suite",
    "run_id",
    "method",
    "status",
    "reason",
    "dataset",
    "n_eval",
    "n_episodes",
    "correctness_accuracy",
    "correctness_accuracy_ci_low",
    "correctness_accuracy_ci_high",
    "macro_f1",
    "macro_f1_ci_low",
    "macro_f1_ci_high",
    "auc",
    "auc_ci_low",
    "auc_ci_high",
    "brier_score",
    "brier_score_ci_low",
    "brier_score_ci_high",
    "expected_calibration_error",
    "expected_calibration_error_ci_low",
    "expected_calibration_error_ci_high",
    "choice_accuracy",
    "choice_accuracy_ci_low",
    "choice_accuracy_ci_high",
    "has_correctness_prediction",
    "has_correctness_probability",
    "has_choice_prediction",
    "true_correct_rate",
    "wrong_choice_js_divergence",
    "n_evolution_updates",
    "manifest",
]

DELTA_TABLE_FIELDS = [
    "suite",
    "run_id",
    "comparison",
    "status",
    "reason",
    "n_eval",
    "delta_correctness_accuracy",
    "delta_macro_f1",
    "delta_auc",
    "delta_brier_score",
    "delta_expected_calibration_error",
    "delta_choice_accuracy",
    "delta_wrong_choice_js_divergence",
    "n_evolution_updates",
    "manifest",
]

SIGNIFICANCE_TABLE_FIELDS = [
    "suite",
    "metric",
    "left_run_id",
    "right_run_id",
    "left_method",
    "right_method",
    "n_pairs",
    "left_mean",
    "right_mean",
    "difference",
    "difference_ci_low",
    "difference_ci_high",
    "p_value",
]

CI_METRICS = [
    "correctness_accuracy",
    "macro_f1",
    "auc",
    "brier_score",
    "expected_calibration_error",
    "choice_accuracy",
]

SIGNIFICANCE_METRICS = [
    "correctness_accuracy",
    "choice_accuracy",
]


def _read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _metric(summary: dict, name: str) -> Any:
    return (summary.get("metrics") or {}).get(name)


def _wrong_choice_js(summary: dict) -> Any:
    return (summary.get("wrong_choice_distribution") or {}).get("js_divergence")


def _method_name(summary: dict, fallback: str) -> str:
    return str(summary.get("baseline") or summary.get("agent") or fallback)


def _manifest_path(record: dict, suite_dir: Path) -> Path | None:
    if record.get("manifest"):
        return Path(record["manifest"])
    run_dir = Path(record.get("run_dir") or suite_dir / str(record.get("id", "")))
    candidate = run_dir / "manifest.json"
    return candidate if candidate.exists() else None


def _manifest_for_record(record: dict, suite_dir: Path) -> tuple[dict, str]:
    manifest_path = _manifest_path(record, suite_dir)
    if manifest_path and manifest_path.exists():
        return _read_json(manifest_path), str(manifest_path)
    return {}, str(record.get("manifest", ""))


def _summary_from_record(record: dict, suite_dir: Path) -> tuple[dict, str]:
    if isinstance(record.get("summary"), dict) and record["summary"]:
        _, manifest = _manifest_for_record(record, suite_dir)
        return record["summary"], manifest

    manifest, manifest_path = _manifest_for_record(record, suite_dir)
    if manifest:
        return manifest.get("summary", {}), manifest_path
    return {}, ""


def _packet_artifact_rows(record: dict, suite_dir: Path, artifact_name: str) -> list[dict]:
    manifest, manifest_path = _manifest_for_record(record, suite_dir)
    if not manifest:
        return []
    artifact_files = manifest.get("artifact_files") or {}
    artifact_file = artifact_files.get(artifact_name)
    if not artifact_file:
        return []
    packet_path = Path(manifest_path).parent / artifact_file
    if not packet_path.exists():
        return []
    return _read_jsonl(packet_path)


def _ci_fields(packet_rows: list[dict], *, bootstrap_samples: int, random_seed: int) -> dict:
    fields: dict[str, Any] = {}
    for metric_name in CI_METRICS:
        ci = bootstrap_ci(
            packet_rows,
            metric_name,
            n_resamples=bootstrap_samples,
            random_seed=random_seed,
        )
        fields[f"{metric_name}_ci_low"] = ci["ci_low"]
        fields[f"{metric_name}_ci_high"] = ci["ci_high"]
    return fields


def _row_from_summary(
    *,
    suite_name: str,
    run_id: str,
    method: str,
    status: str,
    reason: str,
    summary: dict,
    manifest: str,
    n_evolution_updates: Any = "",
    packet_rows: list[dict] | None = None,
    bootstrap_samples: int = 1000,
    random_seed: int = 42,
) -> dict:
    row = {
        "suite": suite_name,
        "run_id": run_id,
        "method": method,
        "status": status,
        "reason": reason,
        "dataset": summary.get("dataset", ""),
        "n_eval": summary.get("n_eval", summary.get("n", "")),
        "n_episodes": summary.get("n_episodes", ""),
        "correctness_accuracy": _metric(summary, "correctness_accuracy"),
        "macro_f1": _metric(summary, "macro_f1"),
        "auc": _metric(summary, "auc"),
        "brier_score": _metric(summary, "brier_score"),
        "expected_calibration_error": _metric(summary, "expected_calibration_error"),
        "choice_accuracy": _metric(summary, "choice_accuracy"),
        "has_correctness_prediction": _metric(summary, "has_correctness_prediction"),
        "has_correctness_probability": _metric(summary, "has_correctness_probability"),
        "has_choice_prediction": _metric(summary, "has_choice_prediction"),
        "true_correct_rate": _metric(summary, "true_correct"),
        "wrong_choice_js_divergence": _wrong_choice_js(summary),
        "n_evolution_updates": n_evolution_updates,
        "manifest": manifest,
    }
    row.update(
        _ci_fields(packet_rows or [], bootstrap_samples=bootstrap_samples, random_seed=random_seed)
    )
    return row


def _skipped_row(suite_name: str, record: dict) -> dict:
    return {
        "suite": suite_name,
        "run_id": record.get("id", ""),
        "method": record.get("type", ""),
        "status": record.get("status", ""),
        "reason": record.get("reason", ""),
        "dataset": "",
        "n_eval": "",
        "n_episodes": "",
        "correctness_accuracy": None,
        "correctness_accuracy_ci_low": None,
        "correctness_accuracy_ci_high": None,
        "macro_f1": None,
        "macro_f1_ci_low": None,
        "macro_f1_ci_high": None,
        "auc": None,
        "auc_ci_low": None,
        "auc_ci_high": None,
        "brier_score": None,
        "brier_score_ci_low": None,
        "brier_score_ci_high": None,
        "expected_calibration_error": None,
        "expected_calibration_error_ci_low": None,
        "expected_calibration_error_ci_high": None,
        "choice_accuracy": None,
        "choice_accuracy_ci_low": None,
        "choice_accuracy_ci_high": None,
        "has_correctness_prediction": None,
        "has_correctness_probability": None,
        "has_choice_prediction": None,
        "true_correct_rate": None,
        "wrong_choice_js_divergence": None,
        "n_evolution_updates": "",
        "manifest": record.get("manifest", ""),
    }


def _delta_row(
    *,
    suite_name: str,
    record: dict,
    summary: dict,
    manifest: str,
) -> dict:
    delta_metrics = summary.get("delta_metrics") or {}
    return {
        "suite": suite_name,
        "run_id": record.get("id", ""),
        "comparison": "secsa_evolving_minus_static",
        "status": record.get("status", ""),
        "reason": record.get("reason", ""),
        "n_eval": summary.get("n_eval", ""),
        "delta_correctness_accuracy": delta_metrics.get("correctness_accuracy"),
        "delta_macro_f1": delta_metrics.get("macro_f1"),
        "delta_auc": delta_metrics.get("auc"),
        "delta_brier_score": delta_metrics.get("brier_score"),
        "delta_expected_calibration_error": delta_metrics.get("expected_calibration_error"),
        "delta_choice_accuracy": delta_metrics.get("choice_accuracy"),
        "delta_wrong_choice_js_divergence": summary.get("delta_wrong_choice_js_divergence"),
        "n_evolution_updates": summary.get("n_evolution_updates", ""),
        "manifest": manifest,
    }


def _rows_for_record(
    suite_name: str,
    record: dict,
    suite_dir: Path,
    *,
    bootstrap_samples: int,
    random_seed: int,
    use_packet_statistics: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    status = str(record.get("status", ""))
    reason = str(record.get("reason", ""))
    if status != "completed":
        return [_skipped_row(suite_name, record)], [], []

    summary, manifest = _summary_from_record(record, suite_dir)
    if not summary:
        return [_skipped_row(suite_name, {**record, "status": "missing_summary"})], [], []

    if record.get("type") == "secsa_evolution_comparison":
        main_rows = []
        paired_sources = []
        if isinstance(summary.get("static"), dict):
            static_packets = (
                _packet_artifact_rows(record, suite_dir, "static_packets")
                if use_packet_statistics else []
            )
            static_summary = {
                **summary["static"],
                "dataset": summary.get("dataset", ""),
                "n_eval": summary.get("n_eval", summary["static"].get("n")),
                "n_episodes": summary.get("n_episodes", ""),
            }
            main_rows.append(
                _row_from_summary(
                    suite_name=suite_name,
                    run_id=f"{record.get('id')}:static",
                    method="secsa_static",
                    status=status,
                    reason=reason,
                    summary=static_summary,
                    manifest=manifest,
                    packet_rows=static_packets,
                    bootstrap_samples=bootstrap_samples,
                    random_seed=random_seed,
                )
            )
            paired_sources.append(
                {
                    "run_id": f"{record.get('id')}:static",
                    "method": "secsa_static",
                    "packets": static_packets,
                }
            )
        if isinstance(summary.get("evolving"), dict):
            evolving_packets = (
                _packet_artifact_rows(record, suite_dir, "evolving_packets")
                if use_packet_statistics else []
            )
            evolving_summary = {
                **summary["evolving"],
                "dataset": summary.get("dataset", ""),
                "n_eval": summary.get("n_eval", summary["evolving"].get("n")),
                "n_episodes": summary.get("n_episodes", ""),
            }
            main_rows.append(
                _row_from_summary(
                    suite_name=suite_name,
                    run_id=f"{record.get('id')}:evolving",
                    method="secsa_evolving",
                    status=status,
                    reason=reason,
                    summary=evolving_summary,
                    manifest=manifest,
                    n_evolution_updates=summary.get("n_evolution_updates", ""),
                    packet_rows=evolving_packets,
                    bootstrap_samples=bootstrap_samples,
                    random_seed=random_seed,
                )
            )
            paired_sources.append(
                {
                    "run_id": f"{record.get('id')}:evolving",
                    "method": "secsa_evolving",
                    "packets": evolving_packets,
                }
            )
        return main_rows, [_delta_row(suite_name=suite_name, record=record, summary=summary, manifest=manifest)], paired_sources

    packets = _packet_artifact_rows(record, suite_dir, "packets") if use_packet_statistics else []
    return [
        _row_from_summary(
            suite_name=suite_name,
            run_id=str(record.get("id", "")),
            method=_method_name(summary, str(record.get("type", ""))),
            status=status,
            reason=reason,
            summary=summary,
            manifest=manifest,
            packet_rows=packets,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        )
    ], [], [
        {
            "run_id": str(record.get("id", "")),
            "method": _method_name(summary, str(record.get("type", ""))),
            "packets": packets,
        }
    ]


def _significance_rows(
    suite_name: str,
    paired_sources: list[dict],
    *,
    bootstrap_samples: int,
    random_seed: int,
) -> list[dict]:
    rows = []
    sources = [source for source in paired_sources if source.get("packets")]
    for left_index in range(len(sources)):
        for right_index in range(left_index + 1, len(sources)):
            left = sources[left_index]
            right = sources[right_index]
            for metric_name in SIGNIFICANCE_METRICS:
                stats = paired_permutation_test(
                    left["packets"],
                    right["packets"],
                    metric_name,
                    n_permutations=bootstrap_samples,
                    random_seed=random_seed,
                )
                rows.append(
                    {
                        "suite": suite_name,
                        "metric": metric_name,
                        "left_run_id": left["run_id"],
                        "right_run_id": right["run_id"],
                        "left_method": left["method"],
                        "right_method": right["method"],
                        **stats,
                    }
                )
    return rows


def build_paper_tables(
    suite_summary_path: str | Path,
    *,
    bootstrap_samples: int = 1000,
    random_seed: int = 42,
    use_packet_statistics: bool = True,
) -> dict:
    suite_path = Path(suite_summary_path)
    suite_summary = _read_json(suite_path)
    if suite_summary.get("schema_version") != "secsa.paper_suite_result.v1":
        raise ValueError(f"Unsupported suite summary schema: {suite_summary.get('schema_version')!r}")

    suite_name = str(suite_summary.get("suite") or suite_path.parent.name)
    suite_dir = Path(suite_summary.get("output_dir") or suite_path.parent)
    main_rows = []
    delta_rows = []
    paired_sources = []
    for record in suite_summary.get("runs", []):
        rows, deltas, sources = _rows_for_record(
            suite_name,
            record,
            suite_dir,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
            use_packet_statistics=use_packet_statistics,
        )
        main_rows.extend(rows)
        delta_rows.extend(deltas)
        paired_sources.extend(sources)

    return {
        "schema_version": "secsa.paper_tables.v1",
        "suite": suite_name,
        "source_suite_summary": str(suite_path),
        "bootstrap_samples": bootstrap_samples,
        "random_seed": random_seed,
        "use_packet_statistics": use_packet_statistics,
        "main_comparison": main_rows,
        "deltas": delta_rows,
        "significance": _significance_rows(
            suite_name,
            paired_sources,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        ),
    }


def write_csv(path: str | Path, rows: list[dict], fields: list[str]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _markdown_table(rows: list[dict], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = [
        "| " + " | ".join(_fmt(row.get(field)).replace("|", "\\|") for field in fields) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body]) + "\n"


def write_markdown(path: str | Path, tables: dict) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        f"# SECSA Paper Tables: {tables.get('suite', '')}",
        "",
        "## Main Comparison",
        "",
        _markdown_table(tables["main_comparison"], MAIN_TABLE_FIELDS),
    ]
    if tables.get("deltas"):
        sections.extend(
            [
                "",
                "## Evolution Deltas",
                "",
                _markdown_table(tables["deltas"], DELTA_TABLE_FIELDS),
            ]
        )
    if tables.get("significance"):
        sections.extend(
            [
                "",
                "## Paired Significance",
                "",
                _markdown_table(tables["significance"], SIGNIFICANCE_TABLE_FIELDS),
            ]
        )
    output_path.write_text("\n".join(sections), encoding="utf-8")
    return output_path


def write_paper_tables(output_dir: str | Path, tables: dict) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "tables_json": write_json(output_path / "paper_tables.json", tables),
        "main_csv": write_csv(output_path / "main_comparison.csv", tables["main_comparison"], MAIN_TABLE_FIELDS),
        "markdown": write_markdown(output_path / "paper_tables.md", tables),
        "significance_csv": write_csv(
            output_path / "paired_significance.csv",
            tables.get("significance", []),
            SIGNIFICANCE_TABLE_FIELDS,
        ),
    }
    if tables.get("deltas"):
        paths["deltas_csv"] = write_csv(output_path / "evolution_deltas.csv", tables["deltas"], DELTA_TABLE_FIELDS)
    return paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--skip-packet-statistics", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tables = build_paper_tables(
        args.suite_summary,
        bootstrap_samples=args.bootstrap_samples,
        random_seed=args.random_seed,
        use_packet_statistics=not args.skip_packet_statistics,
    )
    paths = write_paper_tables(args.output_dir, tables)
    print(json.dumps({key: str(value) for key, value in paths.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
