"""Build ablation table drafts from a SECSA ablation suite summary."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from secsa.core.artifacts import write_json


ABLATION_TABLE_FIELDS = [
    "ablation_id",
    "status",
    "reason",
    "n_eval",
    "static_correctness_accuracy",
    "evolving_correctness_accuracy",
    "delta_correctness_accuracy",
    "static_choice_accuracy",
    "evolving_choice_accuracy",
    "delta_choice_accuracy",
    "static_macro_f1",
    "evolving_macro_f1",
    "delta_macro_f1",
    "static_auc",
    "evolving_auc",
    "delta_auc",
    "static_brier_score",
    "evolving_brier_score",
    "delta_brier_score",
    "static_expected_calibration_error",
    "evolving_expected_calibration_error",
    "delta_expected_calibration_error",
    "n_evolution_updates",
    "reasoner_ablations",
    "manifest",
]


METRICS = [
    "correctness_accuracy",
    "choice_accuracy",
    "macro_f1",
    "auc",
    "brier_score",
    "expected_calibration_error",
]


def _read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _metric(summary: dict, split: str, metric_name: str) -> Any:
    return (((summary.get(split) or {}).get("metrics") or {}).get(metric_name))


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _row(record: dict) -> dict:
    summary = record.get("summary") or {}
    row = {
        "ablation_id": record.get("id", ""),
        "status": record.get("status", ""),
        "reason": record.get("reason", ""),
        "n_eval": summary.get("n_eval", ""),
        "n_evolution_updates": summary.get("n_evolution_updates", ""),
        "reasoner_ablations": record.get("ablations", {}),
        "manifest": record.get("manifest", ""),
    }
    deltas = summary.get("delta_metrics") or {}
    for metric_name in METRICS:
        row[f"static_{metric_name}"] = _metric(summary, "static", metric_name)
        row[f"evolving_{metric_name}"] = _metric(summary, "evolving", metric_name)
        row[f"delta_{metric_name}"] = deltas.get(metric_name)
    return row


def build_ablation_tables(ablation_summary_path: str | Path) -> dict:
    summary_path = Path(ablation_summary_path)
    summary = _read_json(summary_path)
    if summary.get("schema_version") != "secsa.ablation_suite.v1":
        raise ValueError(f"Unsupported ablation summary schema: {summary.get('schema_version')!r}")

    return {
        "schema_version": "secsa.ablation_tables.v1",
        "source_ablation_summary": str(summary_path),
        "dataset": summary.get("dataset", ""),
        "agent": summary.get("agent", ""),
        "rows": [_row(record) for record in summary.get("runs", [])],
    }


def write_csv(path: str | Path, rows: list[dict]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ABLATION_TABLE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {
                field: _fmt(row.get(field))
                for field in ABLATION_TABLE_FIELDS
            }
            for row in rows
        )
    return output_path


def _markdown_table(rows: list[dict]) -> str:
    header = "| " + " | ".join(ABLATION_TABLE_FIELDS) + " |"
    separator = "| " + " | ".join(["---"] * len(ABLATION_TABLE_FIELDS)) + " |"
    body = [
        "| " + " | ".join(_fmt(row.get(field)).replace("|", "\\|") for field in ABLATION_TABLE_FIELDS) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body]) + "\n"


def write_markdown(path: str | Path, tables: dict) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(
            [
                "# SECSA Ablation Tables",
                "",
                _markdown_table(tables["rows"]),
            ]
        ),
        encoding="utf-8",
    )
    return output_path


def write_ablation_tables(output_dir: str | Path, tables: dict) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return {
        "tables_json": write_json(output_path / "ablation_tables.json", tables),
        "ablation_csv": write_csv(output_path / "ablation_comparison.csv", tables["rows"]),
        "markdown": write_markdown(output_path / "ablation_tables.md", tables),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tables = build_ablation_tables(args.ablation_summary)
    paths = write_ablation_tables(args.output_dir, tables)
    print(json.dumps({key: str(value) for key, value in paths.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
