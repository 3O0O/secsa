"""Build trace, error-realism, and evolution analyses from run artifacts."""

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

from secsa.core.artifacts import write_json, write_jsonl
from secsa.evaluation.paper_analysis import (
    analyze_evolution_packets,
    analyze_trace_packets,
    select_qualitative_cases,
)


TRACE_ARTIFACTS = ("packets", "static_packets", "evolving_packets")
EVOLUTION_ARTIFACTS = ("evolution_packets",)
DEFAULT_MAX_ARTIFACT_MB = 100.0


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


def _artifact_path(manifest: dict, manifest_path: Path, artifact_name: str) -> Path | None:
    filename = (manifest.get("artifact_files") or {}).get(artifact_name)
    if not filename:
        return None
    path = manifest_path.parent / filename
    return path if path.exists() else None


def _artifact_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def _skip_if_too_large(
    path: Path,
    *,
    artifact_name: str,
    max_artifact_mb: float,
) -> dict | None:
    if max_artifact_mb <= 0:
        return None
    size_mb = _artifact_size_mb(path)
    if size_mb <= max_artifact_mb:
        return None
    return {
        "artifact": artifact_name,
        "path": str(path),
        "size_mb": size_mb,
        "max_artifact_mb": max_artifact_mb,
        "reason": "artifact_too_large",
    }


def _flatten_row(row: dict) -> dict:
    flat = {}
    for key, value in row.items():
        if isinstance(value, (dict, list)):
            flat[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
        else:
            flat[key] = value
    return flat


def _write_csv(path: str | Path, rows: list[dict]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return output_path
    fieldnames = sorted({key for row in rows for key in row})
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_flatten_row(row) for row in rows)
    return output_path


def build_paper_analyses(
    *,
    run_dir: str | Path,
    max_cases: int = 10,
    max_artifact_mb: float = DEFAULT_MAX_ARTIFACT_MB,
) -> dict:
    run_path = Path(run_dir)
    manifest_path = run_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")

    manifest = _read_json(manifest_path)
    trace_summaries = []
    qualitative_cases = []
    evolution_summaries = []
    evolution_timeline = []
    skipped_artifacts = []

    for artifact_name in TRACE_ARTIFACTS:
        path = _artifact_path(manifest, manifest_path, artifact_name)
        if not path:
            continue
        skipped = _skip_if_too_large(
            path,
            artifact_name=artifact_name,
            max_artifact_mb=max_artifact_mb,
        )
        if skipped:
            skipped_artifacts.append(skipped)
            continue
        packets = _read_jsonl(path)
        trace_summaries.append(
            analyze_trace_packets(packets, artifact_name=artifact_name)
        )
        qualitative_cases.extend(
            select_qualitative_cases(
                packets,
                max_cases=max_cases,
                artifact_name=artifact_name,
            )
        )

    for artifact_name in EVOLUTION_ARTIFACTS:
        path = _artifact_path(manifest, manifest_path, artifact_name)
        if not path:
            continue
        skipped = _skip_if_too_large(
            path,
            artifact_name=artifact_name,
            max_artifact_mb=max_artifact_mb,
        )
        if skipped:
            skipped_artifacts.append(skipped)
            continue
        packets = _read_jsonl(path)
        summary = analyze_evolution_packets(packets, artifact_name=artifact_name)
        evolution_summaries.append({key: value for key, value in summary.items() if key != "timeline"})
        evolution_timeline.extend(summary["timeline"])

    qualitative_cases = sorted(
        qualitative_cases,
        key=lambda item: (-item["score"], item["artifact"], item["episode_id"]),
    )[:max_cases]

    return {
        "schema_version": "secsa.paper_analyses.v1",
        "run_dir": str(run_path),
        "manifest": str(manifest_path),
        "trace_analysis": trace_summaries,
        "qualitative_cases": qualitative_cases,
        "evolution_analysis": evolution_summaries,
        "evolution_timeline": evolution_timeline,
        "skipped_artifacts": skipped_artifacts,
    }


def _manifest_path_for_suite_record(record: dict, suite_dir: Path) -> Path | None:
    if record.get("manifest"):
        return Path(record["manifest"])
    run_dir = Path(record.get("run_dir") or suite_dir / str(record.get("id", "")))
    candidate = run_dir / "manifest.json"
    return candidate if candidate.exists() else None


def build_suite_paper_analyses(
    *,
    suite_summary_path: str | Path,
    max_cases: int = 10,
    max_artifact_mb: float = DEFAULT_MAX_ARTIFACT_MB,
) -> dict:
    suite_path = Path(suite_summary_path)
    suite_summary = _read_json(suite_path)
    if suite_summary.get("schema_version") != "secsa.paper_suite_result.v1":
        raise ValueError(f"Unsupported suite summary schema: {suite_summary.get('schema_version')!r}")

    suite_dir = Path(suite_summary.get("output_dir") or suite_path.parent)
    suite_name = str(suite_summary.get("suite") or suite_dir.name)
    run_records = []
    trace_analysis = []
    qualitative_cases = []
    evolution_analysis = []
    evolution_timeline = []
    skipped_artifacts = []

    for record in suite_summary.get("runs", []):
        run_record = {
            "run_id": record.get("id", ""),
            "run_type": record.get("type", ""),
            "status": record.get("status", ""),
            "reason": record.get("reason", ""),
            "manifest": "",
        }
        run_records.append(run_record)
        if record.get("status") != "completed":
            continue

        manifest_path = _manifest_path_for_suite_record(record, suite_dir)
        if not manifest_path or not manifest_path.exists():
            run_record["status"] = "missing_manifest"
            run_record["reason"] = "manifest_not_found"
            continue

        run_record["manifest"] = str(manifest_path)
        analyses = build_paper_analyses(
            run_dir=manifest_path.parent,
            max_cases=max_cases,
            max_artifact_mb=max_artifact_mb,
        )
        for row in analyses["trace_analysis"]:
            trace_analysis.append(
                {
                    "suite": suite_name,
                    "run_id": record.get("id", ""),
                    "run_type": record.get("type", ""),
                    **row,
                }
            )
        for row in analyses["qualitative_cases"]:
            qualitative_cases.append(
                {
                    "suite": suite_name,
                    "run_id": record.get("id", ""),
                    "run_type": record.get("type", ""),
                    **row,
                }
            )
        for row in analyses["evolution_analysis"]:
            evolution_analysis.append(
                {
                    "suite": suite_name,
                    "run_id": record.get("id", ""),
                    "run_type": record.get("type", ""),
                    **row,
                }
            )
        for row in analyses["evolution_timeline"]:
            evolution_timeline.append(
                {
                    "suite": suite_name,
                    "run_id": record.get("id", ""),
                    "run_type": record.get("type", ""),
                    **row,
                }
            )
        for row in analyses.get("skipped_artifacts", []):
            skipped_artifacts.append(
                {
                    "suite": suite_name,
                    "run_id": record.get("id", ""),
                    "run_type": record.get("type", ""),
                    **row,
                }
            )

    qualitative_cases = sorted(
        qualitative_cases,
        key=lambda item: (-item["score"], item["run_id"], item["artifact"], item["episode_id"]),
    )[:max_cases]

    return {
        "schema_version": "secsa.paper_suite_analyses.v1",
        "suite": suite_name,
        "source_suite_summary": str(suite_path),
        "runs": run_records,
        "trace_analysis": trace_analysis,
        "qualitative_cases": qualitative_cases,
        "evolution_analysis": evolution_analysis,
        "evolution_timeline": evolution_timeline,
        "skipped_artifacts": skipped_artifacts,
    }


def write_paper_analyses(output_dir: str | Path, analyses: dict) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "analyses_json": write_json(output_path / "paper_analyses.json", analyses),
        "trace_csv": _write_csv(output_path / "trace_analysis.csv", analyses["trace_analysis"]),
        "qualitative_cases": write_jsonl(output_path / "qualitative_cases.jsonl", analyses["qualitative_cases"]),
        "evolution_csv": _write_csv(output_path / "evolution_analysis.csv", analyses["evolution_analysis"]),
        "evolution_timeline_csv": _write_csv(
            output_path / "evolution_timeline.csv",
            analyses["evolution_timeline"],
        ),
        "skipped_artifacts_csv": _write_csv(
            output_path / "skipped_artifacts.csv",
            analyses.get("skipped_artifacts", []),
        ),
    }
    return paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir")
    source.add_argument("--suite-summary")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-cases", type=int, default=10)
    parser.add_argument(
        "--max-artifact-mb",
        type=float,
        default=DEFAULT_MAX_ARTIFACT_MB,
        help="Skip packet artifacts larger than this size. Use 0 to disable.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.suite_summary:
        analyses = build_suite_paper_analyses(
            suite_summary_path=args.suite_summary,
            max_cases=args.max_cases,
            max_artifact_mb=args.max_artifact_mb,
        )
    else:
        analyses = build_paper_analyses(
            run_dir=args.run_dir,
            max_cases=args.max_cases,
            max_artifact_mb=args.max_artifact_mb,
        )
    paths = write_paper_analyses(args.output_dir, analyses)
    print(json.dumps({key: str(value) for key, value in paths.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
