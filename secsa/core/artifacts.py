"""Artifact writing helpers for reproducible SECSA experiments."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable


def write_json(path: str | Path, data: dict) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    return output_path


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_run_manifest(
    *,
    summary: dict,
    artifact_files: dict,
    config: dict | None = None,
) -> dict:
    return {
        "schema_version": "secsa.run_manifest.v1",
        "created_at_utc": utc_timestamp(),
        "dataset": summary.get("dataset", ""),
        "agent": summary.get("agent") or summary.get("baseline", ""),
        "n_eval": summary.get("n_eval"),
        "artifact_files": artifact_files,
        "config": config or {},
        "summary": summary,
    }


def write_run_bundle(
    run_dir: str | Path,
    *,
    summary: dict,
    packets: Iterable[dict],
    config: dict | None = None,
    extra_jsonl: dict[str, Iterable[dict]] | None = None,
    write_packets: bool = True,
) -> dict:
    jsonl_artifacts = {"packets": packets} if write_packets else {}
    jsonl_artifacts.update(extra_jsonl or {})
    return write_named_artifact_bundle(
        run_dir,
        summary=summary,
        jsonl_artifacts=jsonl_artifacts,
        config=config,
    )


def write_named_artifact_bundle(
    run_dir: str | Path,
    *,
    summary: dict,
    jsonl_artifacts: dict[str, Iterable[dict]],
    config: dict | None = None,
) -> dict:
    output_dir = Path(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = write_json(output_dir / "summary.json", summary)
    artifact_files = {
        "summary": summary_path.name,
    }
    paths = {
        "run_dir": output_dir,
        "summary": summary_path,
    }

    for artifact_name, rows in jsonl_artifacts.items():
        filename = artifact_name if artifact_name.endswith(".jsonl") else f"{artifact_name}.jsonl"
        artifact_path = write_jsonl(output_dir / filename, rows)
        artifact_key = artifact_name.removesuffix(".jsonl")
        artifact_files[artifact_key] = artifact_path.name
        paths[artifact_key] = artifact_path

    manifest = build_run_manifest(
        summary=summary,
        artifact_files=artifact_files,
        config=config,
    )
    manifest_path = write_json(output_dir / "manifest.json", manifest)
    paths["manifest"] = manifest_path
    return paths
