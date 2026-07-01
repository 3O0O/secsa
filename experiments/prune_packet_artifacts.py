"""Plan or prune large packet artifacts from run manifests.

The script is dry-run by default. Use ``--apply`` only after reviewing the
candidate list; applied pruning removes packet JSONL files and records the
change in each run manifest.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from secsa.core.artifacts import write_json


DEFAULT_PACKET_KEYS = (
    "packets",
    "static_packets",
    "evolving_packets",
    "evolution_packets",
)
DEFAULT_PACKET_FILENAMES = {
    key: f"{key}.jsonl"
    for key in DEFAULT_PACKET_KEYS
}


def _read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for index in range(1, 10_000):
        candidate = path.with_name(f"{stem}.{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"Could not find a unique pending-delete path for {path}")


def _pending_delete_path(artifact_path: Path, move_root: Path) -> Path:
    try:
        relative = artifact_path.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        relative = Path(artifact_path.name)
    return _unique_path(move_root / relative)


def _resolve_manifest_path(path: str | Path, suite_dir: Path | None = None) -> Path:
    manifest_path = Path(path)
    if manifest_path.is_absolute() or suite_dir is None or manifest_path.exists():
        return manifest_path
    return suite_dir / manifest_path


def _manifest_path_for_record(record: dict, suite_dir: Path) -> Path | None:
    if record.get("manifest"):
        return _resolve_manifest_path(record["manifest"], suite_dir)
    raw_run_dir = record.get("run_dir")
    run_dir = Path(raw_run_dir) if raw_run_dir else suite_dir / str(record.get("id", ""))
    if raw_run_dir and not run_dir.is_absolute() and not run_dir.exists():
        run_dir = suite_dir / run_dir
    candidate = run_dir / "manifest.json"
    return candidate if candidate.exists() else None


def manifest_paths_from_suite(suite_summary_path: str | Path) -> list[Path]:
    suite_path = Path(suite_summary_path)
    suite_summary = _read_json(suite_path)
    if suite_summary.get("schema_version") != "secsa.paper_suite_result.v1":
        raise ValueError(f"Unsupported suite summary schema: {suite_summary.get('schema_version')!r}")
    suite_dir = Path(suite_summary.get("output_dir") or suite_path.parent)
    paths = []
    for record in suite_summary.get("runs", []):
        if record.get("status") != "completed":
            continue
        manifest_path = _manifest_path_for_record(record, suite_dir)
        if manifest_path and manifest_path.exists():
            paths.append(manifest_path)
    return paths


def packet_artifacts_for_manifest(
    manifest_path: str | Path,
    *,
    artifact_keys: Sequence[str] = DEFAULT_PACKET_KEYS,
    include_orphans: bool = True,
) -> list[dict]:
    manifest_file = Path(manifest_path)
    manifest = _read_json(manifest_file)
    artifact_files = manifest.get("artifact_files") or {}
    rows = []
    referenced_paths = set()
    for key in artifact_keys:
        filename = artifact_files.get(key)
        if not filename:
            continue
        artifact_path = manifest_file.parent / filename
        referenced_paths.add(artifact_path)
        rows.append(
            {
                "manifest": str(manifest_file),
                "artifact_key": key,
                "path": str(artifact_path),
                "exists": artifact_path.exists(),
                "referenced": True,
                "orphan": False,
                "size_bytes": _file_size(artifact_path),
            }
        )
    if include_orphans:
        for key in artifact_keys:
            artifact_path = manifest_file.parent / DEFAULT_PACKET_FILENAMES.get(key, f"{key}.jsonl")
            if artifact_path in referenced_paths or not artifact_path.exists():
                continue
            rows.append(
                {
                    "manifest": str(manifest_file),
                    "artifact_key": key,
                    "path": str(artifact_path),
                    "exists": True,
                    "referenced": False,
                    "orphan": True,
                    "size_bytes": _file_size(artifact_path),
                }
            )
    return rows


def prune_packet_artifacts(
    manifest_paths: Sequence[str | Path],
    *,
    artifact_keys: Sequence[str] = DEFAULT_PACKET_KEYS,
    include_orphans: bool = True,
    move_to_pending_delete: str | Path | None = None,
    apply: bool = False,
) -> dict:
    records = []
    total_bytes = 0
    removed = 0
    moved = 0
    manifests_updated = 0
    candidate_manifests = set()
    move_root = Path(move_to_pending_delete) if move_to_pending_delete else None

    for manifest_path in dict.fromkeys(Path(path) for path in manifest_paths):
        manifest_file = Path(manifest_path)
        if not manifest_file.exists():
            records.append(
                {
                    "manifest": str(manifest_file),
                    "status": "missing_manifest",
                    "artifact_key": "",
                    "path": "",
                    "exists": False,
                    "size_bytes": 0,
                }
            )
            continue
        manifest = _read_json(manifest_file)
        artifact_files = dict(manifest.get("artifact_files") or {})
        changed = False
        manifest_records = []
        for row in packet_artifacts_for_manifest(
            manifest_file,
            artifact_keys=artifact_keys,
            include_orphans=include_orphans,
        ):
            artifact_path = Path(row["path"])
            if move_root is not None:
                row["pending_delete_path"] = str(_pending_delete_path(artifact_path, move_root))
            total_bytes += int(row["size_bytes"])
            candidate_manifests.add(str(manifest_file))
            if not apply:
                if not row["exists"]:
                    row["status"] = "missing_artifact"
                elif move_root is not None and row.get("orphan"):
                    row["status"] = "would_move_orphan_to_pending_delete"
                elif move_root is not None:
                    row["status"] = "would_move_to_pending_delete"
                elif row.get("orphan"):
                    row["status"] = "would_remove_orphan"
                else:
                    row["status"] = "would_remove"
                records.append(row)
                continue

            if artifact_path.exists():
                if move_root is not None:
                    pending_path = Path(row["pending_delete_path"])
                    pending_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(artifact_path), str(pending_path))
                    moved += 1
                    row["status"] = (
                        "moved_orphan_to_pending_delete"
                        if row.get("orphan")
                        else "moved_to_pending_delete"
                    )
                else:
                    artifact_path.unlink()
                    removed += 1
                    row["status"] = "removed_orphan" if row.get("orphan") else "removed"
            else:
                row["status"] = "missing_artifact"
            artifact_files.pop(row["artifact_key"], None)
            changed = True
            records.append(row)
            manifest_records.append(row)

        if apply and changed:
            manifest["artifact_files"] = artifact_files
            pruned_artifacts = list(manifest.get("pruned_artifacts") or [])
            for row in manifest_records:
                record = {
                    "artifact_key": row["artifact_key"],
                    "path": row["path"],
                    "size_bytes": row["size_bytes"],
                    "status": row["status"],
                }
                if row.get("pending_delete_path"):
                    record["pending_delete_path"] = row["pending_delete_path"]
                pruned_artifacts.append(record)
            manifest["pruned_artifacts"] = pruned_artifacts
            write_json(manifest_file, manifest)
            manifests_updated += 1

    return {
        "schema_version": "secsa.packet_artifact_prune.v1",
        "dry_run": not apply,
        "artifact_keys": list(artifact_keys),
        "include_orphans": include_orphans,
        "n_candidates": len([record for record in records if record.get("artifact_key")]),
        "n_removed": removed,
        "n_moved": moved,
        "n_manifests_updated": manifests_updated,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / (1024 * 1024),
        "move_to_pending_delete": str(move_root) if move_root is not None else "",
        "manifests": sorted(candidate_manifests),
        "records": records,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--suite-summary")
    source.add_argument("--run-dir", action="append", default=[])
    parser.add_argument("--artifact-key", action="append", default=[])
    parser.add_argument("--no-include-orphans", action="store_true")
    parser.add_argument("--move-to-pending-delete", default="")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.suite_summary:
        manifest_paths = manifest_paths_from_suite(args.suite_summary)
    else:
        manifest_paths = [Path(run_dir) / "manifest.json" for run_dir in args.run_dir]
    result = prune_packet_artifacts(
        manifest_paths,
        artifact_keys=args.artifact_key or DEFAULT_PACKET_KEYS,
        include_orphans=not args.no_include_orphans,
        move_to_pending_delete=args.move_to_pending_delete or None,
        apply=args.apply,
    )
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
