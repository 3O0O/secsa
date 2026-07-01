import json

from experiments.prune_packet_artifacts import (
    manifest_paths_from_suite,
    prune_packet_artifacts,
)
from secsa.core.artifacts import write_json, write_named_artifact_bundle, write_run_bundle


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(agent="unit"):
    return {"dataset": "dbe_kt22", "agent": agent, "n_eval": 1}


def test_prune_packet_artifacts_dry_run_preserves_manifest_and_files(tmp_path):
    paths = write_run_bundle(
        tmp_path / "run",
        summary=_summary(),
        packets=[{"episode_id": "e1"}],
    )

    result = prune_packet_artifacts([paths["manifest"]])

    assert result["dry_run"] is True
    assert result["n_candidates"] == 1
    assert result["n_removed"] == 0
    assert result["n_manifests_updated"] == 0
    assert result["manifests"] == [str(paths["manifest"])]
    assert result["records"][0]["artifact_key"] == "packets"
    assert result["records"][0]["status"] == "would_remove"
    assert result["records"][0]["size_bytes"] > 0
    assert paths["packets"].exists()

    manifest = _read_json(paths["manifest"])
    assert manifest["artifact_files"]["packets"] == "packets.jsonl"
    assert "pruned_artifacts" not in manifest


def test_prune_packet_artifacts_apply_deletes_packets_and_updates_manifest(tmp_path):
    paths = write_named_artifact_bundle(
        tmp_path / "run",
        summary=_summary(),
        jsonl_artifacts={
            "packets": [{"episode_id": "e1"}],
            "evolution_packets": [{"episode_id": "e1", "updates": []}],
        },
    )

    result = prune_packet_artifacts([paths["manifest"]], apply=True)

    assert result["dry_run"] is False
    assert result["n_candidates"] == 2
    assert result["n_removed"] == 2
    assert result["n_manifests_updated"] == 1
    assert not paths["packets"].exists()
    assert not paths["evolution_packets"].exists()

    manifest = _read_json(paths["manifest"])
    assert manifest["artifact_files"] == {"summary": "summary.json"}
    assert {row["artifact_key"] for row in manifest["pruned_artifacts"]} == {
        "packets",
        "evolution_packets",
    }
    assert {row["status"] for row in manifest["pruned_artifacts"]} == {"removed"}


def test_manifest_paths_from_suite_reads_completed_run_manifests(tmp_path):
    suite_dir = tmp_path / "suite"
    paths = write_run_bundle(
        suite_dir / "majority_question",
        summary=_summary("majority"),
        packets=[{"episode_id": "e1"}],
    )
    suite_summary_path = write_json(
        suite_dir / "suite_summary.json",
        {
            "schema_version": "secsa.paper_suite_result.v1",
            "suite": "unit",
            "output_dir": str(suite_dir),
            "runs": [
                {"id": "majority_question", "type": "majority_question", "status": "completed"},
                {"id": "agent4edu", "type": "agent4edu_official", "status": "skipped"},
            ],
        },
    )

    assert manifest_paths_from_suite(suite_summary_path) == [paths["manifest"]]


def test_prune_packet_artifacts_apply_removes_missing_artifact_reference(tmp_path):
    paths = write_run_bundle(
        tmp_path / "run",
        summary=_summary(),
        packets=[{"episode_id": "e1"}],
    )
    paths["packets"].unlink()

    result = prune_packet_artifacts([paths["manifest"]], apply=True)

    assert result["n_candidates"] == 1
    assert result["n_removed"] == 0
    assert result["n_manifests_updated"] == 1
    assert result["records"][0]["status"] == "missing_artifact"

    manifest = _read_json(paths["manifest"])
    assert manifest["artifact_files"] == {"summary": "summary.json"}
    assert manifest["pruned_artifacts"] == [
        {
            "artifact_key": "packets",
            "path": str(paths["packets"]),
            "size_bytes": 0,
            "status": "missing_artifact",
        }
    ]


def test_prune_packet_artifacts_dry_run_finds_orphan_packet_file(tmp_path):
    paths = write_run_bundle(
        tmp_path / "run",
        summary=_summary(),
        packets=[{"episode_id": "e1"}],
        write_packets=False,
    )
    orphan_packet = tmp_path / "run" / "packets.jsonl"
    orphan_packet.write_text("{}\n", encoding="utf-8")

    result = prune_packet_artifacts([paths["manifest"]])

    assert result["n_candidates"] == 1
    assert result["records"][0]["orphan"] is True
    assert result["records"][0]["referenced"] is False
    assert result["records"][0]["status"] == "would_remove_orphan"
    assert orphan_packet.exists()


def test_prune_packet_artifacts_can_move_packets_to_pending_delete(tmp_path):
    paths = write_run_bundle(
        tmp_path / "run",
        summary=_summary(),
        packets=[{"episode_id": "e1"}],
    )
    pending_dir = tmp_path / "pending_delete"

    result = prune_packet_artifacts(
        [paths["manifest"]],
        apply=True,
        move_to_pending_delete=pending_dir,
    )

    assert result["n_removed"] == 0
    assert result["n_moved"] == 1
    assert result["records"][0]["status"] == "moved_to_pending_delete"
    assert not paths["packets"].exists()

    moved_path = pending_dir / paths["packets"].name
    assert moved_path.exists()
    manifest = _read_json(paths["manifest"])
    assert manifest["artifact_files"] == {"summary": "summary.json"}
    assert manifest["pruned_artifacts"][0]["pending_delete_path"] == str(moved_path)
