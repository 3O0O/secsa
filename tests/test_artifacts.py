import json

from secsa.core.artifacts import (
    write_json,
    write_jsonl,
    write_named_artifact_bundle,
    write_run_bundle,
)


def test_artifact_writers_create_json_and_jsonl(tmp_path):
    summary_path = write_json(tmp_path / "summary.json", {"metric": 1.0})
    packets_path = write_jsonl(tmp_path / "packets.jsonl", [{"id": 1}, {"id": 2}])

    assert json.loads(summary_path.read_text(encoding="utf-8"))["metric"] == 1.0
    assert packets_path.read_text(encoding="utf-8").count("\n") == 2


def test_write_run_bundle_creates_manifest_summary_and_packets(tmp_path):
    paths = write_run_bundle(
        tmp_path / "run",
        summary={"dataset": "dbe_kt22", "baseline": "unit", "n_eval": 1},
        packets=[{"episode_id": "e1"}],
        config={"max_episodes": 1},
    )

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))

    assert paths["summary"].exists()
    assert paths["packets"].exists()
    assert manifest["schema_version"] == "secsa.run_manifest.v1"
    assert manifest["dataset"] == "dbe_kt22"
    assert manifest["agent"] == "unit"
    assert manifest["artifact_files"]["summary"] == "summary.json"


def test_write_run_bundle_can_skip_packets(tmp_path):
    paths = write_run_bundle(
        tmp_path / "run",
        summary={"dataset": "dbe_kt22", "baseline": "unit", "n_eval": 1},
        packets=[{"episode_id": "e1"}],
        write_packets=False,
    )

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))

    assert paths["summary"].exists()
    assert "packets" not in paths
    assert "packets" not in manifest["artifact_files"]
    assert not (tmp_path / "run" / "packets.jsonl").exists()


def test_write_run_bundle_can_include_extra_jsonl_artifacts(tmp_path):
    paths = write_run_bundle(
        tmp_path / "run",
        summary={"dataset": "dbe_kt22", "agent": "unit", "n_eval": 1},
        packets=[{"episode_id": "e1"}],
        extra_jsonl={"evolution_packets": [{"episode_id": "e1", "updates": []}]},
    )

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))

    assert paths["evolution_packets"].exists()
    assert manifest["artifact_files"]["evolution_packets"] == "evolution_packets.jsonl"


def test_write_named_artifact_bundle_creates_multiple_jsonl_artifacts(tmp_path):
    paths = write_named_artifact_bundle(
        tmp_path / "run",
        summary={"dataset": "dbe_kt22", "agent": "comparison", "n_eval": 1},
        jsonl_artifacts={
            "static_packets": [{"episode_id": "e1"}],
            "evolving_packets": [{"episode_id": "e1"}],
        },
    )

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))

    assert paths["static_packets"].exists()
    assert paths["evolving_packets"].exists()
    assert manifest["artifact_files"]["static_packets"] == "static_packets.jsonl"
