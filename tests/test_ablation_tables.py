import csv
import json

from experiments.build_ablation_tables import build_ablation_tables, write_ablation_tables
from secsa.core.artifacts import write_json


def test_build_ablation_tables_extracts_static_evolving_and_delta_metrics(tmp_path):
    summary_path = write_json(
        tmp_path / "ablation_summary.json",
        {
            "schema_version": "secsa.ablation_suite.v1",
            "dataset": "dbe_kt22",
            "agent": "secsa_ablation_suite",
            "runs": [
                {
                    "id": "no_negative_strategies",
                    "status": "completed",
                    "ablations": {"disable_negative_strategies": True},
                    "manifest": "/tmp/manifest.json",
                    "summary": {
                        "n_eval": 2,
                        "n_evolution_updates": 2,
                        "static": {"metrics": {"choice_accuracy": 0.25}},
                        "evolving": {"metrics": {"choice_accuracy": 0.5}},
                        "delta_metrics": {"choice_accuracy": 0.25},
                    },
                }
            ],
        },
    )

    tables = build_ablation_tables(summary_path)
    paths = write_ablation_tables(tmp_path / "tables", tables)

    row = tables["rows"][0]
    assert row["ablation_id"] == "no_negative_strategies"
    assert row["static_choice_accuracy"] == 0.25
    assert row["evolving_choice_accuracy"] == 0.5
    assert row["delta_choice_accuracy"] == 0.25
    assert row["reasoner_ablations"] == {"disable_negative_strategies": True}
    assert json.loads(paths["tables_json"].read_text(encoding="utf-8"))["schema_version"] == "secsa.ablation_tables.v1"
    with open(paths["ablation_csv"], "r", encoding="utf-8", newline="") as handle:
        csv_row = next(csv.DictReader(handle))
    assert json.loads(csv_row["reasoner_ablations"]) == {"disable_negative_strategies": True}
    assert paths["ablation_csv"].exists()
