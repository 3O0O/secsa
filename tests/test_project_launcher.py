import json

import main


def test_project_launcher_default_overview(capsys):
    exit_code = main.main([])

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["main_dataset"] == "DBE-KT22"
    assert payload["primary_baseline"] == "Agent4Edu"
    assert payload["roadmap"] == "ROADMAP.md"


def test_project_launcher_plan_dry_runs_suite(tmp_path, capsys):
    config = {
        "schema_version": "secsa.paper_suite.v1",
        "name": "launcher_suite",
        "defaults": {
            "max_episodes": 5,
            "min_history": 0,
            "eval_split": "test",
            "include_groups": False,
        },
        "runs": [
            {"id": "majority_question", "type": "majority_question"},
        ],
    }
    config_path = tmp_path / "suite.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    exit_code = main.main(
        [
            "plan",
            "--config",
            str(config_path),
            "--output-dir",
            str(tmp_path / "runs"),
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["n_planned"] == 1
    assert payload["n_completed"] == 0
    assert (tmp_path / "runs" / "suite_plan.json").exists()
    assert not (tmp_path / "runs" / "suite_summary.json").exists()
